"""使用 MJWarp 推进同构多环境和独立 CUDA 流。

模块: src/physics/cuda.py
依赖: config, mujoco, mujoco_warp, warp, numpy
读取配置: simulation.cuda, storage.episode_workers
对外接口: CudaPhysics, open_cuda
"""

from collections import defaultdict
from dataclasses import fields
from hashlib import sha256
from importlib.metadata import version
import time

import mujoco
import numpy as np
import mujoco_warp as mjw
import warp as wp

from config import project_path
from .batch import StepResult
from .snapshot import STATE


@wp.kernel
def _check_step(
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    sites: wp.array2d[int],
    site_xpos: wp.array2d[wp.vec3],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    times: wp.array[float],
    overflow: wp.array[int],
    badqacc: int,
    previous: wp.array[float],
    steps: wp.array[int],
    reason: wp.array[int],
    restore: wp.array[bool],
):
    lane=wp.tid()
    if reason[lane]==0:
        current=times[lane]
        invalid=not wp.isfinite(current) or current<=previous[lane] or (overflow[lane]&badqacc)!=0
        for j in range(qpos.shape[1]):
            invalid=invalid or not wp.isfinite(qpos[lane,j])
        for j in range(qvel.shape[1]):
            invalid=invalid or not wp.isfinite(qvel[lane,j])
        if invalid:
            reason[lane]=1
        else:
            outside=bool(False)
            for j in range(sites.shape[1]):
                position=site_xpos[lane,sites[lane,j]]
                for axis in range(3):
                    outside=outside or position[axis]<lower[lane][axis] or position[axis]>upper[lane][axis]
            if outside:
                reason[lane]=2
            else:
                steps[lane]+=1
                previous[lane]=current
    restore[lane]=reason[lane]!=0


def open_cuda(cfg, *, push_t=False):
    """检查采集路径与 CUDA 设备，供 CLI 和 Python 入口共用。"""
    if cfg['storage']['episode_workers']!=1:
        raise ValueError('CUDA 采集要求 storage.episode_workers=1，请使用 --batch-size')
    if push_t and (cfg['scene']['provider']!='builtin' or cfg['controller']['mode']=='plugin'):
        raise ValueError('CUDA collect 要求内置场景和控制器')
    settings=cfg['simulation']['cuda']
    if wp.config.kernel_cache_dir is None:
        wp.config.kernel_cache_dir=str(project_path('output/.warp-cache'))
    wp.init()
    if settings['device']>=wp.get_cuda_device_count():
        raise RuntimeError(f"未找到 cuda:{settings['device']}，请检查 NVIDIA GPU 和驱动")
    return CudaPhysics(settings,f"cuda:{settings['device']}")


def _rigid_model(cpu_model):
    """以 MJWarp 实际导入字段判定哪些参数可逐回合上传。"""
    with wp.ScopedDevice('cpu'):
        model=mjw.put_model(cpu_model)
    shared=sha256()
    batched={}
    for field in fields(model):
        value=getattr(model,field.name)
        if field.name=='opt':
            for option in fields(value):
                item=getattr(value,option.name)
                shared.update(option.name.encode()+b'\0')
                shared.update(item.numpy().tobytes() if isinstance(item,wp.array) else repr(item).encode())
        elif isinstance(value,wp.array):
            array=value.numpy()
            if getattr(field.type,'shape',())[:1]==('*',):
                batched[field.name]=array[0]
            elif field.name!='bvh_aabb' or model.has_sdf_geom:
                # MJWarp 普通刚体碰撞使用逐世界 geom_aabb；静态 BVH AABB 只供 SDF。
                shared.update(repr(array.shape).encode())
                shared.update(array.tobytes())
        else:
            shared.update(field.name.encode()+b'\0')
            shared.update(repr(value).encode())
    return shared.digest(),batched


class _Group:
    """一个固定拓扑的常驻模型、数据与步进图。"""

    def __init__(self, requests, variants, device, sizing):
        self.device=device
        self.stream=wp.Stream(device) if device.is_cuda else None
        size=len(requests)
        self.size=size
        base=requests[0].model
        sizing=dict(sizing)
        # Edge equalities consume solver rows before the first flex contact.
        sizing.setdefault('njmax',base.nflexedge+max(512,6*base.nflexvert))
        if base.nflex:
            contacts=sizing.setdefault('nconmax',max(256,4*base.nflexelem))
            sizing.setdefault('nccdmax',min(contacts,256))
        changed={}
        if variants:
            for key,value in variants[0].items():
                if any(not np.array_equal(value,other[key]) for other in variants[1:]):
                    changed[key]=np.stack([other[key] for other in variants])
        with wp.ScopedStream(self.stream,sync_enter=False):
            self.model=mjw.put_model(base,batch_sizes=dict.fromkeys(changed,size))
            for key,value in changed.items():
                getattr(self.model,key).assign(value)
            self.data=mjw.make_data(base,nworld=size,**sizing)
            self.model.opt.warn_overflow=0
            self.state=wp.empty((size,mujoco.mj_stateSize(base,STATE)),dtype=float)
            self.previous=wp.empty(size,dtype=float)
            self.steps=wp.zeros(size,dtype=int)
            self.reason=wp.zeros(size,dtype=int)
            self.restore=wp.zeros(size,dtype=bool)
            self.check_workspace=requests[0].workspace is not None
            workspaces=[request.workspace for request in requests]
            if self.check_workspace:
                sites,lower,upper=zip(*workspaces,strict=True)
            else:
                sites=np.empty((size,0),dtype=np.int32)
                lower=upper=np.zeros((size,3),dtype=np.float32)
            self.sites=wp.array(sites,dtype=int)
            self.lower=wp.array(lower,dtype=wp.vec3)
            self.upper=wp.array(upper,dtype=wp.vec3)
        self.graph=None

    def _step(self):
        mjw.step(self.model,self.data)
        if self.check_workspace:
            mjw.kinematics(self.model,self.data)
        wp.launch(_check_step,dim=self.size,inputs=[
            self.data.qpos,self.data.qvel,self.sites,self.data.site_xpos,self.lower,self.upper,
            self.data.time,self.data.overflow,int(mjw.OverflowType.BADQACC),self.previous,
            self.steps,self.reason,self.restore])
        # 失效回合之后的子步从窗口起点重算，避免用非有限状态污染同组接触缓冲。
        mjw.set_state(self.model,self.data,self.state,int(STATE),active=self.restore)

    def launch(self,requests):
        host=np.empty(self.state.shape,dtype=np.float64)
        for row,request in zip(host,requests,strict=True):
            mujoco.mj_getState(request.model,request.data,row,STATE)
        with wp.ScopedStream(self.stream,sync_enter=False):
            self.state.assign(host.astype(np.float32))
            self.previous.assign(np.array([request.data.time for request in requests],dtype=np.float32))
            self.steps.zero_()
            self.reason.zero_()
            self.data.overflow.zero_()
            mjw.set_state(self.model,self.data,self.state,int(STATE))
            count=requests[0].count
            if count and self.stream is not None and self.graph is None:
                # 首次实际步进同时预热 JIT；录制的图从第二个子步开始重用。
                self._step()
                count-=1
                with wp.ScopedCapture(stream=self.stream) as capture:
                    self._step()
                self.graph=capture.graph
            for _ in range(count):
                if self.graph is None:
                    self._step()
                else:
                    wp.capture_launch(self.graph,stream=self.stream)

    def _contacts(self):
        n=int(self.data.nacon.numpy()[0])
        d=self.data.contact
        force=wp.empty(n,dtype=wp.spatial_vector)
        if n:
            mjw.contact_force(self.model,self.data,wp.array(np.arange(n,dtype=np.int32),dtype=int),False,force)
        flex=d.flex.numpy()[:n] if self.model.nflex else np.full((n,2),-1,dtype=np.int32)
        return (d.worldid.numpy()[:n],d.geom.numpy()[:n],flex,
                d.pos.numpy()[:n],d.frame.numpy()[:n,0],force.numpy()[:,0])

    def read(self,requests):
        with wp.ScopedStream(self.stream,sync_enter=False):
            stop_flags=~int(mjw.OverflowType.BADQACC | mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS)
            flags=self.data.overflow.numpy() & stop_flags
            if np.any(flags):
                affected=[(req.scene,req.seed,mjw.OverflowType(int(flag)).name)
                          for req,flag in zip(requests,flags,strict=True) if flag]
                raise RuntimeError(f'MJWarp 缓冲溢出 {affected}，请检查 simulation.cuda.nconmax/nccdmax/njmax '
                                   f'(nworld={self.size}, naconmax={self.data.naconmax}, '
                                   f'naccdmax={self.data.naccdmax}, njmax={self.data.njmax})')
            reasons=self.reason.numpy()
            steps=self.steps.numpy()
            contacts=self._contacts() if any(r.contacts and not reason for r,reason in zip(requests,reasons,strict=True)) else None
            mjw.get_state(self.model,self.data,self.state,int(STATE))
            rows=self.state.numpy()
        results=[]
        for lane,(request,row,reason,count) in enumerate(zip(requests,rows,reasons,steps,strict=True)):
            packet=None
            if not reason:
                end=request.data.time+int(count)*request.model.opt.timestep
                mujoco.mj_setState(request.model,request.data,row.astype(np.float64),STATE)
                request.data.time=end
                if contacts is not None and request.contacts:
                    mask=contacts[0]==lane
                    packet=tuple(values[mask] for values in contacts[1:])
            results.append(StepResult(int(count),(None,'invalid_physics','invalid_workspace')[reason],packet))
        return results


class CudaPhysics:
    """将兼容的刚体回合合批，不同模型组在独立流重叠执行。"""

    def __init__(self,settings,device):
        self.device=wp.get_device(device)
        self.batch_size=settings['batch_size']
        self.sizing={key:settings[key] for key in ('nconmax','nccdmax','njmax') if settings.get(key) is not None}
        self.metadata={'physics_backend':'cuda','mujoco_warp_version':version('mujoco-warp'),
                       'warp_version':wp.__version__}
        self.models={}
        self.groups={}
        self.physics_s=0.
        self.physics_steps=0
        self.peak_worlds=0
        self.peak_groups=0
        self.peak_native_batch=0

    def clear(self):
        """释放本批模型和步进图。"""
        if self.device.is_cuda:
            wp.synchronize_device(self.device)
        self.groups.clear()
        self.models.clear()

    def step(self,requests):
        """先提交各流，再回收数据，保持调用方回合顺序。"""
        start=time.perf_counter()
        batches=defaultdict(list)
        for index,request in enumerate(requests):
            key=id(request.model)
            if key not in self.models:
                self.models[key]=(key,None) if request.model.nflex else _rigid_model(request.model)
            signature,_=self.models[key]
            batches[(request.scene,signature,request.count)].append(index)
        results=[None]*len(requests)
        with wp.ScopedDevice(self.device):
            active={}
            for indices in batches.values():
                group_requests=[requests[i] for i in indices]
                key=tuple(id(req.model) for req in group_requests)
                group=self.groups.get(key)
                if group is None:
                    variants=[self.models[model_id][1] for model_id in key] if len(key)>1 else None
                    try:
                        group=_Group(group_requests,variants,self.device,self.sizing)
                    except (ValueError,NotImplementedError) as error:
                        raise ValueError(f'MJWarp 无法装载 {group_requests[0].scene}: {error}') from error
                active[key]=group
                group.launch(group_requests)
            self.groups=active
            for (indices,group) in zip(batches.values(),active.values(),strict=True):
                for index,result in zip(indices,group.read([requests[i] for i in indices]),strict=True):
                    results[index]=result
        self.physics_s+=time.perf_counter()-start
        self.physics_steps+=sum(result.steps for result in results)
        self.peak_worlds=max(self.peak_worlds,len(requests))
        self.peak_groups=max(self.peak_groups,len(batches))
        self.peak_native_batch=max(self.peak_native_batch,max(map(len,batches.values())))
        return results
