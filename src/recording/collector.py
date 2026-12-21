"""协调回合初始化、控制、物理快照、多模态记录及资源生命周期。

模块: src/recording/collector.py
依赖: mujoco, numpy, config, src.scene, src.physics, src.control, src.sensors, src.execution, data
读取配置: 全部
对外接口: RecordSession, collect
"""

from datetime import datetime,timezone
from pathlib import Path
from itertools import islice
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import time
import numpy as np
import mujoco
from config import project_path,target_is_hidden
from src.scene import load_scene,sample_goal
from src.physics import snapshot,advance,state_attributes,ModelTracker,Step,run_episodes,collection_backend
from src.control import make_controller,apply_action,task_metrics
from src.sensors import CameraSuite,ForceEstimator
from data import EpisodeWriter,save_bundle
from src.scene.checks import validate_scene
from src.execution import episode_map


def _finish_writer(writer,status,metrics):
    """接收独立写入器所有权；后台任务不引用 MuJoCo 模型或 OpenGL 上下文。"""
    try:
        writer.finish(status,metrics)
    except BaseException as error:
        if not writer.closed:
            writer.abort(error)
        raise


class RecordSession:
    """外部程序可用相同接口提交 model/data/action，所有必存元数据自动提取。"""
    def __init__(self,path,cfg,spec,model,seed):
        self.cfg,self.spec,self.model=cfg,spec,model
        validate_scene(spec,model,cfg)
        self.path=Path(path)
        key=save_bundle(self.path.parent,spec,model)
        self.writer=EpisodeWriter(self.path,cfg,key,spec,seed)
        self.writer.set_attributes(**state_attributes(model))
        self.tracker=ModelTracker(model)
        self.cameras=CameraSuite(model,cfg['cameras'],spec.entities,hide_target=target_is_hidden(cfg))
        self.force=ForceEstimator(model,spec.surfaces,cfg['force'],spec.sampler_plugin)
        self.timings={'snapshot_s':0.,'force_s':0.,'render_s':0.,'write_s':0.}
        self._flow_pending=None
        self._flow_projections={}
        self.closed=False

    def record(self,data,action,terminal=False,event=None):
        """提交当前输出时刻；返回供控制/验收使用的同步 frame 与观测副本。"""
        t=time.perf_counter()
        frame,obs=snapshot(self.model,data,list(self.spec.entities),action,terminal)
        self.timings['snapshot_s']+=time.perf_counter()-t
        index=self.writer.count
        enabled={name for name,setting in self.cfg['modalities'].items() if setting['enabled'] and index % setting['every'] == 0}
        if 'seg' in enabled and 'semantic' in self.cfg['modalities']['seg']:
            enabled.remove('seg')
            segmentation = self.cfg['modalities']['seg']
            if segmentation['semantic']:
                enabled.add('seg_semantic')
            if segmentation['instance']:
                enabled.add('seg_instance')
        arrays,diagnostics={},{}
        t=time.perf_counter()
        if enabled & {'cube_force','table_force'}:
            values,diagnostics=self.force.estimate(obs,frame['contacts'],enabled)
            arrays.update(values)
        self.timings['force_s']+=time.perf_counter()-t
        t=time.perf_counter()
        camera_names=enabled & {'rgb','depth','seg','seg_semantic','seg_instance'}
        if 'flow' in enabled or self._flow_pending is not None:
            camera_names.update(('depth','seg_geom'))
        raw_camera=self.cameras.render(obs,camera_names) if camera_names else {}
        arrays.update({name:value for name,value in raw_camera.items() if
                       name.rsplit('/',1)[-1] != 'seg_geom' and
                       (not name.rsplit('/',1)[-1].startswith('depth') or 'depth' in enabled)})
        geometry=None
        if 'flow' in enabled or self._flow_pending is not None:
            from src.reconstruction import geometry_flow
            geometry=self.cameras.geometry(obs,raw_camera,index=index,time=frame['time'])
            if self._flow_pending is not None:
                previous=self._flow_pending
                values,pair=geometry_flow(previous,geometry,self._flow_projections)
                self.writer.add_modalities(previous['index'],values,{key:value for key,value in pair.items() if key != 'calibration'})
                self._flow_pending=None
        calibration=self.cameras.calibration(obs)
        self.timings['render_s']+=time.perf_counter()-t
        t=time.perf_counter()
        baselines=self.cameras.depth_baselines(obs,self.writer.archive.settings['baseline_classes']) if 'depth' in enabled else None
        recorded_event=dict(event or {})
        if 'goal' in self.spec.task:
            recorded_event.setdefault('goal',np.asarray(self.spec.task['goal']).tolist())
        self.writer.append(frame,arrays,self.tracker.changes(self.model),diagnostics,calibration,recorded_event,baselines)
        if 'flow' in enabled:
            self._flow_pending=geometry
        self.timings['write_s']+=time.perf_counter()-t
        return frame,obs

    def finish(self,status,metrics=None,executor=None):
        """结束回合；可将独立写入器交给执行器，返回 Future，默认同步发布。"""
        try:
            if self._flow_pending is not None:
                from src.reconstruction import geometry_flow
                values,pair=geometry_flow(self._flow_pending,None)
                self.writer.add_modalities(self._flow_pending['index'],values,{key:value for key,value in pair.items() if key != 'calibration'})
                self._flow_pending=None
            details=deepcopy({**(metrics or {}),'timings':self.timings})
            if executor is None:
                _finish_writer(self.writer,status,details)
            else:
                try:
                    return executor.submit(_finish_writer,self.writer,status,details)
                except BaseException as error:
                    self.writer.abort(error);raise
        finally:
            self._flow_pending=None;self._flow_projections.clear()
            self.cameras.close(); self.closed=True

    def __enter__(self):
        return self

    def __exit__(self,kind,value,trace):
        if not self.closed:
            try:
                self.writer.abort(value or '会话未显式 finish')
            finally:
                self._flow_pending=None;self._flow_projections.clear()
                self.cameras.close();self.closed=True


def collect(cfg,progress=print):
    """完成后才返回；单进程重叠最多两个缓冲，多进程各拥有一个回合。"""
    backend=collection_backend(cfg,push_t=True)
    workers=min(cfg['storage'].get('episode_workers',1),cfg['simulation']['episodes'])
    if workers > 1:
        results=[None]*cfg['simulation']['episodes']
        jobs=((cfg,index) for index in range(len(results)))
        for index,result in episode_map(_collect_episode,jobs,workers):
            results[index]=result
            if progress:
                progress(f'finished seed={result["seed"]} path={result["path"]}')
        return results
    overlap=(cfg['storage'].get('overlap_episodes',False) and
             cfg['storage'].get('write_mode','episode') == 'episode' and cfg['simulation']['episodes'] > 1)
    if overlap:
        with ThreadPoolExecutor(max_workers=1,thread_name_prefix='episode-save') as executor:
            return _collect(cfg,progress,executor,backend=backend)
    return _collect(cfg,progress,None,backend=backend)


def _collect_episode(job):
    """子进程只接收配置和回合索引，保留原种子派生及记录配置。"""
    cfg,index=job
    return _collect(cfg,None,None,(index,))[0]


def _collect(cfg,progress,executor,episode_indices=None,*,backend=None):
    """主线程持有物理和渲染资源，只挂起一个后台写入。"""
    root=project_path(cfg['storage']['output'])
    results=[]
    pending=None

    def finish(session,status,metrics):
        nonlocal pending
        if pending is not None:
            pending.result()
        pending=session.finish(status,metrics,executor)
        return pending

    indices=iter(range(cfg['simulation']['episodes']) if episode_indices is None else episode_indices)
    size=backend.batch_size if backend is not None else 1
    while batch:=list(islice(indices,size)):
        if pending is not None and pending.done():
            pending.result()
        results.extend(run_episodes((_episode(cfg,root,index,progress,finish,backend) for index in batch),backend))
    if pending is not None:
        pending.result()
        if progress:
            progress(f'finished all {len(results)} episodes; files published')
    if backend is not None and progress:
        progress(f'cuda steps={backend.physics_steps} physics_wall_s={backend.physics_s:.3f} '
                 f'peak_worlds={backend.peak_worlds} peak_native_batch={backend.peak_native_batch}')
    return results


def _episode(cfg,root,episode,progress,finish,backend):
    seed=cfg['simulation']['seed']+episode
    streams=np.random.SeedSequence(seed).spawn(3)
    setup_start=time.perf_counter()
    spec=load_scene(cfg,np.random.default_rng(streams[0]))
    model=spec.compile(); data=mujoco.MjData(model)
    settle=round(cfg['simulation']['settle_s']*cfg['simulation']['physics_hz'])
    if backend is None:
        advance(model,data,settle)
    elif (yield Step(model,data,settle,'push_t',seed)).reason:
        raise FloatingPointError(f'Push T seed={seed} 沉降时物理状态失效')
    # 回合时间从接触稳定后归零，初始状态中保留 settle 后的 warmstart。
    data.time=0.
    mujoco.mj_fwdPosition(model,data); mujoco.mj_fwdVelocity(model,data)
    policy=make_controller(cfg,np.random.default_rng(streams[1]))
    goal_rng=np.random.default_rng(streams[2])
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    root.mkdir(parents=True,exist_ok=True)
    path=root/f'episode_{seed:06d}_{stamp}.h5'
    setup_s=time.perf_counter()-setup_start
    max_frames=round(cfg['simulation']['duration_s']*cfg['simulation']['frame_hz'])
    steps=cfg['simulation']['physics_hz']//cfg['simulation']['frame_hz']
    success_count=0; best=np.inf; last_progress=0.; loop_start=time.perf_counter(); physics_s=0.; policy_s=0.
    end_on_success=cfg['simulation'].get('end_on_success',True)
    status='timeout' if end_on_success else 'duration'
    goal_index=0; goals_reached=0; last_goal_time=0.; clutter_contact_frames=0
    resample_enabled=(not end_on_success and cfg['scene']['provider'] == 'builtin'
                      and cfg['scene'].get('sampling',{}).get('mode') == 'table')
    t_boxes=[(box['center'],box['half_size']) for box in spec.task.get('t_boxes',[])]
    clutter_bodies={model.body(name).id for name,entity in spec.entities.items() if entity.get('role') == 'clutter'}
    actors={model.body(spec.task[name]).id for name in ('t_body','pusher_body') if name in spec.task}
    with RecordSession(path,cfg,spec,model,seed) as session:
        if backend is not None:
            session.writer.set_attributes(**backend.metadata)
        for index in range(max_frames+1):
            mujoco.mj_fwdPosition(model,data); mujoco.mj_fwdVelocity(model,data)
            metrics=task_metrics(model,data,spec.task)
            if metrics['distance'] < best-cfg['controller']['progress_minimum_m']:
                best=metrics['distance']; last_progress=float(data.time)
            passed=metrics['distance'] <= cfg['controller']['success_distance'] and metrics['speed'] <= cfg['controller']['success_speed']
            success_count=success_count+1 if passed else 0
            goal_reached=success_count == cfg['controller']['success_frames']
            goals_reached+=int(goal_reached)
            if end_on_success and success_count >= cfg['controller']['success_frames']:
                status='success'
            terminal=status == 'success' or index == max_frames
            # 卡滞作为事件报告；仍允许规划器在剩余时限内重新接触。
            stalled=float(data.time)-last_progress > cfg['controller']['progress_timeout_s']
            goal_event={}
            period=cfg['controller'].get('goal_resample_s',0)
            periodic=period > 0 and float(data.time)-last_goal_time+1e-12 >= period
            if resample_enabled and not terminal and (goal_reached or periodic or stalled):
                previous_goal=list(spec.task['goal']); previous_metrics=metrics.copy()
                t_id=model.body(spec.task['t_body']).id
                rotation=data.xmat[t_id].reshape(3,3)[:2,:2]
                goal=sample_goal(goal_rng,data.xipos[t_id,:2],rotation,t_boxes,cfg['scene'])
                spec.task['goal']=goal.tolist()
                model.body_pos[model.body('target').id,:2]=goal
                mujoco.mj_fwdPosition(model,data); mujoco.mj_fwdVelocity(model,data)
                goal_index+=1; last_goal_time=float(data.time)
                goal_event={'previous_goal':previous_goal,'previous_goal_metrics':previous_metrics,
                            'goal_change_reason':'reached' if goal_reached else ('stalled' if stalled else 'periodic')}
                success_count=0; best=np.inf; last_progress=float(data.time)
                if hasattr(policy,'reset'):
                    policy.reset()
                metrics=task_metrics(model,data,spec.task)
            t=time.perf_counter()
            action='STOP' if terminal else policy.choose(model,data,spec.task)
            policy_s+=time.perf_counter()-t
            apply_action(model,data,spec.task,action)
            event={'metrics':metrics,'stalled':stalled,'controller_stage':getattr(policy,'mode',cfg['controller']['mode']),
                   'goal_reached':goal_reached,'goal_changed':bool(goal_event),'goal_index':goal_index,**goal_event}
            if 'goal' in spec.task:
                event['goal']=list(spec.task['goal'])
            frame,_=session.record(data,action,terminal,event)
            for contact in frame['contacts']:
                first,second=model.geom_bodyid[contact[:2].astype(int)]
                if contact[15] > 1e-6 and ((first in clutter_bodies and second in actors) or
                                          (second in clutter_bodies and first in actors)):
                    clutter_contact_frames+=1
                    break
            if terminal:
                break
            t=time.perf_counter()
            if backend is None:
                advance(model,data,steps)
            elif (yield Step(model,data,steps,'push_t',seed)).reason:
                raise FloatingPointError(f'Push T seed={seed} 物理状态失效')
            physics_s+=time.perf_counter()-t
            if progress and index % (cfg['simulation']['frame_hz']*5) == 0:
                progress(f'seed={seed} frame={index}/{max_frames} distance={metrics["distance"]:.4f} m')
        metrics.update(setup_s=setup_s,loop_s=time.perf_counter()-loop_start,physics_s=physics_s,policy_s=policy_s,
                       frames=session.writer.count,seed=seed,goals_reached=goals_reached,goal_changes=goal_index,
                       clutter_contact_frames=clutter_contact_frames)
        pending=finish(session,status,metrics)
    if progress:
        phase='encoding' if pending is not None else 'finished'
        progress(f'{phase} seed={seed} status={status} distance={metrics["distance"]:.4f} path={path}')
    return {'path':str(path),'status':status,**metrics}
