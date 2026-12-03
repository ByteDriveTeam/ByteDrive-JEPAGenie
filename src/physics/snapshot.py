"""记录积分前状态与同次求解结果，避免步进后新旧时刻混合。

模块: src/physics/snapshot.py
依赖: mujoco, numpy, 标准库
读取配置: —
对外接口: snapshot, advance, restore, state_attributes, ModelTracker
"""

import json

import numpy as np
import mujoco

STATE = mujoco.mjtState.mjSTATE_INTEGRATION
# 每行: geom1/2, dist, position[3], contact frame[9], wrench on geom2[6]。
CONTACT_WIDTH = 21
MODEL_FIELDS = ('geom_rgba','geom_friction','geom_pos','geom_quat','geom_size',
                'body_mass','body_inertia','body_ipos','body_iquat','body_pos','body_quat',
                'cam_pos','cam_quat','cam_fovy','light_pos','light_dir','light_diffuse',
                'light_specular','light_ambient','pair_friction','pair_solref','pair_solimp',
                'geom_solref','geom_solimp')


class ModelTracker:
    """逐帧检测受支持模型数组变化；回放累积应用完整字段补丁。"""
    def __init__(self, model):
        self.previous = {name:getattr(model,name).copy() for name in MODEL_FIELDS}

    def changes(self, model):
        """返回变更字段的新值，并更新追踪基线。"""
        patch = {}
        for name, previous in self.previous.items():
            current = getattr(model,name)
            if current.shape != previous.shape:
                raise ValueError('回合内禁止修改模型拓扑')
            if not np.array_equal(current, previous):
                patch[name] = current.tolist()
                self.previous[name] = current.copy()
        return patch


def state_attributes(model):
    """生成归档和跨版本重放共用的 MuJoCo 积分状态头。"""
    layout=[]
    offset=0
    for name,flag in mujoco.mjtState.__members__.items():
        bit=int(flag)
        if name=='mjNSTATE' or bit==0 or bit&(bit-1):
            continue
        size=mujoco.mj_stateSize(model,flag)
        layout.append({'name':name,'bit':bit,'offset':offset,'size':size})
        offset+=size
    return {'state_spec':int(STATE),'state_layout':json.dumps(layout),'nq':model.nq,'nv':model.nv}


def _state(model, data):
    result = np.empty(mujoco.mj_stateSize(model,STATE), dtype=np.float64)
    mujoco.mj_getState(model,data,result,STATE)
    return result


def snapshot(model, data, entity_names, action, terminal=False):
    """在隔离副本求解当前帧，保存其输入与输出；不改变真实轨迹。

    记录的 contact/qacc 均来自副本在 state 时间点的一次 mj_forward。
    输入 warmstart 与输出 qacc 分别存储；重建力图使用原始 wrench。
    """
    state = _state(model,data)
    obs = mujoco.MjData(model)
    mujoco.mj_setState(model,obs,state,STATE)
    mujoco.mj_forward(model,obs)
    mujoco.mj_rnePostConstraint(model,obs)
    contacts = np.empty((obs.ncon,CONTACT_WIDTH),np.float64)
    source = obs.contact
    contacts[:,:2] = source.geom
    contacts[:,2] = source.dist
    contacts[:,3:6] = source.pos
    contacts[:,6:15] = source.frame
    for i in range(obs.ncon):
        mujoco.mj_contactForce(model,obs,i,contacts[i,15:])
    bodies = np.empty((len(entity_names),19),np.float64)
    # body ID 传给空间运动接口时使用质心坐标架。转换为明确的 xyz/wxyz 顺序。
    for i,name in enumerate(entity_names):
        body_id = model.body(name).id
        velocity = np.empty(6); acceleration = np.empty(6)
        mujoco.mj_objectVelocity(model,obs,mujoco.mjtObj.mjOBJ_BODY,body_id,velocity,0)
        mujoco.mj_objectAcceleration(model,obs,mujoco.mjtObj.mjOBJ_BODY,body_id,acceleration,0)
        # RNE 在世界根处引入 -gravity，接口返回的平移分量带此偏置。
        # 这里保存惯性系运动学加速度：静止物体为 0，自由落体为 gravity。
        if not (model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_GRAVITY)):
            acceleration[3:] += model.opt.gravity
        bodies[i] = np.concatenate((obs.xipos[body_id],obs.xquat[body_id],velocity[3:],velocity[:3],acceleration[3:],acceleration[:3]))
    frame = {'time':float(obs.time),'state':state,'qacc':obs.qacc.copy(),
             'qacc_warmstart':data.qacc_warmstart.copy(),'bodies':bodies,'contacts':contacts,
             'action':str(action),'terminal':bool(terminal),'evaluation':'isolated_forward'}
    return frame,obs


def advance(model,data,steps):
    """用已设定控制推进整数个物理步。"""
    count=len(range(steps))
    if count:
        mujoco.mj_step(model,data,nstep=count)
    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        raise FloatingPointError('物理状态出现非有限数')


def restore(model, frame, patches=(), data=None, recompute_constants=False):
    """恢复模型属性与状态，只更新几何/速度，不重算接触力覆盖记录值。"""
    inertia_changed = recompute_constants
    for patch in patches:
        for name,value in patch.items():
            if name not in MODEL_FIELDS:
                raise ValueError(f'未知模型属性补丁: {name}')
            getattr(model,name)[:] = value
            inertia_changed |= name.startswith('body_') or name == 'geom_size'
    if data is None:
        data = mujoco.MjData(model)
    else:
        mujoco.mj_resetData(model, data)
    if inertia_changed:
        mujoco.mj_setConst(model,data)
    mujoco.mj_setState(model,data,frame['state'],STATE)
    mujoco.mj_fwdPosition(model,data)
    mujoco.mj_fwdVelocity(model,data)
    data.qacc[:] = frame['qacc']
    return data
