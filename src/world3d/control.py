"""双臂笛卡尔反馈、物理抓持和工作区约束。

模块: src/world3d/control.py
依赖: mujoco, numpy, src.world3d.scene
读取配置: world3d（由采集器传入）
对外接口: ArmControl, Grasp, Command
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from src.sensors import FINGER_INNER_COSINE
from .scene import ARM_NAMES


@dataclass(frozen=True)
class Grasp:
    """任务中可抓取的实体，锚点从仿真状态读取。"""

    body: str
    site: str | None = None


@dataclass(frozen=True)
class Command:
    """单臂期望交互位姿、闭合状态和抓持目标。"""

    position: np.ndarray
    closed: bool = False
    grasp: Grasp | None = None
    pitch: float = 0.0
    yaw: float = 0.0
    speed_scale: float = 1.0
    roll: float = 0.0


def _rotation_error(current,target):
    current_quaternion=np.empty(4)
    target_quaternion=np.empty(4)
    axis_angle=np.empty(3)
    mujoco.mju_mat2Quat(current_quaternion,current.ravel())
    mujoco.mju_mat2Quat(target_quaternion,target.ravel())
    mujoco.mju_subQuat(axis_angle,target_quaternion,current_quaternion)
    return current@axis_angle


def _orientation(side,pitch,yaw=0.,roll=0.):
    c,s=np.cos(pitch),np.sin(pitch)
    sign=1 if side==0 else -1
    base=np.array([[sign*c,0,sign*s],[0,sign,0],[-s,0,c]])
    if yaw:
        a,b=np.cos(yaw),np.sin(yaw)
        base=np.array([[a,-b,0],[b,a,0],[0,0,1]])@base
    if roll:
        a,b=np.cos(roll),np.sin(roll)
        base=base@np.array([[1,0,0],[0,a,-b],[0,b,a]])
    return base


def _bounded_delta(delta,limit):
    return delta*min(1.0,limit/max(np.linalg.norm(delta),1.e-12))


def _grip_contacts(model,data,pad_owners):
    wrench=np.empty(6)
    for index in range(data.ncon):
        contact=data.contact[index]
        if contact.efc_address>=0 and any(geom in pad_owners for geom in contact.geom):
            mujoco.mj_contactForce(model,data,index,wrench)
            yield contact.geom,contact.flex,contact.pos,contact.frame[:3],wrench[0]


class ArmControl:
    """使用可达的增量逆解和位置执行器，通过双方指腹接触验证抓持。"""

    joint_names=('waist','shoulder','elbow','forearm_roll','wrist_angle','wrist_rotate')

    def __init__(self,model,data,settings,workspace,*,minimum_z_m=.023):
        self.model,self.data,self.settings=model,data,settings
        self.servo=settings['servo']
        self.lower,self.upper=np.asarray(workspace,dtype=float)
        margin=settings['workspace_margin_m']
        self.safe_lower=self.lower+margin
        self.safe_upper=self.upper-margin
        self.safe_lower[2]=max(self.safe_lower[2],minimum_z_m)
        self.sites=[model.site(arm+'/interaction').id for arm in ARM_NAMES]
        self.finger_sites=np.array([[model.site(f'{arm}/{finger}_finger').id for finger in ARM_NAMES] for arm in ARM_NAMES])
        self.joints=[[model.joint(f'{arm}/{joint}').id for joint in self.joint_names] for arm in ARM_NAMES]
        self.qpos=model.jnt_qposadr[self.joints]
        self.dofs=model.jnt_dofadr[self.joints]
        self.actuators=np.array([[model.actuator(f'{arm}/{name}').id for name in self.joint_names] for arm in ARM_NAMES])
        self.fingers=np.array([model.actuator(arm+'/gripper').id for arm in ARM_NAMES])
        self.pads=np.array([[model.geom(f'{arm}_{finger}_pad').id for finger in ARM_NAMES] for arm in ARM_NAMES])
        self.bases=np.array([model.body(arm+'/base_link').id for arm in ARM_NAMES])
        self.pad_owners={int(gid):divmod(index,2) for index,gid in enumerate(self.pads.flat)}
        self.grips=[None,None]
        self.ik=mujoco.MjData(model)
        self.position_jacobian=np.empty((3,model.nv))
        self.rotation_jacobian=np.empty_like(self.position_jacobian)
        self.regularization=np.eye(6)*settings['ik_damping']**2
        self.park=np.array([[-0.168,-0.054,0.106],[0.152,-0.054,0.106]])
        self.park=np.clip(self.park,self.safe_lower,self.safe_upper)
        self.desired=self.park.copy()

    def initialize(self):
        """仅回合初始化允许写关节位置，从 ALOHA 中立姿态解到工作区内。"""
        self.data.qpos[self.qpos]=[0,-0.96,1.16,0,-0.3,0]
        for arm in ARM_NAMES:
            for finger in ARM_NAMES:
                self.data.qpos[self.model.joint(f'{arm}/{finger}_finger').qposadr]=self.servo['jaw_open_m']
        self.ik.qpos[:]=self.data.qpos
        for index in range(2):
            self._solve(index,self.park[index],_orientation(index,0.14),66,0.26)
        self.data.qpos[self.qpos]=self.ik.qpos[self.qpos]
        self.data.ctrl[self.actuators]=self.data.qpos[self.qpos]
        self.data.ctrl[self.fingers]=self.servo['jaw_open_m']
        mujoco.mj_forward(self.model,self.data)

    def _solve(self,arm,target,rotation,iterations,max_joint_step):
        indices=self.qpos[arm]
        limits=self.model.jnt_range[self.joints[arm]]
        for _ in range(iterations):
            mujoco.mj_kinematics(self.model,self.ik)
            mujoco.mj_comPos(self.model,self.ik)
            site=self.sites[arm]
            distance=target-self.ik.site_xpos[site]
            current=self.ik.site_xmat[site].reshape(3,3)
            error=_rotation_error(current,rotation)
            if np.linalg.norm(distance)<0.001 and np.linalg.norm(error)<0.012:
                break
            mujoco.mj_jacSite(self.model,self.ik,self.position_jacobian,self.rotation_jacobian,site)
            dofs=self.dofs[arm]
            jacobian=np.vstack((self.position_jacobian[:,dofs],0.32*self.rotation_jacobian[:,dofs]))
            delta=jacobian.T@np.linalg.solve(jacobian@jacobian.T+self.regularization,np.r_[distance,0.32*error])
            self.ik.qpos[indices]=np.clip(self.ik.qpos[indices]+_bounded_delta(delta,max_joint_step),
                                             limits[:,0]+0.002,limits[:,1]-0.002)
        return self.ik.qpos[indices]

    def positions(self):
        """返回左右臂交互中心的当前世界坐标。"""
        return self.data.site_xpos[self.sites]

    def outside(self):
        """检测交互中心及两指接触区域是否越出任务裁剪框。"""
        locations=np.concatenate((self.positions(),self.data.site_xpos[self.finger_sites.ravel()]))
        return bool(np.any(locations<self.lower) or np.any(locations>self.upper))

    def update_grips(self,commands,contacts=None):
        """从刚求解的碰撞检测同一目标在两块内侧指腹间承受的夹持力。"""
        model,data=self.model,self.data
        self.grips=[None,None]
        targets={}
        for arm,command in enumerate(commands):
            if not command.closed or command.grasp is None:
                continue
            grasp=command.grasp
            body=model.body(grasp.body).id
            flex_name=grasp.body.rsplit('_',1)[0]
            flex=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_FLEX,flex_name)
            point=data.site_xpos[model.site(grasp.site).id] if grasp.site else data.xpos[body]
            targets[arm]=(body,flex,point)
        if not targets:
            return
        normals=np.zeros((2,2))
        if contacts is None:
            contacts=_grip_contacts(model,data,self.pad_owners)
        for geoms,flexes,position,normal,force in contacts:
            for side,sign in ((0,1),(1,-1)):
                pad=int(geoms[side])
                owner=self.pad_owners.get(pad)
                if owner is None or owner[0] not in targets:
                    continue
                arm,finger=owner
                body,flex,point=targets[arm]
                other=int(geoms[1-side])
                if flex>=0:
                    if flexes[1-side]!=flex or np.linalg.norm(position-point)>self.servo['grasp_radius_m']:
                        continue
                elif other<0 or model.geom_bodyid[other]!=body:
                    continue
                outward=sign*normal
                if outward@data.geom_xmat[pad].reshape(3,3)[:,2]<FINGER_INNER_COSINE:
                    continue
                normals[arm,finger]+=force
        for arm in targets:
            if np.min(normals[arm])>self.servo['grasp_min_normal_n']:
                self.grips[arm]=commands[arm].grasp.body

    def apply(self,commands,dt):
        """计算输出帧动作，仅更新未来积分所用的控制，不移动仿真状态。"""
        self.ik.qpos[:]=self.data.qpos
        result=np.empty((2,10),np.float32)
        for arm,command in enumerate(commands):
            current=self.positions()[arm]
            fingertips=self.data.site_xpos[self.finger_sites[arm]]-current
            minimum=np.maximum(self.safe_lower,self.safe_lower-fingertips.min(axis=0))
            maximum=np.minimum(self.safe_upper,self.safe_upper-fingertips.max(axis=0))
            minimum[2]=self.safe_lower[2]
            goal=np.clip(command.position,minimum,maximum)
            setpoint=self.desired[arm]
            setpoint+=_bounded_delta(goal-setpoint,dt*self.settings['max_speed_m_s']*command.speed_scale)
            setpoint[:]=current+_bounded_delta(setpoint-current,self.servo['lead_m'])
            target=np.clip(setpoint,minimum,maximum)
            rotation=_orientation(arm,command.pitch,command.yaw,command.roll)
            current_quaternion=np.empty(4)
            target_quaternion=np.empty(4)
            angular=np.empty(3)
            mujoco.mju_mat2Quat(current_quaternion,self.data.site_xmat[self.sites[arm]])
            mujoco.mju_mat2Quat(target_quaternion,rotation.ravel())
            mujoco.mju_subQuat(angular,target_quaternion,current_quaternion)
            angular=_bounded_delta(angular,dt*self.settings['max_rotation_rad_s'])
            mujoco.mju_quatIntegrate(current_quaternion,angular,1.)
            mujoco.mju_quat2Mat(rotation.ravel(),current_quaternion)
            joints=self._solve(arm,target,rotation,5,0.08)
            acts=self.actuators[arm]
            bias=self.data.qfrc_bias[self.dofs[arm]]/self.model.actuator_gainprm[acts,0]
            limits=self.model.actuator_ctrlrange[acts]
            previous=self.data.ctrl[acts]
            step=dt*self.settings['max_joint_target_speed_rad_s']
            limited=previous+np.clip(joints+bias-previous,-step,step)
            self.data.ctrl[acts]=np.clip(limited,limits[:,0],limits[:,1])
            self.data.ctrl[self.fingers[arm]]=self.servo['jaw_closed_m' if command.closed else 'jaw_open_m']
            result[arm]=np.r_[target,rotation[:,:2].T.ravel(),float(not command.closed)]
        return result

    def observed(self):
        """返回与点云同步的实际末端位置、6D 旋转和夹爪开度。"""
        rotation=self.data.site_xmat[self.sites].reshape(-1,3,3)[:,:,:2].transpose(0,2,1).reshape(2,6)
        apertures=[]
        for arm in ARM_NAMES:
            joint=self.model.joint(f'{arm}/left_finger')
            low=self.servo['jaw_closed_m']
            span=self.servo['jaw_open_m']-low
            apertures.append(float(np.clip((self.data.qpos[joint.qposadr][0]-low)/span,0,1)))
        return np.column_stack((self.positions(),rotation,apertures)).astype(np.float32)
