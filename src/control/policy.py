"""实现几何反馈/可选预测推动、持续随机 WASD 及按动作段混合探索。

模块: src/control/policy.py
依赖: numpy, mujoco, 标准库, src.scene
读取配置: controller, simulation
对外接口: make_controller, apply_action, task_metrics, FeedbackController
"""

import heapq
import numpy as np
import mujoco
from src.scene.model import load_factory

ACTIONS = {'W':np.array([0.,1.]),'A':np.array([-1.,0.]),'S':np.array([0.,-1.]),'D':np.array([1.,0.]),'STOP':np.array([0.,0.])}


def apply_action(model,data,task,action):
    """应用世界坐标 WASD；外部动作适配器可替换内置执行器。"""
    if 'action_adapter' in task:
        load_factory(task['action_adapter'])(model,data,task,action)
        return
    if action not in ACTIONS:
        raise ValueError(f'未知动作: {action}')
    for index,axis in enumerate(('x','y')):
        data.ctrl[model.actuator('move_'+axis).id] = ACTIONS[action][index]*task['speed']


def task_metrics(model,data,task):
    """返回质心目标距离和平面速度；外部任务可提供 metrics_adapter。"""
    if 'metrics_adapter' in task:
        return load_factory(task['metrics_adapter'])(model,data,task)
    t_id = model.body(task['t_body']).id
    velocity = np.empty(6)
    mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_BODY,t_id,velocity,0)
    return {'distance':float(np.linalg.norm(data.xipos[t_id,:2]-task['goal'])),
            'speed':float(np.linalg.norm(velocity[3:5]))}


class RandomController:
    """等概率抽样 WASD；配置持续时间为零时保持旧的逐帧采样。"""
    def __init__(self,rng,cfg=None):
        self.rng = rng
        self.cfg = cfg
        self.remaining = 0
        self.action = None

    def _hold_frames(self):
        if self.cfg is None or 'action_hold_s' not in self.cfg['controller']:
            return 1
        seconds = self.rng.uniform(*self.cfg['controller']['action_hold_s'])
        return max(1,round(seconds*self.cfg['simulation']['frame_hz']))

    def choose(self,model,data,task):
        if self.remaining <= 0:
            self.action = str(self.rng.choice(['W','A','S','D']))
            self.remaining = self._hold_frames()
        self.remaining -= 1
        return self.action


class CoverageController(RandomController):
    """按持续动作段混合反馈与探索，概率为段比例，不按每帧反复触发。"""
    def __init__(self,rng,cfg,feedback):
        super().__init__(rng,cfg)
        self.feedback = feedback
        self.exploring = False

    @property
    def mode(self):
        return 'explore' if self.exploring else self.feedback.mode

    def reset(self):
        self.feedback.reset()
        self.remaining = 0

    def choose(self,model,data,task):
        if self.remaining <= 0:
            was_exploring = self.exploring
            self.exploring = self.rng.random() < self.cfg['controller']['exploration_probability']
            self.remaining = self._hold_frames()
            if self.exploring:
                self.action = str(self.rng.choice(['W','A','S','D']))
            elif was_exploring:
                self.feedback.reset()
        self.remaining -= 1
        return self.action if self.exploring else self.feedback.choose(model,data,task)


class FeedbackController:
    """先绕到目标反方向，再按几何误差或显式选择的物理预测推动。"""
    def __init__(self,cfg):
        self.cfg = cfg
        self.steps = cfg['simulation']['physics_hz']//cfg['simulation']['frame_hz']
        self.path = []
        self.mode = 'approach'
        self.counter = 0
        self._prediction_model = None
        self._prediction_data = None

    def reset(self):
        """目标变化或探索结束后清除旧路径与推动阶段。"""
        self.path = []
        self.mode = 'approach'
        self.counter = 0

    def _t_geometry(self,model,data,task):
        # 所有 T 碰撞箱体共享 body frame；从该 frame 得到实时盒子变换。
        bid = model.body(task['t_body']).id
        return data.xipos[bid,:2].copy(),data.xmat[bid].reshape(3,3)[:2,:2]

    def _blocked(self,points,center,rotation,task,obstacles=()):
        inflation = task['pusher_half']*np.sqrt(2)+self.cfg['controller']['clearance']
        local = (points-center)@rotation
        blocked = np.any(np.abs(points) > task['table_half']-task['pusher_half']-self.cfg['controller']['clearance'],axis=-1)
        for box in task['t_boxes']:
            blocked |= np.all(np.abs(local-np.array(box['center'][:2])) <= np.array(box['half_size'][:2])+inflation,axis=-1)
        for position, radius in obstacles:
            blocked |= np.linalg.norm(points-position,axis=-1) <= radius+inflation
        return blocked

    def _behind(self,direction,center,rotation,task):
        back = rotation.T@(-direction)
        radius = 0.
        # 从质心射线与各箱体相交，取最后出口；不会错误地穿过 T 的凹角。
        for box in task['t_boxes']:
            c,s = np.array(box['center'][:2]),np.array(box['half_size'][:2])
            lo,hi = -np.inf,np.inf
            for j in range(2):
                if abs(back[j]) < 1e-10:
                    if not c[j]-s[j] <= 0 <= c[j]+s[j]:
                        hi = -np.inf
                    continue
                a,b = (c[j]-s[j])/back[j],(c[j]+s[j])/back[j]
                lo,hi = max(lo,min(a,b)),min(hi,max(a,b))
            if hi >= max(lo,0):
                radius = max(radius,hi)
        return center-direction*(radius+task['pusher_half']*np.sqrt(2)+self.cfg['controller']['approach_gap'])

    def _plan(self,start,goal,center,rotation,task,obstacles=()):
        spacing = self.cfg['controller']['grid_spacing']
        bound = task['table_half']-task['pusher_half']-self.cfg['controller']['clearance']
        axis = np.arange(-bound,bound+spacing*.25,spacing)
        xx,yy = np.meshgrid(axis,axis,indexing='ij')
        grid = np.stack((xx,yy),axis=-1)
        blocked = self._blocked(grid,center,rotation,task,obstacles)
        source = tuple(np.clip(np.rint((start-axis[0])/spacing).astype(int),0,len(axis)-1))
        dest = tuple(np.clip(np.rint((goal-axis[0])/spacing).astype(int),0,len(axis)-1))
        if blocked[dest]:
            free = np.argwhere(~blocked)
            if not len(free):
                return []
            dest = tuple(free[np.argmin(np.linalg.norm(grid[~blocked]-goal,axis=-1))])
        if blocked[source]:
            # 接触后起点可能落入膨胀区。向最近自由单元挖一条逃逸通道，
            # 防止只放开起点却没有可达邻居，继而退化为穿物体的直线动作。
            free=np.argwhere(~blocked)
            if not len(free):
                return []
            escape=free[np.argmin(np.linalg.norm(grid[~blocked]-start,axis=-1))]
            count=max(abs(escape-np.array(source)))+1
            for cell in np.rint(np.linspace(source,escape,count)).astype(int):
                blocked[tuple(cell)]=False
        blocked[source] = False
        frontier = [(0,source)]; cost={source:0}; parent={}
        while frontier:
            _,current=heapq.heappop(frontier)
            if current == dest:
                path=[]
                while current != source:
                    path.append(grid[current]); current=parent[current]
                return path[::-1]
            for di,dj in ((1,0),(-1,0),(0,1),(0,-1)):
                neighbor=(current[0]+di,current[1]+dj)
                if not 0 <= neighbor[0] < len(axis) or not 0 <= neighbor[1] < len(axis) or blocked[neighbor]:
                    continue
                nc=cost[current]+1
                if nc < cost.get(neighbor,np.inf):
                    cost[neighbor]=nc; parent[neighbor]=current
                    priority=nc+abs(neighbor[0]-dest[0])+abs(neighbor[1]-dest[1])
                    heapq.heappush(frontier,(priority,neighbor))
        return []

    def choose(self,model,data,task):
        """逐帧反馈更新；随机动作段由外层 CoverageController 保持。"""
        center,rotation=self._t_geometry(model,data,task)
        obstacles = [(data.xipos[model.body(obj['body']).id,:2].copy(), obj['radius'])
                     for obj in task.get('clutter', [])]
        pusher=data.xipos[model.body(task['pusher_body']).id,:2]
        delta=np.asarray(task['goal'])-center
        distance=np.linalg.norm(delta)
        if distance < self.cfg['controller']['success_distance']:
            return 'STOP'
        direction=delta/max(distance,1e-12)
        behind=self._behind(direction,center,rotation,task)
        lateral=abs(np.cross(np.append(direction,0),np.append(pusher-center,0))[2])
        is_behind=float((center-pusher)@direction) > 0
        if self.mode == 'push' and (lateral > task['pusher_half']*self.cfg['controller']['lateral_limit_half'] or not is_behind):
            self.mode='approach'; self.path=[]
        if self.mode == 'approach':
            if np.linalg.norm(pusher-behind) < self.cfg['controller']['grid_spacing']*self.cfg['controller']['approach_tolerance_grid']:
                self.mode='push'; self.path=[]
            else:
                if not self.path or self.counter % self.cfg['controller']['replan_frames'] == 0:
                    self.path=self._plan(pusher,behind,center,rotation,task,obstacles)
                while self.path and np.linalg.norm(self.path[0]-pusher) < self.cfg['controller']['waypoint_tolerance']:
                    self.path.pop(0)
                waypoint=self.path[0] if self.path else behind
                motion=waypoint-pusher
                self.counter+=1
                return max(('W','A','S','D'),key=lambda a:float(ACTIONS[a]@motion))
        self.counter+=1
        if self.cfg['controller'].get('push_mode','predictive') == 'feedback':
            # 沿目标轴推进，横向偏离越大越优先校正；不依赖预演或接触预测。
            offset=pusher-center
            lateral_offset=offset-direction*float(offset@direction)
            motion=direction-lateral_offset/self.cfg['controller']['push_alignment_m']
            return max(('W','A','S','D'),key=lambda action:float(ACTIONS[action]@motion))
        return self._predict(model,data,task,direction)

    def _predict(self,model,data,task,direction):
        """可选的旧评分策略；每个候选完整复制实时数据，复用预演工作区。"""
        if self._prediction_model is not model:
            self._prediction_model=model
            self._prediction_data=mujoco.MjData(model)
        future=self._prediction_data
        best_action,best_score='STOP',np.inf
        for action in ('W','A','S','D'):
            mujoco.mj_copyData(future,model,data)
            apply_action(model,future,task,action)
            mujoco.mj_step(model,future,nstep=self.cfg['controller']['prediction_frames']*self.steps)
            mujoco.mj_fwdPosition(model,future)
            tpos=future.xipos[model.body(task['t_body']).id,:2]
            ppos=future.xipos[model.body(task['pusher_body']).id,:2]
            target_distance=np.linalg.norm(tpos-task['goal'])
            line_error=abs(np.cross(np.append(direction,0),np.append(ppos-tpos,0))[2])
            separation=np.linalg.norm(ppos-tpos)
            # 无接触时必须优先缩短距离；过高的中心线惩罚会让离散 WASD
            # 在中心线两侧来回切换，永远无法越过 approach_gap。
            score=target_distance+self.cfg['controller']['score_line']*line_error+self.cfg['controller']['score_separation']*separation
            if (ppos-tpos)@direction > 0:
                score+=self.cfg['controller']['score_behind_penalty']
            score+=self.cfg['controller']['score_wall']*max(0,float(np.max(np.abs(ppos)))-task['table_half']+task['pusher_half'])
            if score < best_score:
                best_action,best_score=action,score
        return best_action


def make_controller(cfg,rng):
    """创建内置控制器或实现 choose(model,data,task) 的 Python 插件。"""
    mode=cfg['controller']['mode']
    if mode == 'random':
        return RandomController(rng,cfg)
    if mode == 'feedback':
        feedback = FeedbackController(cfg)
        return CoverageController(rng,cfg,feedback) if cfg['controller'].get('exploration_probability',0) > 0 else feedback
    return load_factory(cfg['controller']['plugin'])(cfg,rng)
