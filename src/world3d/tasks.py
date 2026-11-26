"""六项 ALOHA 操作任务的反馈阶段、分段偏好随机动作和物理成功判据。

模块: src/world3d/tasks.py
依赖: numpy, Pillow, src.world3d.control
读取配置: world3d（由采集器传入）
对外接口: TaskPolicy
"""

from dataclasses import dataclass, replace

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .control import Command, Grasp


@dataclass(frozen=True)
class Phase:
    """一次连续动作的目标和最短保持时间。"""

    name: str
    arms: tuple
    hold_s: float=0.10


def _command(position,closed=False,grasp=None,pitch=0.14):
    return Command(np.asarray(position,dtype=float),closed,grasp,pitch)


def _tilt(angle):
    c,s=np.cos(angle),np.sin(angle)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])


def _mask(polygons,origin,scale,shape):
    image=Image.new('1',shape)
    draw=ImageDraw.Draw(image)
    for polygon in polygons:
        points=np.rint((np.asarray(polygon)-origin)*scale).astype(int)
        draw.polygon([tuple(point) for point in points],fill=1)
    return np.asarray(image)


def _iou(first,second):
    union=np.count_nonzero(first|second)
    return float(np.count_nonzero(first&second)/union) if union else 0.0


class TaskPolicy:
    """按实测状态执行操作；失败尝试之后使用原物理状态继续规划。"""

    faults={'assembly':'off_axis_insertion','cloth':'missed_edge','pusht':'off_center_push',
            'box':'premature_release','rope':'missed_eye','marker':'misaligned_insertion'}

    def __init__(self,control,description,group,rng,settings):
        self.control=control
        self.model,self.data=control.model,control.data
        self.spec=description
        self.name=description['name']
        self.group,self.rng,self.settings=group,rng,settings
        self.phase_index=0
        self.phase_started=0.0
        self.reached_at=None
        self.failure_frame=None
        self.failure_metrics=None
        self.fault_attempted=False
        self.grasped_edges=set()
        self.threaded=False
        self.previous_end=None
        self.random_block_start=None
        self.random_action=None
        span=np.asarray(settings['random_span_m'])
        margin=np.minimum(settings['random_boundary_margin_m'],0.20*(control.upper-control.lower))
        self.random_lower=np.maximum(control.park-span,control.safe_lower+margin)
        self.random_upper=np.minimum(control.park+span,control.safe_upper-margin)
        self.random_lower=np.minimum(self.random_lower,control.park)
        self.random_upper=np.maximum(self.random_upper,control.park)
        self.mask_origin=np.asarray(description['workspace'][0][:2])
        self.mask_scale=400
        extent=np.asarray(description['workspace'][1][:2])-self.mask_origin
        self.mask_shape=tuple(np.ceil(extent*self.mask_scale).astype(int)+1)
        self.phase_label='initial'
        self.sequence=None
        self.release_pose=None
        self.release_until=0.0
        if self.name=='pusht':
            self.target_mask=self._t_mask(np.asarray(self.spec['goal_xy']),self.spec['goal_yaw'])
        elif self.name=='cloth':
            p0,p1=np.asarray(self.spec['fold_target'])
            self.target_mask=_mask([[p0,[p1[0],p0[1]],p1,[p0[0],p1[1]]]],
                                   self.mask_origin,self.mask_scale,self.mask_shape)

    def position(self,body):
        return self.data.xpos[self.model.body(body).id].copy()

    def site(self,name):
        return self.data.site_xpos[self.model.site(name).id].copy()

    def _t_mask(self,position,yaw):
        c,s=np.cos(yaw),np.sin(yaw)
        rotation=np.array([[c,-s],[s,c]])
        polygons=[]
        for half,center in (((0.067,0.015),(0,0.038)),((0.015,0.041),(0,-0.018))):
            box=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*half+center
            polygons.append(box@rotation.T+position)
        return _mask(polygons,self.mask_origin,self.mask_scale,self.mask_shape)

    def _flex(self,name):
        fid=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_FLEX,name)
        start=self.model.flex_vertadr[fid]
        return self.data.flexvert_xpos[start:start+self.model.flex_vertnum[fid]]

    def metrics(self):
        """返回可独立评估的连续指标和本帧成功状态。"""
        if self.name=='pusht':
            body=self.model.body('t_object').id
            position=self.data.xpos[body]
            rotation=self.data.xmat[body].reshape(3,3)
            yaw=np.arctan2(rotation[1,0],rotation[0,0])
            overlap=_iou(self._t_mask(position[:2],yaw),self.target_mask)
            return {'iou':overlap,'yaw':float(yaw),'success':overlap>0.60}
        if self.name=='cloth':
            vertices=self._flex('cloth')
            for arm,corner in enumerate(self.spec['corners']):
                if self.control.grips[arm]==f'cloth_{corner}':
                    self.grasped_edges.add(arm)
            triangles=vertices[np.asarray(self.spec['triangles']),:2]
            mask=_mask(triangles,self.mask_origin,self.mask_scale,self.mask_shape)
            overlap=_iou(mask,self.target_mask)
            height=float(vertices[:,2].max())
            return {'iou':overlap,'grasped_edges':len(self.grasped_edges),'height_m':height,
                    'success':len(self.grasped_edges)==2 and overlap>0.60 and height<0.055}
        if self.name=='box':
            hinge=self.model.joint('lid_hinge')
            angle=abs(float(self.data.qpos[hinge.qposadr][0]))
            speed=abs(float(self.data.qvel[hinge.dofadr][0]))
            return {'angle_rad':angle,'lid_speed_rad_s':speed,'success':angle<0.08 and speed<0.25}
        if self.name=='rope':
            eye=self.position('eye')
            rope=self._flex('rope')
            end=rope[self.spec['rope_end']].copy()
            radial=float(np.linalg.norm((end-eye)[[0,2]]))
            if self.previous_end is not None:
                previous=self.previous_end
                if previous[1]<eye[1]<=end[1]:
                    alpha=(eye[1]-previous[1])/(end[1]-previous[1])
                    crossing=previous+alpha*(end-previous)
                    self.threaded |= bool(np.linalg.norm((crossing-eye)[[0,2]])<0.025)
            near,far=rope[:-1],rope[1:]
            crosses=(near[:,1]<eye[1])&(far[:,1]>=eye[1])
            through=False
            if crosses.any():
                spans=far[crosses]-near[crosses]
                along=(eye[1]-near[crosses,1])/spans[:,1]
                intersections=near[crosses]+along[:,None]*spans
                through=bool(np.any(np.linalg.norm((intersections-eye)[:,[0,2]],axis=1)<0.025))
            self.previous_end=end
            depth=float(end[1]-eye[1])
            self.threaded=(self.threaded or through) and depth>=0
            return {'radial_m':radial,'threaded':self.threaded,'intersects_aperture':through,'depth_m':depth,
                    'success':self.threaded and through and depth>0.019 and radial<0.034}
        piece,fixture=('plug','socket') if self.name=='assembly' else ('marker','holder')
        body=self.model.body(piece).id
        rotation=self.data.xmat[body].reshape(3,3)
        z_axis=rotation[:,2]
        center=self.position(piece)
        base=self.position(fixture)
        tip=center-z_axis*(0.031 if piece=='plug' else 0.060)
        rim=base[2]+(0.048 if piece=='plug' else 0.043)
        radial=float(np.linalg.norm((tip-base)[:2]))
        depth=float(rim-tip[2])
        aligned=float(z_axis[2])
        speed=float(np.linalg.norm(self.data.cvel[body,3:]))
        return {'radial_m':radial,'depth_m':depth,'vertical_alignment':aligned,
                'success':radial<0.009 and 0.018<depth<0.052 and aligned>0.94 and speed<0.07
                and (piece!='marker' or piece not in self.control.grips)}

    def _assembly(self,fault):
        base=self.site('socket_grasp')
        center=self.position('socket')
        peg=self.site('plug_grasp')
        left=Grasp('socket','socket_grasp',True)
        right=Grasp('plug','plug_grasp',True)
        left_hold=_command(base,True,left)
        top=center+[0,0,0.132]
        insert=center+[0,0,0.063]
        perturbation=np.array([0.032,0,0])
        stages=[Phase('approach',( _command(base+[0,0,0.028]),_command(peg+[0,0,0.040]))),
                Phase('grasp',(left_hold,_command(peg,True,right)),0.30),
                Phase('lift',(left_hold,_command(peg+[0,0,0.084],True,right))),
                Phase('align',(left_hold,_command(top+(perturbation if fault else 0),True,right)))]
        if fault:
            stages.extend((Phase('induce_failure',(left_hold,_command(insert+perturbation,True,right)),0.35),
                           Phase('retract',(left_hold,_command(top,True,right)))))
        stages.extend((Phase('insert',(left_hold,_command(insert,True,right)),0.45),
                       Phase('seat',(left_hold,_command(insert-[0,0,0.008],True,right)),0.45)))
        return stages

    def _marker(self,fault):
        marker=self.site('marker_grasp')
        holder=self.position('holder')
        mid=np.array([-0.035,-0.030,0.182])
        left=Grasp('marker','marker_grasp',True)
        right_vertical=Grasp('marker','marker_handoff',True)
        right=Grasp('marker','marker_handoff',True,_tilt(-np.pi/2))
        ready=_command(holder+[0,0,0.221],True,left)
        insert=holder+[0,0,0.117]
        hold=np.array([0.048,-0.023,0.161])
        take=hold+[-0.052,0.002,0]
        park=[_command(point) for point in self.control.park]
        stages=[Phase('reach_cup',(_command(marker+[0,0,0.025]),park[1])),
                Phase('grasp_marker',(_command(marker,True,left),park[1]),0.28),
                Phase('lift_marker',(_command(marker+[0,0,0.073],True,left),park[1])),
                Phase('present_marker',(_command(mid,True,left),_command(mid+[0.055,0,-0.038]))),
                Phase('handoff',(_command(mid,True,left),_command(mid+[0.006,0,-0.052],True,right_vertical)),0.28),
                Phase('in_hand_rotate',(_command(mid+[-0.08,0,0]),_command(hold,True,right)),0.5),
                Phase('take_marker',(_command(take,True,left),_command(hold,True,right)),0.35),
                Phase('align',(ready,park[1]))]
        if fault:
            stages.extend((Phase('induce_failure',(_command(insert+[0.019,0,0],True,left),park[1]),0.3),
                           Phase('retract',(ready,park[1]))))
        stages.extend((Phase('insert',(_command(insert,True,left),park[1]),0.35),
                       Phase('release',(_command(insert),park[1]),0.35),
                       Phase('release_clear',(_command(insert+[0,0,0.04]),park[1]),0.35)))
        return stages

    def _cloth(self,fault):
        corners=self.spec['corners']
        points=self._flex('cloth')[corners].copy()
        # 两侧夹爪各抓同一折叠边的一个端点。
        grips=[Grasp(f'cloth_{index}') for index in corners]
        hover=tuple(_command(point+[0,0,0.04]) for point in points)
        grab=tuple(_command(point,True,grasp) for point,grasp in zip(points,grips))
        stages=[Phase('approach_edge',hover)]
        if fault:
            stages.append(Phase('induce_failure',(grab[0],_command(points[1]+[0,0.045,0.020],True)),0.30))
        stages.append(Phase('grasp_edge',grab,0.30))
        lifted=points.copy()
        lifted[:,:2]=self.spec['original_edge']
        lifted[:,2]=0.077
        folded=lifted.copy()
        folded[:,1]=self.spec['fold_edge_y']+0.004
        folded[:,2]=0.020
        over=folded.copy()
        over[:,2]=0.066
        for name,positions in (('lift_unfurl',lifted),('fold_over',over),('lay_down',folded)):
            stages.append(Phase(name,tuple(_command(point,True,grasp) for point,grasp in zip(positions,grips))))
        stages.extend((Phase('release',tuple(_command(point) for point in folded),0.35),
                       Phase('retreat',tuple(_command(point+[0,0,0.04]) for point in folded),0.35)))
        return stages

    def _box(self,fault):
        points=np.array([self.site('lid_left'),self.site('lid_right')])
        grips=[Grasp('lid','lid_left'),Grasp('lid','lid_right')]
        hinge=self.position('lid')
        stages=[Phase('approach_lid',tuple(_command(point+[0,0,0.04]) for point in points)),
                Phase('grasp_lid',tuple(_command(point,True,grasp) for point,grasp in zip(points,grips)),0.25)]
        for angle,label in ((2.45,'lift_lid'),(1.57,'swing_lid'),(0.60,'lower_lid'),(0.0,'close_lid')):
            target=hinge+np.array([[-0.073,-0.113*np.cos(angle),0.018+0.113*np.sin(angle)],
                                   [0.073,-0.113*np.cos(angle),0.018+0.113*np.sin(angle)]])
            if fault and label=='swing_lid':
                stages.append(Phase('induce_failure',tuple(_command(point) for point in target),0.5))
                break
            stages.append(Phase(label,tuple(_command(point,True,grasp) for point,grasp in zip(target,grips)),0.25))
        return stages

    def _rope(self,fault):
        rope=self._flex('rope')
        first,end=self.spec['rope_fixed'],self.spec['rope_end']
        right=Grasp(f'rope_{first}')
        left=Grasp(f'rope_{end}')
        eye=self.position('eye')
        anchor=eye+[0.006,-0.229,0.025]
        left_pre=_command(rope[end]+[0,0,0.04])
        right_pre=_command(rope[first]+[0,0,0.04])
        right_hold=_command(anchor,True,right)
        stages=[Phase('approach_ends',(left_pre,right_pre)),
                Phase('hold_first_end',(left_pre,_command(rope[first],True,right)),0.25),
                Phase('stretch_rope',(left_pre,right_hold))]
        for index in (end-7,end-3):
            stages.append(Phase('slide_along_rope',(_command(rope[index]+[0,0,0.025]),right_hold)))
        stages.append(Phase('grasp_threading_end',(_command(rope[end],True,left),right_hold),0.25))
        offset=np.array([0.042,0,0]) if fault else np.zeros(3)
        stages.append(Phase('align_eye',(_command(eye+[0,-0.035,0]+offset,True,left),right_hold)))
        stages.append(Phase('induce_failure' if fault else 'thread',(_command(eye+[0,0.045,0]+offset,True,left),right_hold),0.65))
        if fault:
            stages.extend((Phase('retract',(_command(eye+[0,-0.041,0.010]+offset,True,left),right_hold)),
                           Phase('realign_eye',(_command(eye+[0,-0.033,0],True,left),right_hold)),
                           Phase('thread',(_command(eye+[0,0.045,0],True,left),right_hold),1.1)))
        return stages

    def _pusht(self,fault):
        center=self.position('t_object')
        xy=np.asarray(self.spec['goal_xy'])
        vector=xy-center[:2]
        direction=vector/max(np.linalg.norm(vector),1.e-9)
        perpendicular=np.array([-direction[1],direction[0]])
        start=center[:2]-direction*0.100
        side=int(direction[0]<-0.12)
        goal=xy-direction*0.042
        parked=1-side
        rest=self.control.park[parked]+[0.04 if parked==1 else -0.04,-0.09,0.026]
        park=_command(rest,True)
        def pair(point):
            moving=_command(point,True)
            return (moving,park) if side==0 else (park,moving)
        z=0.028
        if fault:
            offset=perpendicular*float(self.rng.uniform(0.004,0.008))
            stop=start+direction*0.086
            return [Phase('approach_off_center',pair([*(start+offset),0.065])),
                    Phase('offset_contact',pair([*(start+offset),z])),
                    Phase('induce_failure',pair([*(stop+offset),z]),0.35)]
        return [Phase('lift_for_push',tuple(_command(point+[0,0,0.042],True)
                                           for point in self.control.positions())),
                Phase('approach_t',pair([*start,0.067])),
                Phase('contact_t',pair([*start,z])),
                Phase('push_t',pair([*goal,z]),0.38),
                Phase('release_t',pair([*goal,0.068]),0.30)]

    def _plan(self):
        fault=self.group=='expert_mixed' and not self.fault_attempted
        return getattr(self,'_'+self.name)(fault)

    def _sample_random_block(self,block_start):
        current=self.control.positions()
        proposals=self.rng.uniform(self.random_lower,self.random_upper,size=(2,2,3))
        farthest=np.argmax(np.linalg.norm(proposals-current,axis=-1),axis=0)
        positions=proposals[farthest,np.arange(2)]
        commands=[]
        for arm,point in enumerate(positions):
            closed=bool(self.rng.integers(2))
            grasp=None
            candidates=self._random_grasps(arm)
            if closed and candidates:
                grasp=next((item for item in candidates if item.body==self.control.grips[arm]),None)
                if grasp is None and self.rng.random()<self.settings['random_grasp_probability']:
                    grasp=candidates[int(self.rng.integers(len(candidates)))]
                    anchor=self.site(grasp.site) if grasp.site else self.position(grasp.body)
                    point=anchor+self.rng.uniform(-0.025,0.025,3)
            positions[arm]=np.clip(point,self.random_lower[arm],self.random_upper[arm])
            commands.append(_command(positions[arm],closed,grasp,pitch=float(self.rng.uniform(0.08,0.19))))

        # 候选共享前进方向，逐帧可在左右或高低方向微调。
        targets=[positions.copy()]
        for arm,delta in enumerate(positions-current):
            distance=np.linalg.norm(delta)
            if distance<1e-9:
                continue
            direction=delta/distance
            side=np.cross(direction,np.eye(3)[np.argmin(np.abs(direction))])
            side/=np.linalg.norm(side)
            vertical=np.cross(direction,side)
            radius=min(self.settings['random_action_offset_m'],0.35*distance)
            for offset in (side,-side,vertical,-vertical):
                target=positions.copy()
                target[arm]=np.clip(positions[arm]+radius*offset,self.random_lower[arm],self.random_upper[arm])
                if not any(np.array_equal(target,existing) for existing in targets):
                    targets.append(target)
        ratio=self.settings['random_probability_ratio']
        weights=self.rng.uniform(1,(1+ratio)/2,len(targets))
        weights[int(self.rng.integers(len(targets)))]=ratio
        self.random_probabilities=weights/weights.sum()
        self.random_probability_metadata=self.random_probabilities.tolist()
        self.random_targets=targets
        self.random_template=commands
        self.random_block_start=block_start

    def _random(self,index):
        span=self.settings['random_preference_frames']
        block_start=index-index%span
        if self.random_block_start!=block_start:
            self._sample_random_block(block_start)
        choice=int(self.rng.choice(len(self.random_targets),p=self.random_probabilities))
        self.random_action={'block_start':block_start,'probabilities':self.random_probability_metadata,
                            'choice':choice}
        return tuple(replace(command,position=point)
                     for command,point in zip(self.random_template,self.random_targets[choice]))

    def _random_grasps(self,arm):
        if self.name=='assembly':
            return (Grasp('socket','socket_grasp',True),Grasp('plug','plug_grasp',True))
        if self.name=='marker':
            return (Grasp('marker','marker_grasp',True),Grasp('marker','marker_handoff',True))
        if self.name=='cloth':
            return (Grasp(f"cloth_{self.spec['corners'][arm]}"),)
        if self.name=='rope':
            role='rope_end' if arm==0 else 'rope_fixed'
            return (Grasp(f"rope_{self.spec[role]}"),)
        if self.name=='box':
            return (Grasp('lid','lid_left' if arm==0 else 'lid_right'),)
        return ()

    def _failure_observed(self,metrics):
        if self.name=='pusht':
            return metrics['iou']<0.60 and np.linalg.norm(self.position('t_object')[:2]-self.fault_start[:2])>0.012
        if self.name=='cloth':
            return len(self.grasped_edges)<2 and bool(self.control.grips[0])
        if self.name=='box':
            return metrics['angle_rad']>0.35 and not any(self.control.grips)
        if self.name=='rope':
            return (not metrics['success'] and metrics['depth_m']>0.012 and metrics['radial_m']>0.030
                    and bool(self.control.grips[0]))
        body='plug' if self.name=='assembly' else 'marker'
        return body in self.control.grips and metrics['radial_m']>0.012 and metrics['depth_m']<0.014

    def choose(self,index,metrics):
        """执行当前阶段，插入可测故障后从实时状态恢复。"""
        if self.group=='random':
            self.phase_label='random'
            return self._random(index)
        if self.data.time<self.release_until:
            self.phase_label='failure_random'
            return self.release_pose
        if self.sequence is None:
            self.sequence=self._plan()
            self.phase_index=0
            self.phase_started=float(self.data.time)
            self.reached_at=None
            self.fault_start=self.position('t_object') if self.name=='pusht' else None
        phase=self.sequence[self.phase_index]
        if self.name=='cloth' and phase.name=='grasp_edge' and self.failure_frame is not None:
            corner=self._flex('cloth')[self.spec['corners'][1]]
            phase=replace(phase,arms=(phase.arms[0],replace(phase.arms[1],position=corner.copy())))
        if self.name=='assembly' and phase.name in ('insert','seat','retract'):
            current=self.position('socket')
            height=0.132 if phase.name=='retract' else (0.055 if phase.name=='seat' else 0.063)
            phase=replace(phase,arms=(phase.arms[0],replace(phase.arms[1],position=current+[0,0,height])))
        positions=np.clip([command.position for command in phase.arms],self.control.safe_lower,self.control.safe_upper)
        reached=np.max(np.linalg.norm(positions-self.control.positions(),axis=1))<self.settings['servo']['phase_tolerance_m']
        now=float(self.data.time)
        if reached and self.reached_at is None:
            self.reached_at=now
        done=(self.reached_at is not None and now-self.reached_at>=phase.hold_s
              or now-self.phase_started>=self.settings['phase_timeout_s'])
        self.phase_label=phase.name
        if done:
            if phase.name=='induce_failure':
                self.fault_attempted=True
                if self._failure_observed(metrics):
                    self.failure_frame=index
                    self.failure_metrics=metrics.copy()
                    self.release_until=now+float(self.rng.uniform(*self.settings['fault_random_hold_s']))
                    self.release_pose=tuple(
                        _command(point+self.rng.uniform(-0.014,0.014,3),command.closed,command.grasp,command.pitch)
                        for point,command in zip(self.control.positions(),phase.arms))
                    if self.name=='cloth':
                        self.release_pose=(phase.arms[0],self.release_pose[1])
                    if self.name=='pusht':
                        self.release_pose=tuple(_command(point+[*self.rng.uniform(-0.005,0.005,2),0.035],True)
                                                for point in self.control.positions())
            if self.sequence is not None:
                self.phase_index+=1
                if self.phase_index>=len(self.sequence):
                    self.sequence=None
            self.phase_started=now
            self.reached_at=None
        return phase.arms
