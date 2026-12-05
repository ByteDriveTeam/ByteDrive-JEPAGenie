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

from .control import Command, Grasp, _orientation
from .failures import StrategicFailure


@dataclass(frozen=True)
class Phase:
    """一次连续动作的目标和最短保持时间。"""

    name: str
    arms: tuple
    hold_s: float=0.10
    acquisition: tuple=()
    lid_goal: float | None=None


def _command(position,closed=False,grasp=None,pitch=0.14,yaw=0.,roll=0.):
    return Command(np.asarray(position,dtype=float),closed,grasp,pitch,yaw,roll=roll)


def _mask(polygons,origin,scale,shape):
    image=Image.new('1',shape)
    draw=ImageDraw.Draw(image)
    pixels=np.rint((np.asarray(polygons)-origin)*scale).astype(int)
    for points in pixels.reshape(len(pixels),-1).tolist():
        draw.polygon(points,fill=1)
    return np.asarray(image)


def _iou(first,second):
    union=np.count_nonzero(first|second)
    return float(np.count_nonzero(first&second)/union) if union else 0.0


class TaskPolicy:
    """按实测状态执行操作；失败尝试之后使用原物理状态继续规划。"""

    def __init__(self,control,description,group,rng,settings):
        self.control=control
        self.model,self.data=control.model,control.data
        self.spec=description
        self.name=description['name']
        self.group,self.rng,self.settings=group,rng,settings
        self.failure_template=None
        if group=='expert_mixed':
            templates=settings['failure_templates'][self.name]
            self.failure_template=templates[int(rng.integers(len(templates)))]
        self.strategic_failure=StrategicFailure(self) if self.failure_template in StrategicFailure.templates else None
        self.phase_index=0
        self.phase_started=0.0
        self.reached_at=None
        self.failure_frame=None
        self.failure_metrics=None
        self.fault_entry=None
        self.fault_attempted=False
        self.grasped_edges=set()
        self.cloth_grip_indices=description.get('corners',())
        self.cloth_aligned=False
        self.cloth_alignment_since=None
        self.threaded=False
        self.previous_end=None
        self.random_block_start=None
        self.random_action=None
        self.expert_frames=0
        self.random_until=0
        self.random_frames=0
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
        self.insertion_release=None
        if self.name=='box':
            self.lid_tools=np.array([self.model.geom(side+'_push_pad').id for side in ('left','right')])
            self.lid_body=self.model.body('lid').id
        if self.name=='pusht':
            self.target_mask=self._t_mask(np.asarray(self.spec['goal_xy']),self.spec['goal_yaw'])
        elif self.name=='cloth':
            polygon=self.spec.get('fold_polygon')
            if polygon is None:
                p0,p1=np.asarray(self.spec['fold_target'])
                polygon=[p0,[p1[0],p0[1]],p1,[p0[0],p1[1]]]
            self.target_mask=_mask([polygon],self.mask_origin,self.mask_scale,self.mask_shape)
            self.unfold_mask=_mask([self.spec['unfold_polygon']],self.mask_origin,self.mask_scale,self.mask_shape)
            self.cloth_triangles=np.asarray(self.spec['triangles'])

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
            for arm,corner in enumerate(self.cloth_grip_indices):
                if self.control.grips[arm]==f'cloth_{corner}':
                    self.grasped_edges.add(arm)
            triangles=vertices[self.cloth_triangles,:2]
            mask=_mask(triangles,self.mask_origin,self.mask_scale,self.mask_shape)
            overlap=_iou(mask,self.target_mask)
            height=float(vertices[:,2].max())
            edge=vertices[self.spec['corners'][1]]-vertices[self.spec['corners'][0]]
            align_iou=_iou(mask,self.unfold_mask)
            edge_angle=float(np.rad2deg(np.arctan2(edge[1],edge[0])))
            aligned=align_iou>.67 and abs(edge_angle)<12 and height<.037
            if not aligned:
                self.cloth_alignment_since=None
            elif self.cloth_alignment_since is None:
                self.cloth_alignment_since=float(self.data.time)
            elif self.data.time-self.cloth_alignment_since>=self.settings['success_hold_s']:
                self.cloth_aligned=True
            delta=vertices[self.spec['corners']]-vertices[self.spec['fixed_corners']]
            edge_error=float(np.linalg.norm(delta[:,:2],axis=1).max())
            return {'iou':overlap,'grasped_edges':len(self.grasped_edges),'height_m':height,
                    'alignment_iou':align_iou,'edge_yaw_deg':edge_angle,'aligned_now':aligned,
                    'cloth_aligned':self.cloth_aligned,'fold_edge_error_m':edge_error,
                    'success':self.cloth_aligned and overlap>0.60 and height<.045 and edge_error<.038}
        if self.name=='box':
            hinge=self.model.joint('lid_hinge')
            angle=abs(float(self.data.qpos[hinge.qposadr][0]))
            speed=abs(float(self.data.qvel[hinge.dofadr][0]))
            contacts=set()
            for contact in self.data.contact:
                first,second=contact.geom
                if first>=0 and second>=0 and contact.dist<0:
                    if self.model.geom_bodyid[first]==self.lid_body and second in self.lid_tools:
                        contacts.add(int(second))
                    if self.model.geom_bodyid[second]==self.lid_body and first in self.lid_tools:
                        contacts.add(int(first))
            return {'angle_rad':angle,'lid_speed_rad_s':speed,'lid_supports':len(contacts),
                    'success':angle<0.08 and speed<0.25}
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
        left=Grasp('socket','socket_grasp')
        right=Grasp('plug','plug_grasp')
        socket_axes=self.data.xmat[self.model.body('socket').id].reshape(3,3)
        plug_axes=self.data.xmat[self.model.body('plug').id].reshape(3,3)
        socket_yaw=np.arctan2(socket_axes[1,0],socket_axes[0,0])
        plug_yaw=np.arctan2(plug_axes[1,0],plug_axes[0,0])
        left_hold=_command(base,True,left,yaw=socket_yaw)
        grab=_command(peg,True,right,pitch=.075,yaw=plug_yaw)
        top=center+[0,0,0.132]
        insert=center+[0,0,0.063]
        perturbation=np.array([0.032,0,0])
        stages=[Phase('approach',(_command(base+[0,0,0.028],yaw=socket_yaw),
                                  replace(grab,position=peg+[0,0,0.040],closed=False))),
                Phase('grasp',(left_hold,grab),0.30),
                Phase('lift',(left_hold,replace(grab,position=peg+[0,0,0.084]))),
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
        left=Grasp('marker','marker_grasp')
        right=Grasp('marker','marker_handoff')
        ready=_command(holder+[0,0,0.221],True,left)
        insert=holder+[0,0,0.117]
        hold=np.array([0.048,-0.023,0.161])
        take=hold+[-0.052,0.002,0]
        park=[_command(point) for point in self.control.park]
        stages=[Phase('reach_cup',(_command(marker+[0,0,0.025]),park[1])),
                Phase('grasp_marker',(_command(marker,True,left),park[1]),0.28),
                Phase('lift_marker',(_command(marker+[0,0,0.073],True,left),park[1])),
                Phase('present_marker',(_command(mid,True,left),_command(mid+[0.055,0,-0.038]))),
                Phase('handoff',(_command(mid,True,left),_command(mid+[0.006,0,-0.052],True,right)),0.28),
                Phase('in_hand_rotate',(_command(mid+[-0.08,0,0]),_command(hold,True,right,pitch=-1.35)),0.5),
                Phase('take_marker',(_command(take,True,left),_command(hold,True,right,pitch=-1.35)),0.35),
                Phase('release_giver',(_command(take,True,left),_command(hold,pitch=-1.35)),.30,(0,)),
                Phase('align',(ready,park[1]))]
        if fault:
            stages.extend((Phase('induce_failure',(_command(insert+[0.019,0,0],True,left),park[1]),0.3),
                           Phase('retract',(ready,park[1]))))
        stages.extend((Phase('insert',(_command(insert,True,left),park[1]),0.35),
                       Phase('release',(_command(insert),park[1]),0.35),
                       Phase('release_clear',(_command(insert+[0,0,0.04]),park[1]),0.35)))
        return stages

    def _insertion_pose(self,arm,command,piece,fixture,axis_length,height,offset=0.,tilt=0.):
        """从实测物体到夹爪的相对姿态求竖直对孔的末端命令。"""
        body=self.model.body(piece).id
        axis=self.data.xmat[body].reshape(3,3)[:,2]
        site=self.control.sites[arm]
        wrist_rotation=self.data.site_xmat[site].reshape(3,3)
        local_axis=wrist_rotation.T@axis
        pitch=tilt-np.arctan2(local_axis[0],np.hypot(*local_axis[1:]))
        tip=self.data.xpos[body]-axis*axis_length
        tip_in_wrist=wrist_rotation.T@(tip-self.data.site_xpos[site])
        goal=self.position(fixture)+[offset,0,height]-_orientation(arm,pitch,command.yaw,command.roll)@tip_in_wrist
        return replace(command,position=goal,pitch=pitch)

    def _cloth(self,fault):
        vertices=self._flex('cloth')
        nx=self.spec['corners'][1]-self.spec['corners'][0]+1
        ny=len(vertices)//nx
        inset=max(1,round((nx-1)/8))
        rows=np.arange(max(ny//2+1,ny-4),ny)
        candidates=rows[:,None]*nx+np.array([inset,nx-1-inset])
        row=int(np.argmax(vertices[candidates,2].min(axis=1)))
        self.cloth_grip_indices=candidates[row].tolist()
        grips=[Grasp(f'cloth_{index}') for index in self.cloth_grip_indices]
        points=vertices[self.cloth_grip_indices].copy()
        def wrists(positions,closed=False):
            return tuple(_command(point,closed,grasp,pitch=.30) for point,grasp in zip(positions,grips))
        hover=wrists(points+[0,0,0.04])
        grab=wrists(points,True)
        stages=[Phase('approach_edge',hover)]
        if fault=='missed_edge':
            stages.append(Phase('induce_failure',(grab[0],_command(points[1]+[0,0.045,0.020],True,pitch=.30)),0.30))
        stages.append(Phase('grasp_edge',grab,0.30))
        width,depth=self.spec['cloth_size_m']
        dx=inset*width/(nx-1)
        dy=(rows[-1]-rows[row])*depth/(ny-1)
        lifted=points.copy()
        lifted[:,:2]=self.spec['original_edge']
        lifted+=np.array([[dx,-dy,0],[-dx,-dy,0]])
        lifted[:,2]=0.044
        folded=lifted.copy()
        folded[:,:2]=self.spec['folded_edge']
        folded+=np.array([[dx,dy,0],[-dx,dy,0]])
        folded[:,2]=0.020
        over=folded.copy()
        over[:,2]=0.066
        aligned=lifted.copy()
        aligned[:,2]=0.018
        aligned[:,1]+=.023
        if fault=='skewed_pull':
            skewed=lifted+np.array([[0,.041,0],[0,-.028,0]])
            stages.append(Phase('induce_failure',wrists(skewed,True),.30))
        lift_again=aligned.copy()
        lift_again[:,2]=0.058
        for name,positions in (('lift_unfurl',lifted),('align_cloth',aligned),('lift_aligned_edge',lift_again),
                               ('fold_over',over),('lay_down',folded)):
            stages.append(Phase(name,wrists(positions,True),0.45 if name=='lay_down' else 0.25))
        stages.extend((Phase('release',wrists(folded),0.35),Phase('retreat',wrists(folded+[0,0,0.04]),0.35)))
        return stages

    def _lid_support(self,angle,clearance,side_offset=0.):
        pitch=.24
        radius=.108
        hinge=self.position('lid')
        rotation=self.data.xmat[self.model.body('box').id].reshape(3,3)
        y=-radius*np.cos(angle)+clearance*np.sin(angle)
        z=radius*np.sin(angle)+clearance*np.cos(angle)
        commands=[]
        for arm,side in enumerate((-1,1)):
            center=hinge+rotation@np.array([side*(.064+side_offset),y,z])
            geom=self.lid_tools[arm]
            local_tool=self.model.geom_pos[geom]-self.model.site_pos[self.control.sites[arm]]
            commands.append(_command(center-_orientation(arm,pitch)@local_tool,True,pitch=pitch))
        return tuple(commands)

    def _box(self,fault):
        start=float(self.data.joint('lid_hinge').qpos[0])
        outside=self._lid_support(start,.027,.075)
        stages=[Phase('approach_lid_side',outside),
                Phase('seat_lid_support',self._lid_support(start,.021),.20)]
        if fault and start>.72:
            goal=min(1.48,start-.27)
            stages.append(Phase('support_lid_partial',self._lid_support(goal,.019),.16,lid_goal=goal))
            withdraw=self._lid_support(goal,.046,.04 if fault=='lost_lid_support' else 0.)
            stages.append(Phase('induce_failure',withdraw,.32))
        else:
            stages.append(Phase('guide_lid_closed',self._lid_support(0.,.018),.25,lid_goal=0.))
        return stages

    def _rope(self,fault,grip_indices=None):
        rope=self._flex('rope')
        first,end=self.spec['rope_fixed'],self.spec['rope_end']
        right_index,left_index=grip_indices or (first+2,end-1)
        right=Grasp(f'rope_{right_index}')
        left=Grasp(f'rope_{left_index}')
        eye=self.position('eye')
        anchor=eye+[0.006,-0.229,0.025]
        left_pre=_command(rope[left_index]+[0,0,0.04],pitch=.30)
        right_pre=_command(rope[right_index]+[0,0,0.04],pitch=.30)
        right_hold=_command(anchor,True,right,pitch=.30)
        stages=[Phase('approach_ends',(left_pre,right_pre)),
                Phase('hold_first_end',(left_pre,_command(rope[right_index],True,right,pitch=.30)),0.25),
                Phase('stretch_rope',(left_pre,right_hold))]
        for index in (end-7,end-3):
            stages.append(Phase('slide_along_rope',(_command(rope[index]+[0,0,0.025]),right_hold)))
        stages.append(Phase('grasp_threading_end',(_command(rope[left_index],True,left,pitch=.30),right_hold),0.25))
        offset=np.array([0.042,0,0]) if fault=='missed_eye' else np.zeros(3)
        stages.append(Phase('align_eye',(_command(eye+[0,-0.035,0]+offset,True,left),right_hold)))
        depth=-.037 if fault=='short_thread' else .045
        stages.append(Phase('induce_failure' if fault else 'thread',
                            (_command(eye+[0,depth,0]+offset,True,left),right_hold),0.65))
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
        if fault=='wrong_direction_push':
            direction=-direction
        elif fault=='sideways_push':
            direction=np.array([-direction[1],direction[0]])
        elif fault=='overshoot_target':
            direction=direction+.40*np.array([-direction[1],direction[0]])
            direction/=np.linalg.norm(direction)
        perpendicular=np.array([-direction[1],direction[0]])
        start=center[:2]-direction*0.100
        side=int(direction[0]<-0.12)
        goal=xy-direction*0.042
        parked=1-side
        rest=self.control.park[parked]+[0.04 if parked==1 else -0.04,-0.09,0.026]
        park=_command(rest,True)
        def pair(point):
            radial=np.asarray(point)[:2]-self.data.xpos[self.control.bases[side],:2]
            sign=1 if side==0 else -1
            yaw=np.arctan2(sign*radial[1],sign*radial[0])
            moving=_command(point,True,pitch=.34,yaw=yaw)
            return (moving,park) if side==0 else (park,moving)
        z=0.031
        if fault in StrategicFailure.templates:
            if fault=='missed_contact':
                start=start+.105*perpendicular
                z=.074
            distance=.21 if fault=='overshoot_target' else .138
            stop=start+direction*distance
            return [Phase('approach_fault_push',pair([*start,.077])),
                    Phase('prepare_fault_push',pair([*start,z])),
                    Phase('strategic_failure',pair([*stop,z]),.35)]
        if fault:
            offset=perpendicular*float(self.rng.uniform(0.004,0.008)) if fault=='off_center_push' else np.zeros(2)
            stop=start+direction*(.086 if fault=='off_center_push' else .101)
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
        fault=self.failure_template if not self.fault_attempted else None
        strategic=self.strategic_failure if fault else None
        if strategic and self.name=='rope':
            phases=self._rope(None,strategic.next_rope_grips())
        else:
            phases=getattr(self,'_'+self.name)(None if strategic else fault)
        if strategic:
            phases=strategic.plan(phases)
        plan=[]
        holding=(None,None)
        for phase in phases:
            if phase.name=='strategic_failure':
                plan.append(phase)
                continue
            next_holding=tuple(command.grasp if command.closed else None for command in phase.arms)
            acquiring=tuple(arm for arm in range(2) if next_holding[arm] is not None and next_holding[arm]!=holding[arm])
            if acquiring:
                seat=tuple(replace(command,closed=False) if arm in acquiring else command
                           for arm,command in enumerate(phase.arms))
                plan.append(Phase('seat_'+phase.name,seat,.12,acquiring))
                phase=replace(phase,acquisition=acquiring)
            plan.append(phase)
            holding=next_holding
        return plan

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
            commands.append(_command(positions[arm],closed,grasp,pitch=float(self.rng.uniform(0.08,0.19)),
                                     roll=float(self.rng.uniform(-0.35,0.35))))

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

    def _random(self,index,block_start=None):
        if block_start is None:
            span=self.settings['random_preference_frames']
            block_start=index-index%span
        if self.random_block_start!=block_start:
            self._sample_random_block(block_start)
        choice=int(self.rng.choice(len(self.random_targets),p=self.random_probabilities))
        self.random_action={'block_start':block_start,'probabilities':self.random_probability_metadata,
                            'choice':choice}
        return tuple(replace(command,position=point)
                     for command,point in zip(self.random_template,self.random_targets[choice]))

    def _explore(self,index):
        span=self.settings['random_preference_frames']
        if index<self.random_until:
            return self._random(index,self.random_until-span)
        if self.expert_frames==span:
            self.expert_frames=0
            if not self.random_frames or self.rng.random()<self.settings.get('expert_random_probability',.25):
                self.random_until=index+span
                self.sequence=None
                self.insertion_release=None
                return self._random(index,index)
        self.expert_frames+=1
        return None

    def _random_grasps(self,arm):
        if self.name=='assembly':
            return (Grasp('socket','socket_grasp'),Grasp('plug','plug_grasp'))
        if self.name=='marker':
            return (Grasp('marker','marker_grasp'),Grasp('marker','marker_handoff'))
        if self.name=='cloth':
            return (Grasp(f"cloth_{self.spec['corners'][arm]}"),)
        if self.name=='rope':
            role='rope_end' if arm==0 else 'rope_fixed'
            return (Grasp(f"rope_{self.spec[role]}"),)
        return ()

    def _failure_observed(self,metrics):
        template=self.failure_template
        if self.name=='pusht':
            return metrics['iou']<0.60 and np.linalg.norm(self.position('t_object')[:2]-self.fault_start[:2])>0.012
        if self.name=='cloth':
            if template=='missed_edge':
                return bool(self.control.grips[0]) and self.control.grips[1] is None
            yaw_change=(metrics['edge_yaw_deg']-self.fault_entry['edge_yaw_deg']+180)%360-180
            return all(self.control.grips) and abs(yaw_change)>10
        if self.name=='box':
            return .35<metrics['angle_rad']<self.fault_start-.22 and metrics['lid_supports']==0
        if self.name=='rope':
            if template=='short_thread':
                return -.075<metrics['depth_m']<-.008 and metrics['radial_m']<.035 and bool(self.control.grips[0])
            return (not metrics['success'] and metrics['depth_m']>0.012 and metrics['radial_m']>0.030
                    and bool(self.control.grips[0]))
        body='plug' if self.name=='assembly' else 'marker'
        if template in ('shallow_seating','shallow_insertion'):
            return (body in self.control.grips and metrics['radial_m']<.010
                    and -.009<metrics['depth_m']<.014 and metrics['vertical_alignment']>.94)
        return body in self.control.grips and metrics['radial_m']>0.012 and metrics['depth_m']<0.014

    def choose(self,index,metrics):
        """执行当前阶段，插入可测故障后从实时状态恢复。"""
        self.random_action=None
        if self.group=='random':
            self.phase_label='random'
            return self._random(index)
        if self.group=='expert_random':
            commands=self._explore(index)
            if commands is not None:
                self.phase_label='expert_random'
                self.random_frames+=1
                return commands
        if self.data.time<self.release_until:
            self.phase_label='failure_random'
            return self.release_pose
        if self.sequence is None:
            self.sequence=self._plan()
            self.phase_index=0
            self.phase_started=float(self.data.time)
            self.reached_at=None
            self.fault_start=self.position('t_object') if self.name=='pusht' else metrics.get('angle_rad')
            self.fault_entry=None
        phase=self.sequence[self.phase_index]
        if self.name=='pusht' and phase.name=='push_t':
            if metrics['success']:
                self.phase_label='settle_t'
                return tuple(replace(command,position=point+[0,0,.035])
                             for command,point in zip(phase.arms,self.control.positions()))
            if metrics['iou']>.43:
                phase=replace(phase,arms=tuple(replace(command,speed_scale=.33) for command in phase.arms))
        if phase.name=='induce_failure' and self.fault_entry is None:
            self.fault_entry=metrics.copy()
        if phase.name=='strategic_failure':
            phase,observed=self.strategic_failure.step(phase,metrics)
            self.phase_label=phase.name
            now=float(self.data.time)
            if observed:
                self._observe_failure(index,metrics,phase,now)
                self.phase_index+=1
                if self.phase_index>=len(self.sequence):
                    self.sequence=None
                self.phase_started=now
                self.reached_at=None
            elif now-self.phase_started>=self.settings['phase_timeout_s']:
                self.sequence=None
            return phase.arms
        if phase.acquisition:
            commands=list(phase.arms)
            for arm in phase.acquisition:
                target=commands[arm].grasp
                if commands[arm].closed and self.control.grips[arm]==target.body:
                    point=self.control.positions()[arm]
                else:
                    point=self.site(target.site) if target.site else self.position(target.body)
                commands[arm]=replace(commands[arm],position=point)
            phase=replace(phase,arms=tuple(commands))
        if self.name=='assembly' and self.control.grips[1]=='plug':
            heights={'align':.108,'retract':.108,'induce_failure':.053,'insert':.018,'seat':.015}
            if phase.name in heights:
                height=heights[phase.name]
                offset=0.
                if phase.name=='induce_failure':
                    if self.failure_template=='shallow_seating':
                        height=.045
                    else:
                        offset=.032
                command=self._insertion_pose(1,phase.arms[1],'plug','socket',.031,height,offset)
                phase=replace(phase,arms=(phase.arms[0],command))
        marker_insert=self.name=='marker' and phase.name=='insert'
        if self.name=='marker':
            heights={'align':.102,'retract':.102,'induce_failure':.041,'insert':.014,
                     'recover_marker_alignment':.077}
            if phase.name in heights and self.control.grips[0]=='marker':
                height=heights[phase.name]
                offset=0.
                if phase.name=='induce_failure':
                    if self.failure_template=='shallow_insertion':
                        height=.037
                    else:
                        offset=.019
                command=self._insertion_pose(0,phase.arms[0],'marker','holder',.060,height,offset)
                phase=replace(phase,arms=(command,phase.arms[1]))
            elif phase.name in ('release','release_clear') and self.insertion_release is not None:
                command=self.insertion_release
                if phase.name=='release_clear':
                    command=replace(command,position=command.position+[0,0,.04])
                phase=replace(phase,arms=(command,phase.arms[1]))
        if phase.lid_goal is not None:
            angle=metrics['angle_rad']
            phase=replace(phase,arms=self._lid_support(max(phase.lid_goal,angle-.15),.018))
        cloth_laying=self.name=='cloth' and phase.name=='lay_down'
        if cloth_laying:
            vertices=self._flex('cloth')
            edge_error=vertices[self.spec['fixed_corners'],:2]-vertices[self.spec['corners'],:2]
            correction=np.column_stack((np.clip(.8*edge_error,-.033,.033),np.zeros(2)))
            phase=replace(phase,arms=tuple(replace(command,position=command.position+delta)
                                         for command,delta in zip(phase.arms,correction)))
        positions=np.clip([command.position for command in phase.arms],self.control.safe_lower,self.control.safe_upper)
        distance=np.linalg.norm(positions-self.control.positions(),axis=1)
        reached=np.max(distance)<self.settings['servo']['phase_tolerance_m']
        if phase.lid_goal is not None:
            reached &= metrics['angle_rad']<phase.lid_goal+.06
        seating=bool(phase.acquisition) and phase.name.startswith('seat_')
        if seating:
            reached &= bool((distance[list(phase.acquisition)]<.006).all())
        requires_grip=any(command.closed and command.grasp is not None for command in phase.arms)
        if requires_grip:
            reached &= all(self.control.grips[arm]==command.grasp.body
                           for arm,command in enumerate(phase.arms) if command.closed and command.grasp is not None)
        if marker_insert:
            reached &= metrics['radial_m']<.006 and .018<metrics['depth_m']<.048 and metrics['vertical_alignment']>.97
        if phase.name=='recover_marker_alignment':
            reached &= metrics['radial_m']<.012 and metrics['vertical_alignment']>.97
        aligning=self.name=='cloth' and phase.name=='align_cloth'
        if aligning:
            reached &= metrics['aligned_now']
        if cloth_laying:
            reached &= metrics['fold_edge_error_m']<.038
        now=float(self.data.time)
        requires_dwell=requires_grip or aligning or seating
        if not reached and requires_dwell:
            self.reached_at=None
        elif reached and self.reached_at is None:
            self.reached_at=now
        held=self.reached_at is not None and now-self.reached_at>=phase.hold_s
        done=held or now-self.phase_started>=self.settings['phase_timeout_s']
        self.phase_label=phase.name
        if done:
            if requires_dwell and not held:
                self.sequence=None
                self.phase_label='retry_grasp'
                return tuple(replace(command,position=position.copy(),closed=False,grasp=None)
                             for command,position in zip(phase.arms,self.control.positions()))
            if aligning:
                self.cloth_aligned=True
            if marker_insert:
                self.insertion_release=replace(phase.arms[0],closed=False,grasp=None)
            if phase.name=='induce_failure':
                if self._failure_observed(metrics):
                    self._observe_failure(index,metrics,phase,now)
                    if self.name=='pusht':
                        self.failure_metrics['displacement_m']=float(np.linalg.norm(self.position('t_object')[:2]-self.fault_start[:2]))
                    elif self.name=='box':
                        self.failure_metrics['start_angle_rad']=self.fault_start
                    elif self.name=='cloth':
                        self.failure_metrics['start_edge_yaw_deg']=self.fault_entry['edge_yaw_deg']
                else:
                    self.sequence=None
            if self.sequence is not None:
                self.phase_index+=1
                if self.phase_index>=len(self.sequence):
                    self.sequence=None
            self.phase_started=now
            self.reached_at=None
        return phase.arms

    def _observe_failure(self,index,metrics,phase,now):
        self.fault_attempted=True
        self.failure_frame=index
        self.failure_metrics=metrics.copy()
        self.release_until=now+float(self.rng.uniform(*self.settings['fault_random_hold_s']))
        self.release_pose=tuple(
            replace(command,position=point+self.rng.uniform(-0.014,0.014,3))
            for point,command in zip(self.control.positions(),phase.arms))
        if self.name=='pusht':
            self.release_pose=tuple(replace(command,position=point+[*self.rng.uniform(-0.005,0.005,2),0.035])
                                    for point,command in zip(self.control.positions(),phase.arms))
