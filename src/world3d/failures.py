"""额外的双臂故障阶段及其物理观测证据。

模块: src/world3d/failures.py
依赖: config.schema, mujoco, numpy, src.world3d.control
读取配置: 已由 TaskPolicy 选出的失败模板
对外接口: StrategicFailure
"""

from dataclasses import replace

import mujoco
import numpy as np

from config.schema import WORLD3D_EXTRA_FAILURE_TEMPLATES

from .control import _orientation


class StrategicFailure:
    """从正常专家阶段构造故障动作，并用实测状态确认失败。"""

    templates=frozenset(name for names in WORLD3D_EXTRA_FAILURE_TEMPLATES.values() for name in names)

    def __init__(self,policy):
        self.policy=policy
        self.control=policy.control
        self.name=policy.failure_template
        self.start=None
        self.rope_attempt=0

    def next_rope_grips(self):
        options=((2,1),(3,2),(1,1),(4,2))
        attempt=0 if self.name=='rope_end_grasp_miss' else self.rope_attempt
        right,left=options[attempt%len(options)]
        self.rope_attempt+=1
        self.rope_grips=(self.policy.spec['rope_fixed']+right,self.policy.spec['rope_end']-left)
        return self.rope_grips

    def plan(self,phases):
        self.start=None
        if self.policy.name=='pusht':
            return self.policy._pusht(self.name)
        before,source,after={
            'plug_grasp_miss':('approach','grasp',None),
            'plug_dropped':('lift','lift',None),
            'tilted_plug':('align','align','insert'),
            'socket_shifted':('lift','lift','align'),
            'both_edges_missed':('approach_edge','grasp_edge',None),
            'edge_slipped':('lift_unfurl','lift_unfurl',None),
            'incomplete_unfold':('grasp_edge','lift_unfurl','lift_unfurl'),
            'misregistered_fold':('fold_over','lay_down','lay_down'),
            'missed_lid_contact':('approach_lid_side','seat_lid_support','seat_lid_support'),
            'one_sided_support':('seat_lid_support','seat_lid_support','guide_lid_closed'),
            'stalled_hinge_under_load':('seat_lid_support','seat_lid_support','guide_lid_closed'),
            'contact_wrong_surface':('approach_lid_side','seat_lid_support','seat_lid_support'),
            'rope_end_grasp_miss':('slide_along_rope','grasp_threading_end','grasp_threading_end'),
            'lost_anchor_hold':('grasp_threading_end','grasp_threading_end',None),
            'withdraw_after_crossing':('align_eye','thread','thread'),
            'rim_contact_stall':('align_eye','thread','thread'),
            'marker_handoff_miss':('present_marker','handoff','present_marker'),
            'marker_dropped':('lift_marker','lift_marker',None),
            'tilted_marker':('align','align','insert'),
            'pulled_back_after_insertion':('insert','insert','align'),
        }[self.name]
        by_name={phase.name:index for index,phase in enumerate(phases)}
        prefix=phases[:by_name[before]+1]
        suffix=phases[by_name[after]:] if after else []
        source_phase=phases[by_name[source]]
        if self.name=='tilted_marker':
            suffix=[replace(source_phase,name='recover_marker_alignment'),*suffix]
        return [*prefix,replace(source_phase,name='strategic_failure',acquisition=()),*suffix]

    def _tracked_points(self):
        policy=self.policy
        if policy.name=='cloth':
            return policy._flex('cloth')[policy.cloth_grip_indices].copy()
        if policy.name=='rope':
            right,left=self.rope_grips
            return policy._flex('rope')[[left,right]].copy()
        body={'assembly':'plug','marker':'marker','pusht':'t_object'}.get(policy.name)
        return policy.position(body)[None,:] if body else None

    def _closed(self,arm):
        return self.control.observed()[arm,-1]<.35

    def _contact(self,body,*,tool=False,flex=None,exclude=()):
        model,data=self.control.model,self.control.data
        body_id=model.body(body).id
        flex_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_FLEX,flex) if flex else -1
        for contact in data.contact:
            if contact.efc_address<0:
                continue
            for side,geom in enumerate(contact.geom):
                if geom<0 or model.geom_bodyid[geom]!=body_id or geom in exclude:
                    continue
                if tool and contact.geom[1-side] in self.policy.lid_tools:
                    return True
                if flex_id>=0 and contact.flex[1-side]==flex_id:
                    return True
                if not tool and flex is None:
                    other=int(contact.geom[1-side])
                    if other>=0 and model.geom(other).name.endswith('_push_pad'):
                        return True
        return False

    @staticmethod
    def _release(command,position):
        return replace(command,position=position,closed=False,grasp=None)

    def step(self,phase,metrics):
        if self.start is None:
            self.start={'time':float(self.control.data.time),'metrics':metrics.copy(),
                        'positions':self.control.positions().copy(),'points':self._tracked_points(),
                        'grips':self.control.grips.copy()}
            self.started_contact=False
            self.crossed=False
            if self.name=='socket_shifted':
                self.socket_start=self.policy.position('socket')
            if self.policy.name=='box':
                self.lid_last=None
                self.both_supports=metrics['lid_supports']==2
        commands=list(phase.arms)
        method=getattr(self,'_'+self.policy.name)
        evidence,observed=method(commands,metrics)
        if observed:
            metrics.update(evidence)
        return replace(phase,arms=tuple(commands)),observed

    def _miss(self,commands,arms,offset,other_held=True):
        elapsed=float(self.control.data.time)-self.start['time']
        for arm in arms:
            point=commands[arm].position+offset
            if elapsed>.30:
                point=point+[0,0,.033]
            commands[arm]=replace(commands[arm],position=point)
        points=self._tracked_points()
        rise=float((points[:,2]-self.start['points'][:,2]).max())
        lift=float(min(self.control.positions()[arm,2]-self.start['positions'][arm,2] for arm in arms))
        evidence={'object_rise_m':rise,'empty_gripper_rise_m':lift}
        return evidence,(elapsed>.40 and lift>.012 and rise<.010 and other_held
                         and all(self.control.grips[arm] is None and self._closed(arm) for arm in arms))

    def _drop(self,commands,arm,point=0,other_held=True):
        commands[arm]=self._release(commands[arm],self.start['positions'][arm])
        points=self._tracked_points()
        fall=float(self.start['points'][point,2]-points[point,2])
        motion=float(np.linalg.norm(points[point]-self.start['points'][point]))
        minimum=.015 if self.policy.name in ('cloth','rope') else .020
        displacement=motion if self.policy.name=='rope' else fall
        return {'fall_m':fall,'displacement_m':motion,'previous_grasp':self.start['grips'][arm]},(
            bool(self.start['grips'][arm]) and self.control.grips[arm] is None
            and displacement>=minimum and other_held)

    def _tilt(self,commands,metrics,arm,piece,fixture,length,height,tilt):
        commands[arm]=self.policy._insertion_pose(arm,commands[arm],piece,fixture,length,height,tilt=tilt)
        return {},(self.control.grips[arm]==piece and metrics['radial_m']<.015
                   and -.055<metrics['depth_m']<.008 and metrics['vertical_alignment']<np.cos(np.deg2rad(25)))

    def _assembly(self,commands,metrics):
        if self.name=='plug_grasp_miss':
            return self._miss(commands,(1,),[0,.047,.055])
        if self.name=='plug_dropped':
            return self._drop(commands,1)
        if self.name=='tilted_plug':
            return self._tilt(commands,metrics,1,'plug','socket',.031,.068,-.56)
        commands[0]=replace(commands[0],position=self.start['positions'][0]+[.026,0,0])
        shifted=float(np.linalg.norm(self.policy.position('socket')[:2]-self.socket_start[:2]))
        return {'socket_displacement_m':shifted},self.start['grips'][0]=='socket' and shifted>=.015

    def _cloth(self,commands,metrics):
        if self.name=='both_edges_missed':
            return self._miss(commands,(0,1),[0,0,.050])
        if self.name=='edge_slipped':
            return self._drop(commands,1,1,bool(self.control.grips[0]))
        if self.name=='misregistered_fold':
            for arm,command in enumerate(commands):
                commands[arm]=replace(command,position=command.position+[0,.060,0])
            return {},(all(self.control.grips) and metrics['cloth_aligned']
                       and metrics['height_m']<.045 and metrics['fold_edge_error_m']>.045)
        for arm,command in enumerate(commands):
            commands[arm]=replace(command,position=self.start['positions'][arm]+[0,-.024,.015])
        turn=(metrics['edge_yaw_deg']-self.start['metrics']['edge_yaw_deg']+180)%360-180
        moved=float(np.linalg.norm(self._tracked_points().mean(axis=0)-self.start['points'].mean(axis=0)))
        return {'edge_yaw_change_deg':float(turn),'edge_displacement_m':moved},(
            all(self.control.grips) and moved>.010 and metrics['alignment_iou']<.55 and abs(turn)<10)

    def _pusht(self,commands,metrics):
        initial=self.policy.fault_start[:2]
        goal=np.asarray(self.policy.spec['goal_xy'])
        axis=goal-initial
        axis/=max(np.linalg.norm(axis),1e-9)
        position=self.policy.position('t_object')[:2]
        delta=position-initial
        progress=float(delta@axis)
        sideways=float(abs(delta@np.array([-axis[1],axis[0]])))
        beyond=float((position-goal)@axis)
        travelled=float(np.linalg.norm(self.control.positions()[:,:2]-self.start['positions'][:,:2],axis=1).max())
        self.started_contact|=self._contact('t_object')
        distance=float(np.linalg.norm(delta))
        observed={
            'missed_contact':not self.started_contact and travelled>=.030 and distance<.005,
            'wrong_direction_push':progress<=-.015,
            'sideways_push':sideways>=.025 and abs(progress)<.010,
            'overshoot_target':beyond>=.020,
        }[self.name]
        return {'progress_m':progress,'sideways_m':sideways,'beyond_goal_m':beyond,
                'displacement_m':distance,'tool_travel_m':travelled,'push_contact':self.started_contact},(
            observed and metrics['iou']<.60)

    def _box(self,commands,metrics):
        policy=self.policy
        angle=metrics['angle_rad']
        supports=metrics['lid_supports']
        age=float(self.control.data.time)-self.start['time']
        change=abs(angle-self.start['metrics']['angle_rad'])
        if self.name=='missed_lid_contact':
            commands[:]=policy._lid_support(angle,.066,.035)
            self.started_contact|=supports>0
            travel=float(np.linalg.norm(self.control.positions()-self.start['positions'],axis=1).max())
            return {'lid_angle_change_rad':change,'tool_travel_m':travel},(
                age>.20 and travel>.012 and not self.started_contact and change<.05)
        if self.name=='contact_wrong_surface':
            box=policy.position('box')
            rotation=policy.data.xmat[policy.model.body('box').id].reshape(3,3)
            for arm,side in enumerate((-1,1)):
                center=box+rotation@np.array([side*.061,-.031,.031])
                local_tool=policy.model.geom_pos[policy.lid_tools[arm]]-policy.model.site_pos[self.control.sites[arm]]
                commands[arm]=replace(commands[arm],position=center-_orientation(arm,.24)@local_tool)
            touched=self._contact('box',tool=True)
            return {'box_body_contact':touched},touched and supports==0
        if self.name=='one_sided_support':
            self.both_supports|=supports==2
            commands[:]=policy._lid_support(angle,.014)
            if self.both_supports:
                commands[1]=policy._lid_support(angle,.050,.040)[1]
            return {'previous_lid_supports':2 if self.both_supports else supports},(
                self.both_supports and supports==1 and angle>.35)
        for arm,command in enumerate(commands):
            commands[arm]=replace(command,position=self.start['positions'][arm])
        now=float(self.control.data.time)
        if not supports:
            self.lid_last=None
        elif self.lid_last is None or abs(angle-self.lid_last[1])>=.03:
            self.lid_last=(now,angle)
        duration=now-self.lid_last[0] if self.lid_last else 0.
        return {'stall_s':duration},duration>=.25 and angle>.35

    def _rope(self,commands,metrics):
        if self.name=='rope_end_grasp_miss':
            return self._miss(commands,(0,),[0,0,.065],bool(self.control.grips[1]))
        if self.name=='lost_anchor_hold':
            return self._drop(commands,1,1,bool(self.control.grips[0]))
        eye=self.policy.position('eye')
        if self.name=='rim_contact_stall':
            commands[0]=replace(commands[0],position=eye+[.031,.012,0])
            stand=self.policy.model.geom('eye_stand').id
            rim=self._contact('eye',flex='rope',exclude=(stand,))
            return {'rope_rim_contact':rim},rim and abs(metrics['depth_m'])<.025 and not metrics['intersects_aperture']
        if metrics['intersects_aperture'] and metrics['depth_m']>.002:
            self.crossed=True
        commands[0]=replace(commands[0],position=eye+[0,-.037 if self.crossed else .017,0])
        return {'previous_aperture_crossing':self.crossed},(
            self.crossed and metrics['depth_m']<-.008 and not metrics['intersects_aperture'])

    def _marker(self,commands,metrics):
        if self.name=='marker_handoff_miss':
            return self._miss(commands,(1,),[.075,0,.055],self.control.grips[0]=='marker')
        if self.name=='marker_dropped':
            return self._drop(commands,0)
        if self.name=='tilted_marker':
            return self._tilt(commands,metrics,0,'marker','holder',.060,.068,-.56)
        commands[0]=self.policy._insertion_pose(0,commands[0],'marker','holder',.060,.079)
        return {'previous_depth_m':self.start['metrics']['depth_m']},(
            self.start['metrics']['depth_m']>=.018 and self.control.grips[0]=='marker'
            and metrics['depth_m']<0 and metrics['radial_m']<.015)
