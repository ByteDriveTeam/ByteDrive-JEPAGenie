"""采集双臂任务并在内存中判定组别配额，通过统一档案发布。

模块: src/world3d/collector.py
依赖: mujoco, numpy, config, data, src.execution, src.physics, src.sensors
读取配置: world3d, simulation, storage
对外接口: collect_world3d
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from collections import Counter, deque
from dataclasses import dataclass
from copy import deepcopy
from datetime import datetime,timezone
from functools import partial
from itertools import count
import json
import time
from uuid import uuid4

import mujoco
import numpy as np

from config import project_path
from data import EpisodeWriter
from src.execution import episode_map
from src.physics import snapshot, state_attributes, Step, run_episodes, collection_backend
from src.scene.checks import validate_aloha_assets
from src.sensors import CameraSuite, ForceEstimator

from .rendering import SceneBridge, create_rgb_worker, render_cameras
from .control import ArmControl
from .points import DepthCloud, SurfaceCloud
from .scene import build_scene, environment_lights
from .tasks import TaskPolicy

GROUPS=('expert','expert_mixed','random','expert_random')
FAILURE='failure'
INVALID_TERMINATIONS=('invalid_workspace','invalid_physics')
POINT_POS='point_cloud/xyz'
POINT_COLOR='point_cloud/color'
ARM_ACTION='robot/cartesian_action'
ARM_STATE='robot/cartesian_state'


def _advance(control,commands,count,counters):
    data,model=control.data,control.model
    previous_time=float(data.time)
    for _ in range(count):
        mujoco.mj_step(model,data)
        if not np.isfinite(data.time) or data.time<=previous_time:
            counters['invalid_reason']='invalid_physics'
            return False
        previous_time=float(data.time)
        mujoco.mj_kinematics(model,data)
        if control.outside():
            finite=bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
            counters['invalid_reason']='invalid_workspace' if finite else 'invalid_physics'
            return False
        counters['physics_steps']+=1
    if commands is not None:
        control.update_grips(commands)
    mujoco.mj_fwdPosition(model,data)
    finite=bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
    if not finite:
        counters['invalid_reason']='invalid_physics'
    return finite


def _cuda_result(control,commands,counters,stepped):
    counters['physics_steps']+=stepped.steps
    if stepped.reason:
        counters['invalid_reason']=stepped.reason
        return False
    if commands is not None:
        mujoco.mj_kinematics(control.model,control.data)
        contacts=zip(*stepped.contacts,strict=True) if stepped.contacts is not None else ()
        control.update_grips(commands,contacts)
    mujoco.mj_fwdPosition(control.model,control.data)
    return True


def world_cameras(model,settings,description,entities):
    """创建兼容柔体标签和 ALOHA 视觉几何组的相机套件。"""
    task=description['name']
    flex={task:task+'_0'} if task in ('cloth','rope') else {}
    return CameraSuite(model,description.get('cameras',settings['cameras']),entities,
                       geom_groups=(0,1,2),flex_entities=flex,workspace=description['workspace'])


def _render_observation(cameras,obs,index,terminal,cloud_sources,rgb_scene=None,calibration=None):
    """每台相机在同一帧只渲染一次，单独标记只供点云消费的图像。"""
    by_modalities={}
    transient=set()
    for name,camera in cameras.cameras.items():
        modalities=set(camera['modalities']) if index%camera['every']==0 or terminal else set()
        if name in cloud_sources:
            for modality in {'rgb','depth'}-modalities:
                transient.add(f'{name}/{modality}')
                if modality=='depth':
                    transient.add(f'{name}/depth_valid')
            modalities.update(('rgb','depth'))
        if modalities:
            by_modalities.setdefault(frozenset(modalities),[]).append(name)
    model=cameras.model
    clip=(model.vis.map.znear,model.vis.map.zfar)
    rendered={}
    try:
        for modalities,names in by_modalities.items():
            arrays=render_cameras(cameras,rgb_scene,obs,names,modalities,calibration)
            rendered.update(arrays)
    finally:
        model.vis.map.znear,model.vis.map.zfar=clip
    return rendered,transient


def _attempt(cfg,task,attempt_group,seed,path,failure_capacity,*,rgb_worker=None):
    return run_episodes([_attempt_frames(cfg,task,attempt_group,seed,path,failure_capacity,rgb_worker=rgb_worker)])[0]


def _attempt_frames(cfg,task,attempt_group,seed,path,failure_capacity,*,rgb_worker=None,backend=None):
    settings=cfg['world3d']
    simulation=cfg['simulation']
    dt=1/settings['frame_hz']
    substeps=simulation['physics_hz']//settings['frame_hz']
    scene_seed,policy_seed=np.random.SeedSequence(seed).spawn(2)
    spec=build_scene(cfg,task,np.random.default_rng(scene_seed))
    model=spec.compile()
    data=mujoco.MjData(model)
    if task=='box':
        data.qpos[model.joint('lid_hinge').qposadr]=settings['box_lid_initial_rad']
    workspace=spec.task['workspace']
    opening=settings.get(f'{task}_jaw_open_m',settings['servo']['jaw_open_m'])
    minimum_z=.023
    if task=='cloth':
        opening=settings['cloth']['jaw_open_m']
        minimum_z=settings['cloth']['minimum_z_m']
    elif task=='rope':
        minimum_z=settings['rope_pickup_minimum_z_m']
    control_settings={**settings,'servo':{**settings['servo'],'jaw_open_m':opening}}
    control=ArmControl(model,data,control_settings,workspace,minimum_z_m=minimum_z)
    record_robot_arrays=settings.get('record_robot_arrays',True)
    if record_robot_arrays:
        pad_estimator=ForceEstimator(model,spec.surfaces,cfg['force'])
        pad_bases=np.asarray([[pad.normal,pad.u,pad.v] for pad in spec.surfaces]).reshape(2,2,3,3)
        pad_bases[:,:,0]*=-1
    control.initialize()
    counters={'physics_steps':0,'physics_s':0.,'simulated_frames':0,'point_s':0.,'render_s':0.}
    settle=round(simulation['settle_s']*simulation['physics_hz'])
    if backend is None:
        start=time.perf_counter()
        valid=_advance(control,None,settle,counters)
        counters['physics_s']+=time.perf_counter()-start
    else:
        bounds=(np.concatenate((control.sites,control.finger_sites.ravel())),control.lower,control.upper)
        stepped=yield Step(model,data,settle,task,seed,bounds)
        valid=_cuda_result(control,None,counters,stepped)
    if not valid:
        return None,dict(counters,status=counters['invalid_reason'],seed=seed)
    if model.nflex:
        # 机械臂沉降结束后设置软体起形，避免未记录的沉降提前把折痕和拱形压平。
        joints=np.flatnonzero(np.isin(model.jnt_bodyid,model.flex_vertbodyid))
        qpos=model.jnt_qposadr[joints]
        dofs=model.jnt_dofadr[joints]
        data.qpos[qpos]=model.qpos0[qpos]
        if task=='cloth':
            vertices=model.flex_vertbodyid
            node_joints=model.body_jntadr[vertices,None]+np.arange(3)
            displacement=np.asarray(spec.task['cloth_initial_displacement'])
            data.qpos[model.jnt_qposadr[node_joints]]=np.einsum('vij,vj->vi',model.jnt_axis[node_joints],displacement)
        data.qvel[dofs]=0
        data.qacc_warmstart[dofs]=0
        mujoco.mj_forward(model,data)
    data.time=0
    point_settings=spec.task['point_cloud']
    geometry_cloud=depth_cloud=None
    if point_settings['mode']=='geometry':
        geometry_cloud=SurfaceCloud(model,data,*spec.task['workspace'],settings['point_spacing_m'],settings['max_points'],
                                    environment_lights(settings),top_only=point_settings['top_only_geoms'])
    elif point_settings['mode']=='depth':
        depth_cloud=DepthCloud(spec.task['workspace'],settings['point_spacing_m'],settings['max_points'],
                               point_settings['cameras'])
    policy=TaskPolicy(control,spec.task,attempt_group,np.random.default_rng(policy_seed),settings)
    writer=EpisodeWriter(path,cfg,None,spec,seed,encode_during_capture=True)
    if backend is not None:
        writer.set_attributes(**backend.metadata)
    writer.set_attributes(pipeline='world3d',task=task,attempt_group=attempt_group,
                          rgb_backend=settings.get('rgb_backend','opengl'),**state_attributes(model))
    last_index=max(1,round(settings['limits'][task]['duration_s']/dt))
    hold=max(1,round(settings['success_hold_s']/dt))
    sustained=0
    expert=attempt_group=='expert'
    try:
        with world_cameras(model,settings,spec.task,spec.entities) as cameras:
            rgb_scene=SceneBridge(rgb_worker,model,settings) if rgb_worker is not None else None
            for index in range(last_index+1):
                mujoco.mj_fwdVelocity(model,data)
                metrics=policy.metrics()
                sustained=sustained+1 if metrics['success'] else 0
                succeeded=sustained>=hold
                terminal=succeeded or index==last_index
                status='success' if succeeded else 'timeout'
                observed=control.observed()
                if terminal:
                    action=observed
                    commands=None
                else:
                    previous_ctrl=data.ctrl.copy()
                    commands=policy.choose(index,metrics)
                    action=control.apply(commands,dt)
                event={'metrics':metrics,'controller_stage':policy.phase_label,'action_valid':not terminal,
                       'contact_grasps':control.grips.copy(),
                       'failure_frame':policy.failure_frame,
                       'failure_type':policy.failure_template if policy.failure_frame is not None else None}
                if commands is not None:
                    event['requested_grasps']=[command.grasp.body if command.closed and command.grasp is not None else None
                                                for command in commands]
                if not terminal and policy.random_action is not None:
                    event['random_action']=policy.random_action
                counters['simulated_frames']+=1
                if terminal and expert and not succeeded and not failure_capacity:
                    writer.discard()
                    return None,dict(counters,status=status,seed=seed,discarded=True)
                frame,obs=snapshot(model,data,list(spec.entities),'STOP' if terminal else 'CARTESIAN',terminal)
                valid=True
                if not terminal:
                    if backend is None:
                        start=time.perf_counter()
                        valid=_advance(control,commands,substeps,counters)
                        counters['physics_s']+=time.perf_counter()-start
                    else:
                        needs_contacts=any(command.closed and command.grasp is not None for command in commands)
                        stepped=yield Step(model,data,substeps,task,seed,bounds,needs_contacts)
                        valid=_cuda_result(control,commands,counters,stepped)
                if not valid:
                    status=counters['invalid_reason']
                    if expert and not failure_capacity:
                        writer.discard()
                        return None,dict(counters,status=status,seed=seed,discarded=True)
                    # End the archive on the last valid output-grid state. The attempted
                    # action did not produce a valid transition to another output frame.
                    mujoco.mj_setState(model,data,frame['state'],mujoco.mjtState.mjSTATE_INTEGRATION)
                    data.ctrl[:]=previous_ctrl
                    terminal=True
                    action=observed
                    frame,obs=snapshot(model,data,list(spec.entities),'STOP',terminal)
                    event['action_valid']=False
                    event.pop('requested_grasps',None)
                    random_action=event.pop('random_action',None)
                    if attempt_group=='expert_random' and random_action is not None:
                        policy.random_frames-=1
                termination='time_limit' if status=='timeout' else status
                if terminal:
                    event['termination']=termination
                arrays={}
                force_diagnostics={}
                if record_robot_arrays:
                    fields,force_diagnostics=pad_estimator.estimate(obs,frame['contacts'],{'finger_contact'})
                    force=np.empty((2,2,4),np.float32)
                    local=np.array([force_diagnostics[pad.name]['target_nuv_N'] for pad in spec.surfaces]).reshape(2,2,3)
                    rotation=obs.geom_xmat[control.pads].reshape(2,2,3,3)
                    force[:,:,0]=local[:,:,0]
                    force[:,:,1:]=np.einsum('...ij,...kj,...i->...k',pad_bases,rotation,local)
                    positions=obs.site_xpos[control.finger_sites].astype(np.float32)
                    arrays={ARM_ACTION:action,ARM_STATE:observed,
                            'robot/finger_contact_force':force,'robot/finger_contact_position':positions,
                            'robot/finger_contact_field':np.stack([fields['force/'+surface.name] for surface in spec.surfaces]
                                                                  ).reshape(2,2,*settings['finger_force_resolution'],3)}
                calibration=cameras.calibration(obs)
                sample_depth=depth_cloud is not None and (index%point_settings['depth_every']==0 or terminal)
                start=time.perf_counter()
                rendered,transient=_render_observation(cameras,obs,index,terminal,
                                                       depth_cloud.camera_names if sample_depth else (),
                                                       rgb_scene,calibration)
                counters['render_s']+=time.perf_counter()-start
                if geometry_cloud is not None or sample_depth:
                    start=time.perf_counter()
                    points=depth_cloud.sample(rendered,calibration) if sample_depth else geometry_cloud.sample(obs)
                    arrays[POINT_POS],arrays[POINT_COLOR]=points
                    counters['point_s']+=time.perf_counter()-start
                for name in transient:
                    rendered.pop(name)
                arrays.update(rendered)
                writer.append(frame,arrays,{},force_diagnostics,calibration,event)
                if terminal:
                    break
        eligible=not expert or succeeded
        if attempt_group=='expert_random':
            counters['random_frames']=policy.random_frames
        group=attempt_group if eligible else FAILURE
        writer.set_attributes(group=group,outcome='success' if succeeded else 'failure',
                              termination=termination,
                              failure_observed=policy.failure_frame is not None,
                              failure_template=policy.failure_template or '')
        if rgb_worker is not None and rgb_worker.attributes:
            writer.set_attributes(**rgb_worker.attributes)
        writer.attach_bundle(spec,model)
        return writer,dict(counters,status=status,seed=seed,group=group,path=str(path),frames=writer.count,
                           quota_eligible=eligible,failure_frame=policy.failure_frame,
                           fault_attempted=policy.fault_attempted,failure_template=policy.failure_template,
                           failure_metrics=policy.failure_metrics,
                           recovered=bool(succeeded and policy.failure_frame is not None),terminal_metrics=metrics)
    except BaseException:
        if not writer.closed:
            writer.discard()
        raise


def _collect_task(cfg,task,root,progress=None,executor=None):
    settings=cfg['world3d']
    worker=create_rgb_worker(settings)
    with worker if worker is not None else nullcontext():
        return _collect_task_episodes(cfg,task,root,progress,executor,partial(_attempt,rgb_worker=worker))


def _collect_task_episodes(cfg,task,root,progress,executor,attempt):
    quota=_task_quota(cfg,task,root,progress,executor)
    with ExitStack() as stack:
        stack.callback(quota.close)
        try:
            request=next(quota)
            while True:
                request=quota.send(attempt(*request.job(0)))
        except StopIteration as done:
            return done.value


@dataclass
class _AttemptWindow:
    group: str
    index: int
    size: int | None
    job: object


def _attempt_job(cfg,task,root,group,group_id,index,capacity,offset):
    index+=offset
    task_id=list(cfg['world3d']['limits']).index(task)
    sequence=np.random.SeedSequence([cfg['simulation']['seed'],task_id,group_id,index])
    seed=int(sequence.generate_state(1)[0])
    return cfg,task,group,seed,root/task/f'{group}_{index:05d}_{seed}.h5',capacity


def _task_quota(cfg,task,root,progress,executor):
    settings=cfg['world3d']
    targets={**settings['quotas'],**settings['limits'][task]['quotas']}
    targets.setdefault('expert_random',0)
    counters={group:{'target':targets[group if group!=FAILURE else 'failure_limit'],
                     'counted':0,'attempts':0,'episodes':0,'frames':0,'successes':0,'timeouts':0,
                     'invalid':0,'invalid_workspace':0,'invalid_physics':0,'discarded':0}
              for group in (*GROUPS,FAILURE)}
    simulated_frames=0
    physics_steps=0
    physics_s=0.
    failure_saved=0
    pending=None
    unmet_seconds={}
    hz=settings['frame_hz']

    def account(result):
        bucket=counters[result['group']]
        bucket['episodes']+=1
        bucket['frames']+=result['frames']
        bucket['successes']+=result['status']=='success'
        bucket['timeouts']+=result['status']=='timeout'

    def flush():
        nonlocal pending
        if pending is not None:
            future,result=pending
            future.result()
            account(result)
            pending=None

    for group_id,group in enumerate(GROUPS):
        bucket=counters[group]
        expert=group=='expert'
        retries=targets['retries'] if expert else 0
        seconds_key=group+'_seconds'
        target_seconds=targets.get(seconds_key,0)
        by_duration=target_seconds>0
        recorded_intervals=0
        consecutive_failures=0
        budget=targets[group]*(1+retries)
        for index in count() if by_duration else range(budget):
            completed_rounds=bucket['counted'] if expert else index
            if completed_rounds>=targets[group] and recorded_intervals/hz>=target_seconds:
                break
            if by_duration and consecutive_failures>retries and (expert or index>=budget):
                break
            capacity=expert and failure_saved<targets['failure_limit']
            job=partial(_attempt_job,cfg,task,root,group,group_id,index,capacity)
            writer,result=yield _AttemptWindow(group,index,None if by_duration else budget-index,job)
            if writer is not None and result['group']==FAILURE and not capacity:
                writer.discard()
                writer=None
                result['discarded']=True
            bucket['attempts']+=1
            if result['status'] in INVALID_TERMINATIONS:
                bucket['invalid']+=1
                bucket[result['status']]+=1
            simulated_frames+=result['simulated_frames']
            physics_steps+=result.get('physics_steps',0)
            physics_s+=result.get('physics_s',0.)
            flush()
            counted=writer is not None and (not expert or result['quota_eligible'])
            if writer is not None:
                failure_saved+=result['group']==FAILURE
                if counted:
                    bucket['counted']+=1
                if executor is None:
                    writer.finish(result['status'],result)
                    account(result)
                else:
                    pending=executor.submit(writer.finish,result['status'],result),result
            else:
                bucket['discarded']+=bool(result.get('discarded'))
            if by_duration:
                intervals=result['frames']-1 if counted else 0
                recorded_intervals+=intervals
                quota_advanced=intervals>0 or (expert and counted and bucket['counted']<=targets[group])
                consecutive_failures=0 if quota_advanced else consecutive_failures+1
            if progress:
                attempts=str(index+1) if by_duration else f'{index+1}/{budget}'
                quota=f'quota={bucket["counted"]}/{targets[group]}'
                if by_duration:
                    quota+=f' sim_seconds={recorded_intervals/hz:.2f}/{target_seconds:.2f}'
                progress(f"{task}/{group} attempt={attempts} status={result['status']} {quota}")
        if by_duration:
            recorded_seconds=recorded_intervals/hz
            bucket.update(target_seconds=target_seconds,recorded_sim_seconds=recorded_seconds)
            if recorded_seconds<target_seconds:
                unmet_seconds[seconds_key]=target_seconds-recorded_seconds
    flush()
    counters[FAILURE]['counted']=failure_saved
    unmet={group:targets[group]-counters[group]['counted'] for group in GROUPS if counters[group]['counted']<targets[group]}
    return {'groups':counters,'unmet':unmet|unmet_seconds,'total_frames':sum(bucket['frames'] for bucket in counters.values()),
            'simulated_frames':simulated_frames,'physics_steps':physics_steps,'physics_s':physics_s}


def _discard_open(writer):
    if writer is not None and not writer.closed:
        writer.discard()


def _cuda_candidate(job,backend,resources):
    worker=create_rgb_worker(job[0]['world3d'])
    with worker if worker is not None else nullcontext():
        writer,result=yield from _attempt_frames(*job,rgb_worker=worker,backend=backend)
        resources.callback(_discard_open,writer)
    return writer,result


def _collect_cuda(cfg,root,progress,backend):
    ready={}
    reports={}
    order=deque(cfg['world3d']['tasks'])
    with ExitStack() as quotas:
        coroutines={task:_task_quota(cfg,task,root,progress,None) for task in order}

        def resume(task,result):
            try:
                ready[task]=coroutines[task].send(result)
            except StopIteration as done:
                ready.pop(task,None)
                reports[task]=done.value

        for task,coroutine in coroutines.items():
            quotas.callback(coroutine.close)
            resume(task,None)
        while ready:
            selected=[]
            offsets=Counter()
            stalled=0
            while len(selected)<backend.batch_size and stalled<len(order):
                task=order.popleft()
                order.append(task)
                request=ready.get(task)
                offset=offsets[task]
                if request is None or (request.size is not None and offset>=request.size):
                    stalled+=1
                    continue
                selected.append((task,request.group,request.index+offset,request.job(offset)))
                offsets[task]+=1
                stalled=0
            with ExitStack() as resources:
                results=run_episodes((_cuda_candidate(job,backend,resources) for *_,job in selected),backend)
                for (task,group,index,_),result in zip(selected,results,strict=True):
                    request=ready.get(task)
                    if request is not None and (request.group,request.index)==(group,index):
                        resume(task,result)
    return reports


def _task_worker(job):
    return _collect_task(*job)


def collect_world3d(cfg,progress=print):
    """运行启用的任务，返回已发布回合的实时累计清单。"""
    cfg=deepcopy(cfg)
    settings=cfg['world3d']
    if cfg['storage']['write_mode']!='episode':
        raise ValueError('collect-3d 需要 storage.write_mode=episode')
    if cfg['simulation']['physics_hz']%settings['frame_hz']:
        raise ValueError('simulation.physics_hz 必须为 world3d.frame_hz 的整数倍')
    cfg['simulation'].update(frame_hz=settings['frame_hz'],end_on_success=True)
    backend=collection_backend(cfg)
    validate_aloha_assets(project_path(settings['robot_assets']))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    root=project_path(settings['output'])/f'run_{stamp}_{uuid4().hex[:6]}'
    root.mkdir(parents=True,exist_ok=False)
    workers=min(cfg['storage']['episode_workers'],len(settings['tasks']))
    reports={}
    if backend is not None:
        reports=_collect_cuda(cfg,root,progress,backend)
    elif workers>1:
        jobs=((cfg,task,root) for task in settings['tasks'])
        for index,result in episode_map(_task_worker,jobs,workers):
            task=settings['tasks'][index]
            reports[task]=result
            if progress:
                progress(f"{task} published_frames={result['total_frames']}")
    elif cfg['storage']['overlap_episodes']:
        with ThreadPoolExecutor(max_workers=1,thread_name_prefix='world3d-save') as executor:
            for task in settings['tasks']:
                reports[task]=_collect_task(cfg,task,root,progress,executor)
    else:
        for task in settings['tasks']:
            reports[task]=_collect_task(cfg,task,root,progress)
    reports={task:reports[task] for task in settings['tasks']}
    report={'output':str(root),'completed':not any(report['unmet'] for report in reports.values()),
            'total_frames':sum(result['total_frames'] for result in reports.values()),
            'simulated_frames':sum(result['simulated_frames'] for result in reports.values()),
            'tasks':reports}
    if backend is not None:
        report['cuda']={'physics_s':backend.physics_s,'physics_steps':backend.physics_steps,
                        'peak_worlds':backend.peak_worlds,'peak_groups':backend.peak_groups,
                        'peak_native_batch':backend.peak_native_batch}
    temp=root/'summary.json.partial'
    temp.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(root/'summary.json')
    return report
