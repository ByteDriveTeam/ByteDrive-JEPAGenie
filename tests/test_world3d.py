"""验证双臂采集、工作区相机和点云视频导出。"""

from itertools import product
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from xml.etree.ElementTree import Element,tostring

import mujoco
import numpy as np
import pytest
import imageio.v2 as imageio
from PIL import Image

from config import load_config, load_export_config, project_path, world3d_workspace
from data import EpisodeReader, EpisodeWriter
from src.physics import snapshot
from src.reconstruction import reconstruct
from src.scene import SceneSpec, SurfaceSpec, camera_frame
from src.sensors import CameraSuite, FingerContactSensor, ForceEstimator
from src.world3d import collect_world3d
from src.world3d import collector
from src.world3d.points import DepthCloud, SurfaceCloud, _voxel_indices
from src.world3d.control import ArmControl, Command, Grasp, _orientation
from src.world3d.scene import build_scene, fit_workspace_camera, _add_objects
from src.world3d.tasks import Phase, TaskPolicy
from vis import export_episode


@pytest.mark.parametrize('task',['assembly','cloth','pusht','box','rope','marker'])
def test_blender_scene_transfers_visible_mujoco_geometry(task):
    from src.world3d.blender import BlenderScene

    cfg=load_config()
    path=project_path(cfg['world3d']['robot_assets'])
    if not (path/'aloha.xml').is_file():
        pytest.skip('需要 ALOHA 2 资产')
    spec=build_scene(cfg,task,np.random.default_rng(7))
    model=spec.compile()
    data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    calls=[]

    class Worker:
        def render(self,token,definition,frame):
            calls.append((token,definition() if not calls else None,frame))
            return ['pixels']

    settings=cfg['world3d']
    bridge=BlenderScene(Worker(),model,settings)
    with collector.world_cameras(model,settings,spec.task,spec.entities) as cameras:
        cal={'overhead':cameras.calibration(data)['overhead']}
        assert bridge.render(data,cal)=={'overhead':'pixels'}
        bridge.render(data,cal)
    token,definition,frame=calls[0]
    assert calls[1][0] is token
    assert frame['cameras']==[cal['overhead']]
    assert {geom['id'] for geom in definition['geoms']}=={pose[0] for pose in frame['geoms']}
    assert definition['meshes']
    if task=='cloth':
        count,base_rgba=definition['cloth']
        vertices,normals,uv=frame['cloth']
        assert len(vertices)==count*9 and len(normals)==count*3 and len(uv)==count*6
        assert np.ptp(uv)>0 and 'world3d-cloth-weave.png' in spec.assets
        np.testing.assert_allclose(base_rgba,spec.randomization['initial_state']['rgba_palette'][2])
    if task=='rope':
        assert any(geom['id'].startswith('rope_edge_') for geom in definition['geoms'])


def test_blender_rgb_uses_native_mask_without_changing_geometry():
    from src.world3d.blender import render_blender_cameras

    model=mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <body name="table" pos="0 0 -.05"><geom type="box" size=".5 .5 .05"/></body>
      <camera name="top" pos="0 0 1" fovy="40"/>
    </worldbody></mujoco>
    """)
    data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    settings={'top':{'width':48,'height':32,'near':.01,'far':2.,
                     'mount':'world','clip_workspace':True}}
    entities={'table':{'id':1,'class_id':1}}

    class Scene:
        def render(self,obs,calibration):
            assert obs is data and list(calibration)==['top']
            return {'top':np.full((32,48,3),157,np.uint8)}

    with CameraSuite(model,settings,entities,workspace=[[-.2,-.2,-.01],[.2,.2,.01]]) as cameras:
        baseline=cameras.render(data,{'depth','seg_instance'})
        calibration=cameras.calibration(data)
        arrays=render_blender_cameras(cameras,Scene(),data,['top'],{'rgb','depth','seg_instance'},calibration)
        for path,value in baseline.items():
            np.testing.assert_array_equal(arrays[path],value)
        mask=arrays['top/depth_valid']
        assert mask.any() and not mask.all()
        assert np.all(arrays['top/rgb'][mask]==157) and not arrays['top/rgb'][~mask].any()
        rgb_only=render_blender_cameras(cameras,Scene(),data,['top'],{'rgb'},calibration)
        assert set(rgb_only)=={'top/rgb'}
        np.testing.assert_array_equal(rgb_only['top/rgb'],arrays['top/rgb'])


def test_blender_worker_resolves_spaces_and_cleans_up_after_exit(tmp_path,monkeypatch):
    from src.world3d import blender

    directory=tmp_path/'Blender With Spaces'
    with pytest.raises(FileNotFoundError,match='world3d.blender_dir'):
        blender.blender_executable(directory)
    directory.mkdir()
    executable=directory/('blender.exe' if sys.platform=='win32' else 'blender')
    executable.touch()
    popen=blender.subprocess.Popen
    started={}

    def substitute(argv,**kwargs):
        assert argv[0]==str(executable)
        assert argv[argv.index('--gpu-backend')+1]=='vulkan'
        script="import sys; print('3DWS_BLENDER {\"version\": \"test\"}',flush=True); sys.stdin.readline(); sys.exit(17)"
        process=popen([sys.executable,'-B','-c',script],**kwargs)
        started.update(process=process,directory=Path(kwargs['cwd']))
        return process

    monkeypatch.setattr(blender.subprocess,'Popen',substitute)
    worker=blender.BlenderWorker(directory,gpu_backend='vulkan')
    with pytest.raises(RuntimeError,match='Blender 后台进程'):
        worker.render(object(),dict,{})
    assert started['process'].poll()==17
    assert not started['directory'].exists()


def test_cloud_uses_current_geometry_and_workspace():
    model=mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <body pos=".14 0 0"><freejoint/><geom type="sphere" size=".025" rgba="1 0 0 1"/></body>
      <flexcomp name="cloth" type="grid" dim="2" count="4 4 1" spacing=".03 .03 .03"
                pos="0 0 .03" rgba="0 1 0 1"><edge equality="true"/></flexcomp>
    </worldbody></mujoco>
    """)
    data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    cloud=SurfaceCloud(model,data,[-.09,-.09,0],[.09,.09,.09],.006,1000)
    first,first_color=cloud.sample(data)
    np.testing.assert_allclose(first[:,2],.03)
    assert np.all(first_color[:,1]==255)
    data.qpos[:3]=[.055,0,.035]
    data.qpos[7+2]+=0.013
    mujoco.mj_forward(model,data)
    points,colors=cloud.sample(data)
    np.testing.assert_array_equal(points,cloud.sample(data)[0])
    assert points.dtype==np.float32 and colors.dtype==np.uint8
    assert points.shape==colors.shape and np.all(points>=np.array([-.09,-.09,0]))
    assert np.all(points<=np.array([.09,.09,.09]))
    assert np.any(colors[:,0]==255) and np.max(points[colors[:,1]==255,2])>.03


def test_tabletop_sampling_keeps_object_surfaces_and_physics():
    model=mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <geom name="worktop" type="box" pos="0 0 -.03" size=".2 .18 .03" rgba=".5 .5 .5 1"/>
          <body pos="0 0 .04"><freejoint/>
            <geom type="box" size=".02 .02 .017" rgba="1 0 0 1"/>
          </body>
        </worldbody></mujoco>
    """)
    data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    lower,upper=[-.16,-.12,-.08],[.17,.14,.10]
    def factory(spacing,cap):
        return SurfaceCloud(model,data,lower,upper,spacing,cap,top_only=('worktop',))
    dense=factory(.0025,24576)
    points,colors=dense.sample(data)
    table=(colors==128).all(axis=1)
    obj=np.all(colors==[255,0,0],axis=1)
    assert table.any() and obj.any()
    assert np.all(points[table,2]==0)
    np.testing.assert_allclose(np.unique(points[obj,2])[[0,-1]],[.023,.057],atol=1e-7)
    np.testing.assert_array_equal(points,dense.sample(data)[0])
    assert len(points)>len(factory(.004,8192).sample(data)[0])
    assert (points>=lower).all() and (points<=upper).all()
    assert len(factory(.0025,777).sample(data)[0])==777
    np.testing.assert_allclose(model.geom('worktop').size,[.2,.18,.03])


def test_depth_cloud_applies_camera_axes_workspace_and_multi_view_voxels():
    workspace=[[-.4,-.3,-.01],[.55,.3,.01]]
    cloud=DepthCloud(workspace,.01,10,['fixed','wrist'])
    intrinsics=[[2,0,1],[0,2,.5],[0,0,1]]
    calibration={'fixed':{'K':intrinsics,'camera_to_world_R':np.eye(3),
                          'camera_to_world_t':[0,0,1]},
                 'wrist':{'K':intrinsics,'camera_to_world_R':[[0,-1,0],[1,0,0],[0,0,1]],
                          'camera_to_world_t':[.25,.25,1]}}
    images={'fixed/depth':np.ones((2,3),np.float32),'wrist/depth':np.ones((2,3),np.float32),
            'fixed/depth_valid':np.array([[True,True,False],[False,True,False]]),
            'wrist/depth_valid':np.array([[False,True,False],[False,True,False]]),
            'fixed/rgb':np.full((2,3,3),96,np.uint8),'wrist/rgb':np.full((2,3,3),192,np.uint8)}
    points,colors=cloud.sample(images,calibration)
    np.testing.assert_array_equal(points,[[0,.25,0],[0,-.25,0],[.5,.25,0]])
    np.testing.assert_array_equal(colors[:,0],[96,96,192])
    assert points.dtype==np.float32 and colors.dtype==np.uint8
    images['fixed/depth_valid'][:]=images['wrist/depth_valid'][:]=False
    assert all(array.shape==(0,3) for array in cloud.sample(images,calibration))


def test_dense_voxel_table_has_same_priority_order_and_cap_as_sorting():
    keys=np.array([9,2,9,5,7,2,3,5])
    for cap in (3,8):
        np.testing.assert_array_equal(_voxel_indices(keys,cap,10),_voxel_indices(keys,cap))


def test_initial_randomization_repeats_by_seed_and_sets_soft_shape_and_color():
    cfg=load_config()['world3d']
    settings=cfg['initial_randomization']
    for task,limits in settings['tasks'].items():
        def sample(seed):
            world=Element('worldbody')
            _,data,initial=_add_objects(task,world,np.random.default_rng(seed),settings,cfg['cloth'])
            return world,data,initial

        world,task_data,initial=sample(1)
        repeated,_,repeat_metadata=sample(1)
        _,_,different=sample(2)
        assert tostring(world)==tostring(repeated) and initial==repeat_metadata
        assert initial['translation_xy_m']!=different['translation_xy_m']
        assert initial['rgba_palette']!=different['rgba_palette']
        assert np.all(np.abs(initial['translation_xy_m'])<=limits['xy_m'])
        assert abs(np.rad2deg(initial['yaw_rad']))<=limits['yaw_deg']
        if task=='pusht':
            delta=task_data['goal_yaw']-initial['yaw_rad']
            assert abs(np.rad2deg(delta))<=settings['pusht_goal_delta_deg']
        elif task in ('cloth','rope'):
            points=np.fromstring(world.find('flexcomp').get('point'),sep=' ').reshape(-1,3)
            if task=='cloth':
                nx,ny=cfg['cloth']['mesh_size']
                width,depth=cfg['cloth']['size_m']
                assert task_data['cloth_size_m']==[width,depth]
                assert len(points)==nx*ny and np.ptp(points[:,2])==0
                displaced=(points+task_data['cloth_initial_displacement']).reshape(ny,nx,3)
                assert np.ptp(displaced[:,:,2])==pytest.approx(initial['cloth_wrinkle_height_m'])
                np.testing.assert_allclose(np.linalg.norm(np.diff(displaced,axis=0),axis=2),depth/(ny-1),rtol=1e-5)
                edge=np.asarray(task_data['fold_polygon'])[1]-np.asarray(task_data['fold_polygon'])[0]
                np.testing.assert_allclose(edge,[width,0])
                np.testing.assert_allclose(np.ptp(task_data['fold_polygon'],axis=0),[width,depth/2])
                np.testing.assert_allclose(np.ptp(task_data['unfold_polygon'],axis=0),[width,depth])
            else:
                assert np.ptp(points[:,2])==pytest.approx(initial['rope_arch_m'])


def test_cloth_size_accounts_for_initial_jitter_in_the_workspace():
    with pytest.raises(ValueError,match=r'world3d\.cloth\.size_m'):
        load_config(overrides={'world3d':{'cloth':{'size_m':[.50,.17]}}})


def test_finger_contact_sensor_measures_solved_world_force():
    model=mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body name="finger" pos="0 0 .095"><freejoint/>
            <geom type="sphere" size=".1" mass="1"/>
            <site name="pad" pos="0 0 -.098"/>
          </body>
        </worldbody></mujoco>
    """)
    frame,observation=snapshot(model,mujoco.MjData(model),[],'STOP')
    sensor=FingerContactSensor(model,[[model.site('pad').id]])
    force,position=sensor.sample(observation,frame['contacts'])
    assert force[0,0,0]>0
    np.testing.assert_allclose(force[0,0,1:],[0,0,force[0,0,0]])
    np.testing.assert_allclose(position[0,0],[0,0,-.003],atol=1e-8)
    assert not sensor.sample(observation,frame['contacts'][:0])[0].any()


def test_only_inner_pad_load_produces_a_dense_force_field():
    model=mujoco.MjModel.from_xml_string("""
        <mujoco><option gravity="0 0 0"/><worldbody>
          <geom name="pad" type="box" size=".02 .015 .005"/>
          <body pos="0 0 .014"><freejoint/><geom type="sphere" size=".01" mass="1"/></body>
        </worldbody></mujoco>
    """)
    cfg=load_config()
    surface=SurfaceSpec('finger','finger_contact','pad',[0,0,.005],[1,0,0],[0,1,0],[0,0,1],[.04,.03],[12,32])
    estimator=ForceEstimator(model,[surface],cfg['force'])
    data=mujoco.MjData(model)
    frame,observation=snapshot(model,data,[],'STOP')
    fields,diagnostics=estimator.estimate(observation,frame['contacts'],{'finger_contact'})
    field=fields['force/finger']
    assert field.shape==(12,32,3) and (field[:,:,0]>0).sum()>1
    target=diagnostics['finger']['target_nuv_N']
    assert target[0]>0
    np.testing.assert_allclose(field.sum(axis=(0,1),dtype=np.float64),target,atol=1e-6)

    data.qpos[2]=-.014
    frame,observation=snapshot(model,data,[],'STOP')
    assert len(frame['contacts']) and frame['contacts'][0,15]>0
    fields,_=estimator.estimate(observation,frame['contacts'],{'finger_contact'})
    assert not fields['force/finger'].any()


def test_grip_requires_the_named_piece_between_both_solved_pad_contacts():
    model=mujoco.MjModel.from_xml_string("""
        <mujoco><option gravity="0 0 0"/><worldbody>
          <geom name="pad_l" type="box" size=".02 .015 .003" pos="0 -.012 0" euler="-90 0 0"/>
          <geom name="pad_r" type="box" size=".02 .015 .003" pos="0 .012 0" euler="90 0 0"/>
          <body name="piece"><freejoint/><geom type="sphere" size=".01" mass="1"/></body>
          <body name="other" pos=".1 0 0"><geom type="sphere" size=".01"/></body>
        </worldbody></mujoco>
    """)
    data=mujoco.MjData(model)
    servo=load_config()['world3d']['servo']
    holder=SimpleNamespace(model=model,data=data,servo=servo,
                           pad_owners={model.geom('pad_l').id:(0,0),model.geom('pad_r').id:(0,1)})
    command=Command(np.zeros(3),True,Grasp('piece'))
    idle=Command(np.zeros(3))
    mujoco.mj_forward(model,data)
    ArmControl.update_grips(holder,(command,idle))
    assert holder.grips==['piece',None]
    ArmControl.update_grips(holder,(replace(command,grasp=Grasp('other')),idle))
    assert holder.grips==[None,None]
    data.qpos[1]=.006
    mujoco.mj_forward(model,data)
    assert data.ncon==1
    ArmControl.update_grips(holder,(command,idle))
    assert holder.grips==[None,None]


@pytest.mark.parametrize(('task','target'),[
    ('assembly','plug'),('cloth','cloth_0'),('pusht','t_object'),('box','lid'),
    ('rope','rope_0'),('marker','marker'),
])
def test_air_grasp_cannot_change_physics_in_any_world3d_task(task,target):
    cfg=load_config()
    settings=cfg['world3d']
    if not (project_path(settings['robot_assets'])/'aloha.xml').is_file():
        pytest.skip('需要 README 指定的 ALOHA 资产')
    spec=build_scene(cfg,task,np.random.default_rng(4))
    model=spec.compile()
    assert not np.isin(model.eq_type,[mujoco.mjtEq.mjEQ_CONNECT,mujoco.mjtEq.mjEQ_WELD]).any()
    state_flag=mujoco.mjtState.mjSTATE_INTEGRATION

    def close_jaws(grasp):
        data=mujoco.MjData(model)
        control=ArmControl(model,data,settings,spec.task['workspace'])
        control.park[:,2]=.2
        control.initialize()
        commands=tuple(Command(point.copy(),True,grasp) for point in control.positions())
        counters={'physics_steps':0}
        substeps=cfg['simulation']['physics_hz']//settings['frame_hz']
        for _ in range(4):
            control.apply(commands,1/settings['frame_hz'])
            assert collector._advance(control,commands,substeps,counters)
            assert control.grips==[None,None]
        np.testing.assert_array_equal(data.ctrl[control.fingers],settings['servo']['jaw_closed_m'])
        assert not data.qfrc_applied.any() and not data.xfrc_applied.any()
        state=np.empty(mujoco.mj_stateSize(model,state_flag))
        mujoco.mj_getState(model,data,state,state_flag)
        return state

    np.testing.assert_array_equal(close_jaws(Grasp(target)),close_jaws(None))


def test_expert_retries_when_the_closed_jaws_do_not_have_the_requested_part():
    settings=load_config()['world3d']
    position=np.array([[0,0,.1],[.1,0,.1]])
    commands=(Command(position[0],True,Grasp('plug')),Command(position[1]))
    policy=TaskPolicy.__new__(TaskPolicy)
    policy.group='expert'
    policy.name='assembly'
    policy.sequence=[Phase('grasp',commands)]
    policy.phase_index=0
    policy.phase_started=0.
    policy.reached_at=None
    policy.release_until=0.
    policy.settings=settings
    policy.data=SimpleNamespace(time=.2)
    policy.control=SimpleNamespace(positions=lambda:position,grips=[None,None],
                                   safe_lower=np.full(3,-.3),safe_upper=np.full(3,.3))
    assert policy.choose(0,{})==commands
    assert policy.reached_at is None
    policy.control.grips=['socket',None]
    policy.data.time=settings['phase_timeout_s']
    retry=policy.choose(1,{})
    assert policy.sequence is None and policy.phase_label=='retry_grasp'
    assert all(not command.closed and command.grasp is None for command in retry)


def test_box_recovers_from_lost_support_without_requesting_a_grasp(tmp_path):
    defaults=load_config()['world3d']
    if not (project_path(defaults['robot_assets'])/'aloha.xml').is_file():
        pytest.skip('需要 README 指定的 ALOHA 资产')
    cfg=load_config(overrides={'world3d':{
        'output':str(tmp_path),'tasks':['box'],
        'quotas':{'expert':0,'expert_mixed':1,'random':0,'retries':0,'failure_limit':1},
        'limits':{'box':{'duration_s':12}},
        'failure_templates':{'box':['lost_lid_support']},
        'point_cloud':{'mode':'off'},
        'cameras':{name:{'modalities':[]} for name in defaults['cameras']},
    }})
    result=collect_world3d(cfg,progress=None)
    assert result['completed']
    path,=Path(result['output']).glob('box/expert_mixed_*.h5')
    with EpisodeReader(path) as reader:
        assert reader.file.attrs['failure_template']=='lost_lid_support'
        terminal=reader.frame(-1,lazy=True)['event']
        index=terminal['failure_frame']
        assert terminal['metrics']['success'] and 0<index<reader.length-1
        events=[reader.frame(i,lazy=True)['event'] for i in range(reader.length)]
        assert all(e['contact_grasps']==[None,None] for e in events)
        assert all(e['requested_grasps']==[None,None] for e in events[:-1])
        assert any(e['metrics']['lid_supports']>0 for e in events[:index])
        failed=events[index]
        assert failed['failure_type']=='lost_lid_support'
        assert failed['metrics']['lid_supports']==0 and failed['metrics']['angle_rad']>.35
        assert any(e['controller_stage']=='failure_random' for e in events[index+1:])
        assert any(e['metrics']['lid_supports']>0 for e in events[index+1:])


def test_failure_template_configuration_requires_supported_unique_choices():
    for invalid in ([],['lost_lid_support','lost_lid_support'],['short_thread']):
        with pytest.raises(ValueError,match=r'failure_templates\.box'):
            load_config(overrides={'world3d':{'failure_templates':{'box':invalid}}})


def test_world3d_shared_bounds_accept_task_overrides_and_preserve_legacy_recordings(tmp_path):
    shared_lower=load_config()['world3d']['workspace']['lower']
    upper=[.32,.30,.32]
    cloth_lower=[-.31,-.29,-.04]
    cfg=load_config(overrides={'world3d':{'workspace':{'upper':upper},
                                         'limits':{'cloth':{'lower':cloth_lower}}}})
    world=cfg['world3d']
    assert world['point_cloud']['mode']=='depth'
    assert world3d_workspace(world,'cloth')==[cloth_lower,upper]
    assert world3d_workspace(world,'box')==[shared_lower,upper]
    # 历史回合禁用相机时仍应允许直接读取当时的几何点云。
    world.pop('point_cloud')
    world.pop('workspace')
    for task in world['limits'].values():
        task.update(lower=[-.5,-.3,-.1],upper=[.45,.30,.3])
    for camera in world['cameras'].values():
        camera['modalities']=[]
    world.pop('cloth')
    world['limits']['cloth'].update(lower=[-.15,-.16,-.03],upper=[.15,.16,.28])
    recorded=load_export_config(cfg)['world3d']
    assert recorded['point_cloud']['mode']=='geometry'
    assert 'size_m' not in recorded['cloth']
    assert world3d_workspace(recorded,'box')==[[-.5,-.3,-.1],[.45,.3,.3]]
    override=tmp_path/'no-cloud.yaml'
    override.write_text('world3d:\n  point_cloud: {mode: off}\n',encoding='utf-8')
    assert load_config(override)['world3d']['point_cloud']['mode']=='off'


def test_fixed_camera_fits_task_workspace_in_its_aspect_ratio():
    cfg=load_config()['world3d']
    expected={'overhead':(512,480,12.682),'front_left':(448,480,14.298),
              'front_right':(448,480,14.298)}
    for task in cfg['limits']:
        workspace=world3d_workspace(cfg,task)
        np.testing.assert_array_equal(workspace,[cfg['workspace']['lower'],cfg['workspace']['upper']])
        np.testing.assert_array_equal(np.sum(workspace,axis=0)[:2],[0,0])
        corners=np.array(list(product(*zip(*workspace))))
        for name,camera in cfg['cameras'].items():
            if camera['mount']!='world':
                continue
            fitted=fit_workspace_camera(camera,workspace,cfg['camera_workspace_margin'])
            width,height,fovy=expected[name]
            assert (fitted['width'],fitted['height'])==(width,height)
            assert fitted['fovy']==pytest.approx(fovy,abs=.002)
            assert fitted['position']==camera['position']
            rotation=camera_frame(fitted['position'],fitted['lookat'],fitted['up'])
            points=(corners-np.asarray(fitted['position']))@rotation
            tangent=np.max(np.abs(points[:,:2]/points[:,2,None]),axis=0)
            frame=np.tan(np.deg2rad(fitted['fovy']/2))*np.array([camera['width']/camera['height'],1])
            assert np.all(tangent<=frame)
            assert np.all((-points[:,2]>=camera['near']) & (-points[:,2]<=camera['far']))
            assert np.max(tangent/frame)>.93


def test_camera_workspace_masks_rgb_depth_and_labels_consistently():
    model=mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <camera name="overhead" pos="0 0 0.7"/>
          <body name="table" pos="0 0 -.025">
            <geom type="box" size=".6 .6 .025" rgba=".8 .3 .2 1"/>
          </body>
        </worldbody></mujoco>
    """)
    data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    camera={'width':80,'height':56,'near':.01,'far':2.,'clip_workspace':True}
    workspace=[[-.14,-.09,-.01],[.14,.09,.1]]
    with CameraSuite(model,{'overhead':camera},{'table':{'id':5,'class_id':2}},workspace=workspace) as suite:
        single=suite.render(data,{'rgb'})
        cropped=suite.render(data,{'rgb','depth','seg_instance','seg_geom'})
        camera['clip_workspace']=False
        raw=suite.render(data,{'rgb','depth'})
    mask=cropped['overhead/depth_valid']
    assert mask.any() and (~mask).any() and raw['overhead/depth_valid'].all()
    np.testing.assert_array_equal(cropped['overhead/rgb'],single['overhead/rgb'])
    np.testing.assert_array_equal(cropped['overhead/rgb'][mask],raw['overhead/rgb'][mask])
    assert not cropped['overhead/rgb'][~mask].any()
    assert np.isnan(cropped['overhead/depth'][~mask]).all()
    assert np.all(cropped['overhead/seg_instance'][mask]==5)
    assert not cropped['overhead/seg_instance'][~mask].any()
    assert np.all(cropped['overhead/seg_geom'][~mask]==-1)


def test_world3d_export_keeps_sparse_camera_timing_and_fixed_point_layout(tmp_path):
    cfg=load_config()
    cfg['simulation']['frame_hz']=50
    camera={**cfg['world3d']['cameras']['overhead'],'width':40,'height':30}
    camera.pop('fit_workspace')
    camera.pop('clip_workspace')
    cfg['world3d']['cameras']={'overhead':camera}
    spec=SceneSpec('<mujoco><worldbody><geom type="sphere" size=".02"/></worldbody></mujoco>',
                   {},[],{'workspace':[[-.15,-.15,0],[.15,.15,.2]]})
    model=spec.compile()
    data=mujoco.MjData(model)
    source=tmp_path/'scene.h5'
    writer=EpisodeWriter(source,cfg,None,spec,0)
    writer.set_attributes(pipeline='world3d')
    for index in range(5):
        data.time=index/50
        frame,_=snapshot(model,data,[],'CARTESIAN',index==4)
        arrays={}
        if index in (0,2,4):
            arrays={'point_cloud/xyz':np.array([[.011*index,.01,.03],[.08,.09,.11]],np.float32),
                    'point_cloud/color':np.array([[155,30,25],[20,235,200]],np.uint8),
                    'overhead/rgb':np.full((30,40,3),28+index*43,np.uint8)}
        forces=np.zeros((2,2,12,32,3),np.float32)
        forces[0,1,3:9,8:24]=[index*.006,-.015,.020]
        arrays['robot/finger_contact_field']=forces
        writer.append(frame,arrays,{}, {},{}, {})
    writer.attach_bundle(spec,model)
    writer.finish('timeout')

    root=export_episode(source,tmp_path/'preview',indices=[1,2,3],video_mode='both')
    report=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    assert report['completed'] and report['pipeline']=='world3d'
    assert [row['camera_samples']['overhead/rgb'] for row in report['frames']]==[0,2,2]
    assert [row['point_cloud_sample'] for row in report['frames']]==[0,2,2]
    images=[np.asarray(Image.open(root/f'preview_{index:08d}.png')) for index in [1,2,3]]
    assert all(image.shape==images[0].shape for image in images)
    assert np.any(images[1][:, :256]!=images[0][:, :256])
    assert report['videos']['combined']['fps']==50
    assert report['videos']['point_cloud/view']['representation']=='workspace_point_cloud'
    assert report['videos']['point_cloud/view']['width']==cfg['export']['point_cloud_view_size']
    contact=report['videos']['robot/finger_contact_view']
    assert contact['source_array']=='robot/finger_contact_field' and contact['units']=='N/cell'
    scale=cfg['export']['finger_contact_scale_n']
    assert contact['display_range']==[[0,scale],[-scale,scale],[-scale,scale]]
    with imageio.get_reader(root/contact['path']) as video:
        assert video.count_frames()==3
        assert np.any(video.get_data(0)!=video.get_data(1))
    with imageio.get_reader(root/'videos/overhead/rgb.mp4') as video:
        assert video.count_frames()==3
        assert video.get_data(0).mean()<video.get_data(1).mean()
        np.testing.assert_array_equal(video.get_data(1),video.get_data(2))
    with EpisodeReader(root/'arrays.h5') as reader:
        assert reader.modality(0,'overhead/rgb') is None
        assert reader.modality(0,'point_cloud/xyz') is None
        assert reader.modality(1,'overhead/rgb').shape==(30,40,3)
    subset=export_episode(root/'arrays.h5',tmp_path/'subset',save_arrays=False)
    manifest=json.loads((subset/'manifest.json').read_text(encoding='utf-8'))
    assert [frame['camera_samples']['overhead/rgb'] for frame in manifest['frames']]==[None,2,2]
    assert [frame['point_cloud_sample'] for frame in manifest['frames']]==[None,2,2]
    force_only=export_episode(source,tmp_path/'contact',indices=[0,4],save_arrays=False,
                              video_mode='separate',modalities=['robot/finger_contact_field'])
    report=json.loads((force_only/'manifest.json').read_text(encoding='utf-8'))
    assert list(report['videos'])==['robot/finger_contact_view']


def test_only_expert_retries_and_uses_failure_pool(tmp_path,monkeypatch):
    cfg=load_config(overrides={'world3d':{'quotas':{
        'expert':1,'expert_mixed':1,'random':1,'expert_random':1,'retries':2,'failure_limit':1}}})
    outcomes=iter(['timeout','timeout','success','timeout','invalid_workspace','timeout'])
    publications=[]

    class Writer:
        def finish(self,status,result):
            publications.append(result['group'])

    def attempt(cfg,task,group,seed,path,capacity,*,rgb_worker=None):
        status=next(outcomes)
        eligible=group!='expert' or status=='success'
        result={'status':status,'simulated_frames':5,'frames':5,'quota_eligible':eligible}
        if not eligible and not capacity:
            return None,{**result,'discarded':True}
        result['group']=group if eligible else 'failure'
        return Writer(),result

    monkeypatch.setattr(collector,'_attempt',attempt)
    result=collector._collect_task(cfg,'cloth',tmp_path)
    assert not result['unmet']
    assert result['total_frames']==25 and result['simulated_frames']==30
    assert result['groups']['expert']['discarded']==1
    for group in ('expert_mixed','random','expert_random'):
        assert result['groups'][group]['attempts']==result['groups'][group]['counted']==1
    assert result['groups']['random']['invalid_workspace']==1
    assert publications==['failure','expert','expert_mixed','random','expert_random']


def test_mixed_duration_quota_includes_timeouts(tmp_path,monkeypatch):
    cfg=load_config(overrides={'world3d':{
        'quotas':{'expert':2,'expert_mixed':1,'expert_seconds':.10,'expert_mixed_seconds':.08,
                  'random':0,'retries':1,'failure_limit':0},
        'limits':{'cloth':{'quotas':{'expert_mixed_seconds':.12}}}}})
    planned={'expert':iter([('success',7),('success',2)]),
             'expert_mixed':iter([('timeout',4),('success',4)])}
    saved=[]

    class Writer:
        def finish(self,status,result):
            saved.append(result['group'])

    def attempt(cfg,task,group,seed,path,capacity,*,rgb_worker=None):
        status,frames=next(planned[group])
        return Writer(),{'group':group,'status':status,
                         'simulated_frames':frames,'frames':frames,'quota_eligible':True}

    monkeypatch.setattr(collector,'_attempt',attempt)
    result=collector._collect_task(cfg,'cloth',tmp_path)
    assert result['unmet']=={}
    assert saved==['expert','expert','expert_mixed','expert_mixed']
    expert,mixed=(result['groups'][name] for name in ('expert','expert_mixed'))
    assert expert['target']==2 and expert['recorded_sim_seconds']==.14
    assert mixed['target']==1 and mixed['recorded_sim_seconds']==.12
    assert mixed['target_seconds']==.12 and mixed['attempts']==2 and mixed['timeouts']==1


def test_non_expert_quota_does_not_replace_empty_attempt(tmp_path,monkeypatch):
    cfg=load_config(overrides={'world3d':{'quotas':{
        'expert':0,'expert_mixed':2,'expert_mixed_seconds':.02,'random':0,'retries':4}}})
    results=iter([None,3])

    class Writer:
        def finish(self,status,result):
            pass

    def attempt(cfg,task,group,seed,path,capacity,*,rgb_worker=None):
        frames=next(results)
        if frames is None:
            return None,{'status':'invalid_physics','simulated_frames':0}
        return Writer(),{'group':group,'status':'timeout','simulated_frames':frames,'frames':frames}

    monkeypatch.setattr(collector,'_attempt',attempt)
    result=collector._collect_task(cfg,'cloth',tmp_path)
    group=result['groups']['expert_mixed']
    assert group['attempts']==2 and group['counted']==1
    assert group['invalid_physics']==1 and group['discarded']==0
    assert result['unmet']=={'expert_mixed':1}


@pytest.mark.parametrize('mode,attempts',[('expert',2),('expert_mixed',1),('expert_random',1)])
def test_seconds_only_quota_reports_unmet_after_attempts_with_no_time_progress(tmp_path,monkeypatch,mode,attempts):
    seconds_key=f'{mode}_seconds'
    cfg=load_config(overrides={'world3d':{'quotas':{
        'expert':0,'expert_mixed':0,'random':0,seconds_key:.02,'retries':1}}})

    class Writer:
        def finish(self,status,result):
            pass

    def attempt(cfg,task,group,seed,path,capacity,*,rgb_worker=None):
        assert group==mode
        return Writer(),{'group':group,'status':'success' if mode=='expert' else 'invalid_physics',
                         'simulated_frames':1,'frames':1,
                         'quota_eligible':True}

    monkeypatch.setattr(collector,'_attempt',attempt)
    result=collector._collect_task(cfg,'cloth',tmp_path)
    assert result['unmet']=={seconds_key:.02}
    assert result['groups'][mode]['attempts']==result['groups'][mode]['counted']==attempts


def test_random_preferences_hold_for_twenty_frames_and_preserve_direction():
    settings=load_config()['world3d']
    lower,upper=np.asarray(world3d_workspace(settings,'pusht'))
    position=np.array([[-.168,-.054,.106],[.152,-.054,.106]])
    control=SimpleNamespace(model=None,data=None,lower=lower,upper=upper,safe_lower=lower+.004,
                            safe_upper=upper-.004,park=position.copy(),
                            positions=lambda:position,grips=[None,None])
    draws=[]

    class RecordedRng:
        def __init__(self):
            self.generator=np.random.default_rng(11)

        def __getattr__(self,name):
            return getattr(self.generator,name)

        def choice(self,count,*,p):
            self.last_probabilities=p.copy()
            choice=self.generator.choice(count,p=p)
            draws.append(int(choice))
            return choice

    rng=RecordedRng()
    policy=TaskPolicy(control,{'name':'pusht','workspace':[lower,upper],
                               'goal_xy':[.055,-.055],'goal_yaw':0.},'random',rng,settings)
    blocks=[]
    for index in range(60):
        if index%20==0:
            start=position.copy()
        commands=policy.choose(index,{})
        event=policy.random_action
        probabilities=np.asarray(event['probabilities'])
        np.testing.assert_array_equal(probabilities,rng.last_probabilities)
        assert event['block_start']==index-index%20 and event['choice']==draws[-1]
        assert 1<probabilities.max()/probabilities.min()<=1.30
        if index%20==0:
            blocks.append(event['probabilities'])
            rolls=[command.roll for command in commands]
            assert all(0<abs(roll)<=.35 for roll in rolls)
        else:
            assert event['probabilities']==blocks[-1]
            assert [command.roll for command in commands]==rolls
        target=np.stack([command.position for command in commands])
        assert np.all(target>=policy.random_lower) and np.all(target<=policy.random_upper)
        displacement=target-position
        position+=displacement/np.maximum(1,np.linalg.norm(displacement,axis=1,keepdims=True)/.0036)
        if index%20==19:
            assert len(set(draws[-20:]))>1
            assert np.linalg.norm(position-start)>.015
    assert len(draws)==60 and len({tuple(block) for block in blocks})==3


@pytest.mark.parametrize('point_mode',('geometry','depth','off'))
def test_real_episode_multicamera_and_numeric_copy(tmp_path,point_mode):
    default=load_config()['world3d']
    if not (project_path(default['robot_assets'])/'aloha.xml').is_file():
        pytest.skip('需要 README 指定的 ALOHA 资产')
    cameras={name:{'modalities':[]} for name in default['cameras']}
    cameras['overhead'].update(width=64,height=48,every=2,modalities=['depth'])
    cameras['wrist_left'].update(width=56,height=40,near=.023,far=.38,every=3,modalities=['rgb'])
    cameras['wrist_right'].update(width=56,height=40)
    cfg=load_config(overrides={'world3d':{'output':str(tmp_path),'tasks':['cloth'],'rgb_backend':'opengl',
        'max_points':512,'point_spacing_m':.012,'limits':{'cloth':{'duration_s':.08}},
        'point_cloud':{'mode':point_mode,'depth_every':3,'cameras':['overhead','wrist_left','wrist_right']},
        'quotas':{'expert':0,'expert_mixed':0,'random':1,'failure_limit':0},'cameras':cameras}})
    report=collect_world3d(cfg,progress=None)
    assert report['completed'] and report['total_frames']==5
    path,=Path(report['output']).glob('cloth/*.h5')
    assert not (path.parent/'assets').exists()
    with EpisodeReader(path) as reader:
        assert reader.file.attrs['group']=='random'
        assert reader.length==report['total_frames']
        assert reader.frame(-1)['terminal'] and not reader.frame(-1)['event']['action_valid']
        assert reader.frame(0)['event']['random_action']['block_start']==0
        assert 'random_action' not in reader.frame(-1)['event']
        assert reader.modality(0,'wrist_left/rgb').shape==(40,56,3)
        assert reader.modality(1,'wrist_left/rgb') is None
        assert reader.modality(0,'overhead/depth').shape==(48,64)
        assert reader.frame(1)['calibration']['wrist_left']['near']==.023
        assert reader.modality(0,'robot/cartesian_action').shape==(2,10)
        assert reader.modality(0,'robot/finger_contact_force').shape==(2,2,4)
        assert reader.modality(0,'robot/finger_contact_position').shape==(2,2,3)
        field=reader.modality(0,'robot/finger_contact_field')
        assert field.shape==(2,2,12,32,3) and field.dtype==np.float32
        model=reader.model()
        assert model.opt.iterations==cfg['world3d']['cloth']['solver_iterations']
        assert all(not (model.equality(i).name or '').startswith('grasp_') for i in range(model.neq))
        assert reader.description['task']['grasp_model']=='contact'
        state=mujoco.MjData(model)
        mujoco.mj_setState(model,state,reader.frame(0)['state'],mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(model,state)
        assert np.ptp(state.flexvert_xpos[:,2])>.012
        assert not state.qfrc_applied.any() and not state.xfrc_applied.any()
        assert reader.modality(0,'overhead/rgb') is None
        assert reader.modality(0,'wrist_left/depth') is None
        assert reader.modality(0,'wrist_right/rgb') is None
        if point_mode=='depth':
            assert [frame for frame in range(reader.length) if reader.modality(frame,'point_cloud/xyz') is not None]==[0,3,4]
            assert reader.modality(3,'overhead/depth') is None
        xyz=reader.modality(0,'point_cloud/xyz')
        if point_mode=='off':
            assert xyz is None and 'point_cloud/color' not in reader.modality_names()
        else:
            assert len(xyz)>0
        names=['robot'] if point_mode=='off' else ['point_cloud','robot']
        target=reconstruct(path,tmp_path/'points.h5',names=names,indices=[0])
    with EpisodeReader(target) as result:
        np.testing.assert_array_equal(result.modality(0,'point_cloud/xyz'),xyz)
        np.testing.assert_array_equal(result.modality(0,'robot/finger_contact_field'),field)
        assert result.modality(0,'wrist_left/rgb') is None


@pytest.mark.parametrize('intervals,probability,expected',[
    (4,0,()),(6,0,(4,5)),(14,0,(4,5,6,7)),(14,1,(4,5,6,7,12,13)),
])
def test_expert_random_timeout_and_action_stream(tmp_path,intervals,probability,expected):
    default=load_config()['world3d']
    if not (project_path(default['robot_assets'])/'aloha.xml').is_file():
        pytest.skip('需要 README 指定的 ALOHA 资产')
    cfg=load_config(overrides={'world3d':{
        'output':str(tmp_path),'tasks':['cloth'],'rgb_backend':'opengl',
        'point_cloud':{'mode':'off'},
        'cameras':{name:{'modalities':[]} for name in default['cameras']},
        'random_preference_frames':4,'expert_random_probability':probability,
        'limits':{'cloth':{'duration_s':intervals/default['frame_hz'],'quotas':{'expert_random':1}}},
        'quotas':{'expert':0,'expert_mixed':0,'random':0,'retries':0,'failure_limit':0},
    }})
    report=collect_world3d(cfg,progress=None)
    group=report['tasks']['cloth']['groups']['expert_random']
    assert report['completed']
    assert group['attempts']==1
    paths=list(Path(report['output']).glob('cloth/*.h5'))
    assert group['timeouts']==1 and group['counted']==1
    path,=paths
    with EpisodeReader(path) as reader:
        assert reader.file.attrs['group']==reader.file.attrs['attempt_group']=='expert_random'
        events=[reader.frame(i,lazy=True)['event'] for i in range(reader.length)]
        actual=tuple(i for i,event in enumerate(events) if 'random_action' in event)
        assert actual==expected
        assert json.loads(reader.file.attrs['metrics'])['random_frames']==len(expected)
        assert all(events[i]['controller_stage']=='expert_random' for i in actual)
        assert all(events[i]['random_action']['block_start']==i-i%4 for i in actual)
        assert all(event['failure_frame'] is None and event['failure_type'] is None for event in events)
        assert not events[-1]['action_valid']
        for i in range(reader.length-1):
            action=reader.modality(i,'robot/cartesian_action')
            state=reader.modality(i,'robot/cartesian_state')
            action_axes=action[:,3:9].reshape(2,2,3)
            state_axes=state[:,3:9].reshape(2,2,3)
            trace=(action_axes*state_axes).sum(axis=(1,2))
            trace+=(np.cross(*action_axes.transpose(1,0,2))*np.cross(*state_axes.transpose(1,0,2))).sum(axis=1)
            angle=np.arccos(np.clip((trace-1)/2,-1,1))
            assert (angle<=default['max_rotation_rad_s']/default['frame_hz']+1e-4).all()
        if actual:
            assert any(np.abs(reader.modality(i,'robot/cartesian_action')[:,8]).max()>.01 for i in actual)


def test_tool_roll_rotates_about_forward_axis_even_past_vertical():
    for arm in (0,1):
        neutral=_orientation(arm,2.,yaw=.61)
        rolled=_orientation(arm,2.,yaw=.61,roll=np.pi/2)
        assert neutral[2,2]<0
        np.testing.assert_allclose(rolled[:,0],neutral[:,0])
        np.testing.assert_allclose(rolled[:,1],neutral[:,2])
        np.testing.assert_allclose(rolled[:,2],-neutral[:,1],atol=1e-15)


@pytest.mark.parametrize('mode,reason',[
    ('expert_mixed','invalid_workspace'),('random','invalid_workspace'),
    ('expert_random','invalid_physics'),('expert','invalid_workspace'),
])
def test_stopped_episode_keeps_last_valid_observation(tmp_path,monkeypatch,mode,reason):
    defaults=load_config()['world3d']
    if not (project_path(defaults['robot_assets'])/'aloha.xml').is_file():
        pytest.skip('需要 README 指定的 ALOHA 资产')
    cameras={name:{'modalities':[]} for name in defaults['cameras']}
    cameras['overhead'].update(width=64,height=48,every=5,modalities=['depth'])
    quotas={group:int(group==mode) for group in collector.GROUPS}
    cfg=load_config(overrides={'world3d':{
        'output':str(tmp_path),'tasks':['assembly'],'rgb_backend':'opengl','cameras':cameras,
        'limits':{'assembly':{'duration_s':.12}},'point_cloud':{'mode':'off'},'random_preference_frames':1,
        'quotas':{**quotas,'retries':0,'failure_limit':1 if mode=='expert' else 0},
    }})
    original=collector._advance

    def stop(control,commands,count,counters):
        if commands is not None and control.data.time>=.019:
            control.data.qpos[0]=np.nan
            counters['invalid_reason']=reason
            return False
        return original(control,commands,count,counters)

    monkeypatch.setattr(collector,'_advance',stop)
    report=collect_world3d(cfg,progress=None)
    groups=report['tasks']['assembly']['groups']
    assert groups[mode]['attempts']==groups[mode][reason]==1
    assert report['completed']==(mode!='expert')
    assert groups['failure']['episodes']==int(mode=='expert')
    path,=Path(report['output']).glob('assembly/*.h5')
    with EpisodeReader(path) as reader:
        assert reader.length==2
        assert reader.file.attrs['group']==('failure' if mode=='expert' else mode)
        assert reader.file.attrs['status']==reader.file.attrs['termination']==reason
        final=reader.frame(-1,lazy=True)
        assert final['time']==pytest.approx(.02) and final['terminal']
        assert np.isfinite(final['state']).all()
        assert final['event']['termination']==reason and not final['event']['action_valid']
        assert 'requested_grasps' not in final['event'] and 'random_action' not in final['event']
        assert reader.modality(-1,'overhead/depth').shape==(48,64)
        np.testing.assert_array_equal(reader.modality(-1,'robot/cartesian_action'),
                                      reader.modality(-1,'robot/cartesian_state'))
        if mode=='expert_random':
            assert json.loads(reader.file.attrs['metrics'])['random_frames']==0


def test_expert_random_quota_round_trips_and_rejects_invalid_probability():
    from config import load_export_config

    recorded=load_config()
    world=recorded['world3d']
    assert world['quotas']['expert_random']==world['quotas']['expert_random_seconds']==0
    assert world['failure_templates']['cloth']==[
        'missed_edge','skewed_pull','both_edges_missed','edge_slipped','incomplete_unfold','misregistered_fold',
    ]
    del world['quotas']['expert_random']
    del world['quotas']['expert_random_seconds']
    del world['expert_random_probability']
    world['failure_templates']['assembly']=['off_axis_insertion','shallow_seating']
    restored=load_export_config(recorded)
    assert restored['world3d']['quotas']['expert_random']==0
    assert restored['world3d']['quotas']['expert_random_seconds']==0
    assert restored['world3d']['expert_random_probability']==.25
    assert restored['world3d']['failure_templates']['assembly']==['off_axis_insertion','shallow_seating']
    with pytest.raises(ValueError,match='expert_random_probability'):
        load_config(overrides={'world3d':{'expert_random_probability':1.1}})


@pytest.mark.parametrize('duration,expected_status,observed_failure',[
    (.08,'timeout',False),(1.4,'timeout',True),(12,'success',True),
])
def test_mixed_expert_keeps_epochs_with_and_without_recovery(tmp_path,duration,expected_status,observed_failure):
    default=load_config()['world3d']
    if not (project_path(default['robot_assets'])/'aloha.xml').is_file():
        pytest.skip('需要 README 指定的 ALOHA 资产')
    cfg=load_config(overrides={'world3d':{
        'output':str(tmp_path),'tasks':['assembly'],'rgb_backend':'opengl',
        'point_cloud':{'mode':'off'},
        'cameras':{name:{'modalities':[]} for name in default['cameras']},
        'limits':{'assembly':{'duration_s':duration}},
        'failure_templates':{'assembly':['plug_grasp_miss']},
        'quotas':{'expert':0,'expert_mixed':1,'random':0,'retries':0,'failure_limit':0},
    }})
    report=collect_world3d(cfg,progress=None)
    assert report['completed']
    assert report['tasks']['assembly']['groups']['expert_mixed']['attempts']==1
    assert report['tasks']['assembly']['groups']['failure']['episodes']==0
    path,=Path(report['output']).glob('assembly/expert_mixed_*.h5')
    with EpisodeReader(path) as reader:
        final=reader.frame(-1,lazy=True)['event']
        assert reader.file.attrs['status']==expected_status
        assert reader.file.attrs['failure_template']=='plug_grasp_miss'
        assert reader.file.attrs['failure_observed']==observed_failure
        assert final['metrics']['success']==(expected_status=='success')
        assert json.loads(reader.file.attrs['metrics'])['recovered']==(expected_status=='success')
        assert (final['failure_frame'] is not None)==observed_failure
        if not observed_failure:
            return
        observed=reader.frame(final['failure_frame'],lazy=True)['event']
        assert observed['failure_type']=='plug_grasp_miss'
        assert observed['contact_grasps'][1] is None
        assert observed['metrics']['empty_gripper_rise_m']>.012
        assert observed['metrics']['object_rise_m']<.010
        assert any(reader.frame(i,lazy=True)['event']['controller_stage']=='failure_random'
                   for i in range(final['failure_frame']+1,reader.length))
