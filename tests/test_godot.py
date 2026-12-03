"""验证三后端共用的数据契约、Godot 传输、失败回收和重建/导出选择。

模块: tests/test_godot.py
依赖: pytest, mujoco, numpy, h5py, config, data, src.physics, src.world3d, src.reconstruction, vis
读取配置: config/default.yaml
对外接口: —
说明: 单元测试替换 RGB 工作进程；真实 GPU 验收使用 scripts.verify_godot。
"""

import json
from pathlib import Path
import sys

import h5py
import mujoco
import numpy as np
import pytest

from config import load_config,load_export_config
from data import EpisodeReader,EpisodeWriter
from src.physics import snapshot, state_attributes
from src.scene import SceneSpec
from src.sensors import CameraSuite
from src.world3d.godot import GodotWorker,mesh_corner_normals
from src.reconstruction import FrameResolver,reconstruct
from vis import export_episode


def test_godot_default_preserves_legacy_backend_and_explicit_quality():
    cfg=load_config()
    assert cfg['world3d']['rgb_backend']=='godot'
    assert cfg['export']['world3d_rgb_backend']=='recorded'
    cfg['world3d']['godot']['taa_settle_frames']=3
    assert load_export_config(cfg)['world3d']['godot']['taa_settle_frames']==3
    cfg['world3d'].pop('rgb_backend')
    cfg['world3d'].pop('godot')
    cfg['world3d'].pop('godot_executable')
    legacy=load_export_config(cfg)['world3d']
    assert legacy['rgb_backend']=='opengl' and legacy['godot']['taa_settle_frames']==8


@pytest.mark.parametrize('invalid',[
    {'msaa_samples':3},{'taa_settle_frames':0},{'taa_settle_frames':1.5},
    {'shadow_map_size':1000},{'shadow_filter_quality':6},{'light_energy_scale':float('nan')},
    {'rendering_driver':'opengl3'},{'rendering_method':'gl_compatibility'},
    {'shadow_bias':-1},{'timeout_s':0},
])
def test_godot_config_rejects_invalid_render_settings(invalid):
    with pytest.raises(ValueError,match='world3d.godot'):
        load_config(overrides={'world3d':{'godot':invalid}})


def test_godot_sharp_normals_do_not_round_hard_edges():
    vertices=[[0,0,0],[1,0,0],[0,1,0],[0,0,1]]
    faces=[[0,1,2],[0,3,1]]
    normals=np.array(mesh_corner_normals(vertices,faces)).reshape(2,3,3)
    np.testing.assert_allclose(normals[0],np.tile([0,0,1],(3,1)))
    np.testing.assert_allclose(normals[1],np.tile([0,1,0],(3,1)))
    assert vertices[0]==[0,0,0] and faces[0]==[0,1,2]


def test_godot_missing_executable_cleans_temporary_project(tmp_path):
    worker=GodotWorker(tmp_path/'missing.exe',load_config()['world3d']['godot'])
    with pytest.raises(FileNotFoundError,match='world3d.godot_executable'):
        worker.render(object(),dict,{})
    assert worker.process is None and worker.temp is None
    worker.close()


def test_godot_process_exit_reports_error_and_cleans_up(tmp_path,monkeypatch):
    from src.world3d import rgb_worker
    executable=tmp_path/'Godot With Spaces.exe'
    executable.touch()
    original=rgb_worker.subprocess.Popen
    observed={}
    def substitute(args,**kwargs):
        assert args[0]==str(executable)
        assert '--headless' not in args
        assert args[args.index('--rendering-driver')+1]=='vulkan'
        script='import sys; print(\'3DWS_GODOT {"version":"test"}\',flush=True); sys.stdin.readline(); sys.exit(17)'
        process=original([sys.executable,'-B','-c',script],**kwargs)
        observed.update(process=process,path=Path(kwargs['cwd']))
        return process
    monkeypatch.setattr(rgb_worker.subprocess,'Popen',substitute)
    worker=GodotWorker(executable,load_config()['world3d']['godot'])
    with pytest.raises(RuntimeError,match='Godot 后台进程'):
        worker.render(object(),lambda:{'meshes':{}},{})
    assert observed['process'].poll()==17 and not observed['path'].exists()


def test_godot_packs_cloth_textures_in_shader_order(tmp_path):
    worker=GodotWorker(tmp_path/'unused.exe',load_config()['world3d']['godot'])
    worker.path=tmp_path
    vertices=np.arange(1026*3,dtype=np.float32).reshape(-1,3)
    normals=-vertices
    uv=np.arange(1026*2,dtype=np.float32).reshape(-1,2)/2048
    frame={'cloth':(vertices,normals,uv.ravel())}
    metadata=worker._prepare_frame(frame)['cloth']
    assert metadata=={'width':1024,'height':2,'count':1026,
                      'lower':vertices[0].tolist(),'upper':vertices[-1].tolist()}
    positions,normal_data=np.fromfile(tmp_path/'cloth.bin',dtype='<f4').reshape(2,2048,4)
    np.testing.assert_array_equal(positions[:1026],np.column_stack((vertices,uv[:,0])))
    np.testing.assert_array_equal(normal_data[:1026],np.column_stack((normals,uv[:,1])))
    assert not positions[1026:].any() and not normal_data[1026:].any()
    assert frame['cloth'][0] is vertices


def test_godot_rgb_buffer_splits_mixed_cameras_into_writable_arrays(tmp_path):
    worker=GodotWorker(tmp_path/'unused.exe',load_config()['world3d']['godot'])
    worker.path=tmp_path
    frame={'cameras':[{'width':2,'height':3},{'width':3,'height':1}]}
    path=tmp_path/'frame.rgb'
    path.write_bytes(bytes(range(27)))
    first,second=worker._read_images(frame)
    np.testing.assert_array_equal(first,np.arange(18,dtype=np.uint8).reshape(3,2,3))
    np.testing.assert_array_equal(second,np.arange(18,27,dtype=np.uint8).reshape(1,3,3))
    first[:]=0
    assert not first.any() and second[0,0,0]==18 and not path.exists()
    path.write_bytes(bytes(26))
    with pytest.raises(RuntimeError,match='载荷长度'):
        worker._read_images(frame)


def test_godot_recovers_after_same_frame_geometry_fails(tmp_path,monkeypatch):
    from src.world3d import rgb_worker
    executable=tmp_path/'Godot.exe'
    executable.touch()
    original=rgb_worker.subprocess.Popen
    observed=[]
    script="""
from pathlib import Path
import json
import sys

def reply(**values):
    print('3DWS_GODOT ' + json.dumps(values), flush=True)

reply(version='test')
for line in sys.stdin:
    if line.strip() == 'frame':
        Path('frame.rgb').write_bytes(bytes([3, 5, 7]))
    reply(ok=True)
"""
    def substitute(args,**kwargs):
        process=original([sys.executable,'-B','-c',script],**kwargs)
        observed.append((process,Path(kwargs['cwd'])))
        return process
    monkeypatch.setattr(rgb_worker.subprocess,'Popen',substitute)
    frame={'cloth':None,'cameras':[{'width':1,'height':1}]}
    worker=GodotWorker(executable,load_config()['world3d']['godot'])
    scene=object()

    def fail():
        raise ValueError('geometry failed')

    try:
        with pytest.raises(ValueError,match='geometry failed'):
            worker.render(scene,lambda:{'meshes':{}},frame,during_render=fail)
        process,path=observed[0]
        assert process.poll() is not None and not path.exists() and worker.process is None
        image,=worker.render(scene,lambda:{'meshes':{}},frame)
        np.testing.assert_array_equal(image,[[[3,5,7]]])
        assert len(observed)==2
    finally:
        worker.close()


@pytest.fixture
def small_world(tmp_path):
    cfg=load_config(overrides={'world3d':{'rgb_backend':'opengl'},'storage':{'numeric_export':{'rgb_bits':8}}})
    cfg['simulation']['frame_hz']=50
    camera={**cfg['world3d']['cameras']['overhead'],'width':48,'height':32,'every':2}
    cameras={'overhead':camera}
    spec=SceneSpec('''<mujoco><worldbody>
      <camera name="overhead" pos="0 0 1" fovy="40"/>
      <body name="table" pos="0 0 -.05"><geom name="worktop" type="box" size=".5 .5 .05"/></body>
      </worldbody></mujoco>''',{'table':{'id':1,'class_id':1,'class_name':'table'}},[],
      {'kind':'world3d','name':'pusht','workspace':[[-.2,-.2,-.01],[.2,.2,.1]],
       'cameras':cameras,'point_cloud':{'mode':'off'}})
    model=spec.compile()
    data=mujoco.MjData(model)
    path=tmp_path/'source.h5'
    writer=EpisodeWriter(path,cfg,None,spec,0)
    writer.set_attributes(pipeline='world3d',rgb_backend='opengl',**state_attributes(model))
    with CameraSuite(model,cameras,spec.entities,workspace=spec.task['workspace']) as suite:
        for index in range(3):
            data.time=index/50
            frame,obs=snapshot(model,data,list(spec.entities),'STOP',index==2)
            calibration=suite.calibration(obs)
            arrays=suite.render(obs,{'rgb','depth'}) if index%2==0 else {}
            writer.append(frame,arrays,{}, {},calibration,{})
    writer.attach_bundle(spec,model)
    writer.finish('timeout')
    return path


def fake_worker(monkeypatch):
    from src.world3d import replay
    closed=[]
    class Worker:
        version='test'
        attributes={'godot_version':'test','godot_gpu_backend':'test','godot_gpu_device':'unit'}
        def render(self,token,definition,frame):
            assert definition()['geoms']
            return [np.full((c['height'],c['width'],3),157,np.uint8) for c in frame['cameras']]
        def close(self):
            closed.append(True)
    monkeypatch.setattr(replay,'create_rgb_worker',lambda settings,backend:None if backend=='opengl' else Worker())
    return closed


@pytest.mark.parametrize('backend',['opengl','blender','godot'])
def test_reconstruct_three_backends_preserves_physics_depth_and_exposure(small_world,tmp_path,monkeypatch,backend):
    closed=fake_worker(monkeypatch)
    target=reconstruct(small_world,tmp_path/(backend+'.h5'),rgb_backend=backend)
    with EpisodeReader(small_world) as source,EpisodeReader(target) as output:
        assert output.file.attrs['rgb_backend']==backend
        assert source.bundle_id==output.bundle_id
        assert output.modality(1,'overhead/rgb') is None
        for index in (0,2):
            np.testing.assert_array_equal(source.frame(index)['state'],output.frame(index)['state'])
            depth=source.modality(index,'overhead/depth')
            np.testing.assert_array_equal(depth,output.modality(index,'overhead/depth'))
            rgb=output.modality(index,'overhead/rgb')
            if backend!='opengl':
                mask=output.modality(index,'overhead/depth_valid')
                assert np.all(rgb[mask]==157) and not rgb[~mask].any()
    assert bool(closed)==(backend!='opengl')


def test_missing_rgb_reconstruction_and_export_use_same_backend(small_world,tmp_path,monkeypatch):
    fake_worker(monkeypatch)
    depth_only=reconstruct(small_world,tmp_path/'depth-only.h5',names=['depth'])
    restored=reconstruct(depth_only,tmp_path/'restored.h5',names=['rgb','depth'],rgb_backend='godot')
    with EpisodeReader(restored) as reader:
        assert reader.modality(0,'overhead/rgb').max()==157
        assert reader.modality(1,'overhead/rgb') is None
        assert reader.modality(2,'overhead/rgb').max()==157
    exported=export_episode(small_world,tmp_path/'export',indices=[0,2],video=False,array_format='both',
                            cfg={'export':{'world3d_rgb_backend':'godot'}})
    manifest=json.loads((exported/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['rgb_rendering']['backend']=='godot'
    with EpisodeReader(exported/'arrays.h5') as reader:
        for index in range(2):
            actual=reader.modality(index,'overhead/rgb')
            np.testing.assert_array_equal(actual,np.load(exported/f'{index*2:08d}/overhead_rgb.npy'))


def test_recorded_export_does_not_start_external_renderer(small_world,tmp_path,monkeypatch):
    from src.world3d import replay
    def forbidden(*args):
        raise AssertionError('recorded arrays must not create a renderer')
    monkeypatch.setattr(replay,'create_rgb_worker',forbidden)
    with EpisodeReader(small_world) as reader,FrameResolver(reader) as resolver:
        values,sources,_=resolver.resolve(0)
        assert 'overhead/rgb' in values and set(sources.values())=={'recorded'}
    export_episode(small_world,tmp_path/'recorded',video=False)


def test_rgb_cache_retains_backend_metadata_and_invalidates_quality(small_world,tmp_path,monkeypatch):
    fake_worker(monkeypatch)
    reconstructed=reconstruct(small_world,rgb_backend='godot')
    assert reconstructed.exists()
    from src.world3d import replay
    def forbidden(*args):
        raise AssertionError('compatible RGB cache must be reused')
    monkeypatch.setattr(replay,'create_rgb_worker',forbidden)
    output=export_episode(small_world,tmp_path/'cached-export',video=False,
                          cfg={'export':{'world3d_rgb_backend':'godot'}})
    manifest=json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['rgb_rendering']['backend']=='godot'
    assert manifest['rgb_rendering']['godot_gpu_device']=='unit'
    with EpisodeReader(small_world) as reader:
        cfg=load_export_config(reader.cfg,{'export':{'world3d_rgb_backend':'godot'}})
        with FrameResolver(reader,cfg) as resolver:
            assert resolver.cache.files
        cfg['world3d']['godot']['taa_settle_frames']+=1
        with FrameResolver(reader,cfg) as resolver:
            assert not resolver.cache.files


@pytest.mark.parametrize('backend,overrides',[
    ('godot',{'godot_executable':'alternate/godot.exe'}),
    ('blender',{'blender_dir':'alternate/blender','blender_gpu_backend':'vulkan'}),
])
def test_rgb_replay_uses_explicit_runtime_settings_and_versions_cache(small_world,tmp_path,monkeypatch,backend,overrides):
    from src.world3d import replay
    launches=fake_worker(monkeypatch)
    create=replay.create_rgb_worker

    def create_checked(settings,selected):
        assert selected==backend
        assert {key:settings[key] for key in overrides}==overrides
        return create(settings,selected)

    monkeypatch.setattr(replay,'create_rgb_worker',create_checked)
    cfg={'world3d':overrides,'export':{'world3d_rgb_backend':backend}}
    target=reconstruct(small_world,cfg=cfg,names=['rgb'])
    export_episode(small_world,tmp_path/'export',cfg=cfg,video=False,modalities=['rgb'])
    assert len(launches)==1

    for key in overrides:
        changed={'world3d':{**overrides,key:load_config()['world3d'][key]},'export':cfg['export']}
        with EpisodeReader(small_world) as reader,FrameResolver(reader,changed) as resolver:
            assert not resolver.cache.files

    with h5py.File(target,'r+') as file:
        file.attrs['cache_version']=1
    with EpisodeReader(small_world) as reader,FrameResolver(reader,cfg) as resolver:
        assert not resolver.cache.files


def test_missing_rgb_export_holds_the_previous_original_exposure(small_world,tmp_path,monkeypatch):
    fake_worker(monkeypatch)
    source=reconstruct(small_world,tmp_path/'depth.h5',names=['depth'])
    output=export_episode(source,tmp_path/'held',indices=[1,2],save_arrays=False,modalities=['rgb'],
                          video_mode='separate',cfg={'export':{'world3d_rgb_backend':'godot'}})
    manifest=json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['frames'][0]['camera_samples']['overhead/rgb']==0
    assert manifest['frames'][1]['camera_samples']['overhead/rgb']==2


def test_explicit_depth_valid_reconstruction_does_not_require_rgb(small_world,tmp_path,monkeypatch):
    from src.world3d import replay
    def native(settings,backend):
        assert backend=='opengl'
        return None
    monkeypatch.setattr(replay,'create_rgb_worker',native)
    source=reconstruct(small_world,tmp_path/'rgb.h5',names=['rgb'])
    output=reconstruct(source,tmp_path/'mask.h5',names=['overhead/depth_valid'],rgb_backend='opengl')
    with EpisodeReader(small_world) as original,EpisodeReader(output) as restored:
        np.testing.assert_array_equal(original.modality(0,'overhead/depth_valid'),restored.modality(0,'overhead/depth_valid'))
