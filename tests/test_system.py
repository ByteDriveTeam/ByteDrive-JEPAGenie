"""验证真实 MuJoCo 的随机化、同步快照、存储和重建契约。"""

from copy import deepcopy
import json
import shutil
import h5py
import numpy as np
import pytest
import mujoco
from config import load_config
from src.scene import load_scene,SurfaceSpec
from src.physics import snapshot,advance,restore
from src.recording import collect,RecordSession
from src.sensors import ForceEstimator
from src.reconstruction import FrameResolver,reconstruct
from data import EpisodeReader


def small_config(tmp_path,**extra):
    overrides={'storage':{'output':str(tmp_path)},'simulation':{'duration_s':0.2,'frame_hz':30},
               'controller':{'mode':'random'},'cameras':{'overhead':{'width':64,'height':64}},
               'modalities':{'table_force':{'resolution':[48,48]},'cube_force':{'resolution':[24,24]}}}
    from config import _merge
    _merge(overrides,extra) if extra else None
    return load_config(overrides=overrides)


def test_invalid_config():
    with pytest.raises(ValueError,match='整数倍'):
        load_config(overrides={'simulation':{'frame_hz':29}})
    with pytest.raises(ValueError,match='范围无效'):
        load_config(overrides={'randomization':{'friction_ranges':{'table_t':[0.8,0.2]}}})
    with pytest.raises(ValueError,match='未知配置'):
        load_config(overrides={'scene':{'typo':1}})


def test_randomization_repeatable_and_effective():
    cfg=load_config()
    a=load_scene(cfg,np.random.default_rng(19)); b=load_scene(cfg,np.random.default_rng(19)); c=load_scene(cfg,np.random.default_rng(20))
    assert a.xml == b.xml
    assert a.randomization != c.randomization
    model=a.compile()
    def pair_mu(first,second):
        ids={model.geom(first).id,model.geom(second).id}
        index=next(i for i in range(model.npair) if {int(model.pair_geom1[i]),int(model.pair_geom2[i])} == ids)
        return model.pair_friction[index,0]
    assert pair_mu('table_top','t_0') == a.randomization['friction']['table_t']
    assert pair_mu('table_top','pusher_geom') == a.randomization['friction']['table_pusher']
    assert pair_mu('pusher_geom','t_0') == a.randomization['friction']['pusher_t']
    for group,value in a.randomization['friction'].items():
        lo,hi=cfg['randomization']['friction_ranges'][group]
        assert lo <= value <= hi
    np.testing.assert_array_equal(model.geom_rgba[model.geom('t_0').id],np.array(a.randomization['rgba']['t'],np.float32))
    np.testing.assert_array_equal(model.geom_rgba[model.geom('t_0').id],model.geom_rgba[model.geom('t_1').id])


def test_snapshot_does_not_mutate_live_and_acceleration_is_same_time():
    cfg=load_config(); spec=load_scene(cfg,np.random.default_rng(0)); model=spec.compile(); data=mujoco.MjData(model)
    advance(model,data,300); data.ctrl[:]=[0.15,0]
    before=data.qpos.copy(); warmstart=data.qacc_warmstart.copy()
    frame,obs=snapshot(model,data,list(spec.entities),'D')
    np.testing.assert_array_equal(data.qpos,before)
    np.testing.assert_array_equal(data.qacc_warmstart,warmstart)
    restored=mujoco.MjData(model)
    mujoco.mj_setState(model,restored,frame['state'],mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(model,restored)
    np.testing.assert_array_equal(restored.qacc,frame['qacc'])
    assert np.linalg.norm(frame['qacc']-frame['qacc_warmstart']) > 1
    assert frame['time'] == data.time
    assert frame['bodies'].shape == (len(spec.entities),19)


def test_snapshot_contact_rows_match_mujoco_order_and_wrenches():
    model=mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
        <geom type="plane" size="1 1 .01" margin=".02" gap=".01"/>
        <body pos="-.1 0 .025"><freejoint/><geom size=".03"/></body>
            <body pos=".1 0 .055"><freejoint/><geom size=".03"/></body>
    </worldbody></mujoco>
    """)
    frame,obs=snapshot(model,mujoco.MjData(model),[],'STOP')
    assert obs.ncon == 2
    assert any(contact.efc_address < 0 for contact in obs.contact)
    for index,contact in enumerate(obs.contact):
        force=np.zeros(6,np.float64)
        mujoco.mj_contactForce(model,obs,index,force)
        expected=np.concatenate(([contact.geom1,contact.geom2,contact.dist],contact.pos,contact.frame,force))
        assert frame['contacts'][index].tobytes() == expected.tobytes()


def test_static_support_and_dense_force():
    cfg=load_config(); spec=load_scene(cfg,np.random.default_rng(1)); model=spec.compile(); data=mujoco.MjData(model)
    advance(model,data,600)
    frame,obs=snapshot(model,data,list(spec.entities),'STOP')
    np.testing.assert_allclose(frame['bodies'][:,13:19],0,atol=1e-6)
    arrays,diagnostics=ForceEstimator(model,spec.surfaces,cfg['force']).estimate(obs,frame['contacts'],{'cube_force','table_force'})
    total=arrays['force/table'][...,0].sum(dtype=np.float64)
    supported_mass = cfg['scene']['t_mass'] + cfg['scene']['pusher_mass']
    supported_mass += sum(obj['mass'] for obj in spec.randomization['clutter'] if obj['dynamic'])
    assert abs(total-9.81*supported_mass) < 1e-4
    assert np.count_nonzero(arrays['force/table'][...,0]) > 100
    assert all(not np.any(arrays['force/'+name]) for name in ('xp','xn','yp','yn'))
    for diag in diagnostics.values():
        np.testing.assert_allclose(diag['sum_nuv_N'],diag['target_nuv_N'],rtol=1e-5,atol=1e-5)


def test_free_fall_acceleration_includes_gravity_not_specific_force():
    model=mujoco.MjModel.from_xml_string('<mujoco><option integrator="implicitfast"/><worldbody><body name="ball" pos="0 0 1"><freejoint/><geom type="sphere" size="0.05"/></body></worldbody></mujoco>')
    data=mujoco.MjData(model)
    frame,_=snapshot(model,data,['ball'],'STOP')
    np.testing.assert_allclose(frame['bodies'][0,13:16],[0,0,-9.81],atol=1e-12)
    np.testing.assert_allclose(frame['bodies'][0,16:19],0,atol=1e-12)


def test_side_force_and_fallback_conservation():
    cfg=load_config(); spec=load_scene(cfg,np.random.default_rng(2)); model=spec.compile(); data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    cube=model.geom('pusher_geom').id; other=model.geom('t_0').id
    # 合成接触只用于估计器合力与坐标约定测试，不作为真实碰撞证据。
    record=np.zeros((1,21)); record[0,:3]=[cube,other,-.001]
    record[0,3:6]=data.geom_xpos[cube]+[.03,0,0]
    record[0,6:15]=np.eye(3).ravel(); record[0,15:18]=[2,.4,.3]
    arrays,diag=ForceEstimator(model,spec.surfaces,cfg['force']).estimate(data,record,{'cube_force'})
    np.testing.assert_allclose(arrays['force/xp'].sum(axis=(0,1),dtype=np.float64),[2,-.4,-.3],rtol=1e-5,atol=1e-5)
    assert diag['xp']['fallback_pairs'] == 1
    assert all(not np.any(arrays['force/'+name]) for name in ('xn','yp','yn'))


def test_full_and_metadata_only_exact_reconstruction(tmp_path):
    cfg=small_config(tmp_path/'full')
    full=collect(cfg,progress=None)[0]['path']
    metadata_cfg=deepcopy(cfg); metadata_cfg['storage']['output']=str(tmp_path/'metadata')
    for spec in metadata_cfg['modalities'].values(): spec['enabled']=False
    metadata=collect(metadata_cfg,progress=None)[0]['path']
    with EpisodeReader(full) as a,EpisodeReader(metadata) as b,FrameResolver(a) as ra,FrameResolver(b) as rb:
        assert a.length == b.length == 7
        assert a.modality_names() and not b.modality_names()
        for index in range(a.length):
            fa,fb=a.frame(index),b.frame(index)
            for key in ('state','qacc','qacc_warmstart','bodies','contacts'):
                np.testing.assert_array_equal(fa[key],fb[key])
            recorded,source_a,_=ra.resolve(index)
            rebuilt,source_b,_=rb.resolve(index)
            assert all(value == 'recorded' for value in source_a.values())
            assert all(value == 'reconstructed' for value in source_b.values())
            for name in recorded:
                np.testing.assert_array_equal(recorded[name],rebuilt[name],err_msg=f'{index}/{name}')
    derived=reconstruct(metadata,indices=[0,3,6])
    with h5py.File(derived) as file:
        assert file.attrs['completed']
        assert len(file['frames']) == 3


def test_independent_sampling_and_resolution_override(tmp_path):
    cfg=small_config(tmp_path)
    cfg['modalities']['rgb']['every']=2; cfg['modalities']['depth']['enabled']=False
    result=collect(cfg,progress=None)[0]
    with EpisodeReader(result['path']) as reader,FrameResolver(reader) as resolver:
        assert reader.modality(1,'overhead/rgb') is None
        arrays,sources,_=resolver.resolve(1,{'rgb','depth'})
        assert sources['overhead/rgb'] == sources['overhead/depth'] == 'reconstructed'
        altered=deepcopy(reader.cfg); altered['cameras']['overhead']['width']=96
        with FrameResolver(reader,altered) as changed:
            values,provenance,_=changed.resolve(0,{'rgb'})
            assert values['overhead/rgb'].shape == (64,96,3)
            assert provenance['overhead/rgb'] == 'reconstructed'


def test_dynamic_properties_random_access(tmp_path):
    cfg=small_config(tmp_path)
    spec=load_scene(cfg,np.random.default_rng(0)); model=spec.compile(); data=mujoco.MjData(model)
    path=tmp_path/'dynamic.h5'
    with RecordSession(path,cfg,spec,model,0) as session:
        session.record(data,'STOP')
        model.geom_rgba[model.geom('t_0').id]=[1,0,0,1]
        model.pair_friction[0,:2]=.12
        session.record(data,'STOP',terminal=True)
        session.finish('external')
    with EpisodeReader(path) as reader,FrameResolver(reader) as resolver:
        original=reader.modality(0,'overhead/rgb')
        expected=reader.modality(1,'overhead/rgb')
        # 暂时使相机兼容判断为假，强制执行重建路径，但保持相机参数不变。
        resolver.camera_compatible=False
        later,_,_=resolver.resolve(1,{'rgb'})
        earlier,_,_=resolver.resolve(0,{'rgb'})
        np.testing.assert_array_equal(later['overhead/rgb'],expected)
        np.testing.assert_array_equal(earlier['overhead/rgb'],original)


def test_partial_and_missing_asset(tmp_path):
    cfg=small_config(tmp_path)
    spec=load_scene(cfg,np.random.default_rng(0)); model=spec.compile(); data=mujoco.MjData(model)
    with pytest.raises(RuntimeError):
        with RecordSession(tmp_path/'partial.h5',cfg,spec,model,0) as session:
            session.record(data,'STOP')
            raise RuntimeError('intentional interruption')
    with EpisodeReader(tmp_path/'partial.partial.h5') as reader:
        assert reader.length == 1
        assert not reader.file.attrs['completed']
    isolated=tmp_path/'isolated'; isolated.mkdir()
    shutil.copyfile(tmp_path/'partial.partial.h5',isolated/'sample.h5')
    # 统一格式内嵌资产可独立移动；移除内嵌资产后仍应报告缺失。
    with EpisodeReader(isolated/'sample.h5') as reader:
        assert reader.length == 1
    with h5py.File(isolated/'sample.h5','r+') as file:
        del file['assets']
    with pytest.raises(FileNotFoundError,match='缺失场景'):
        EpisodeReader(isolated/'sample.h5')


def test_external_plugins(tmp_path):
    cfg=small_config(tmp_path)
    cfg['scene']['provider']='scripts.external_example:scene_factory'
    cfg['controller'].update(mode='plugin',plugin='scripts.external_example:controller_factory')
    result=collect(cfg,progress=None)[0]
    with EpisodeReader(result['path']) as reader:
        assert reader.description['task']['external_example']
        assert reader.frame(0)['action'] == 'W'
