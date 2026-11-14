"""验证免解码归档、一次量化、有界编码及独立回合进程的完整数据契约。

模块: tests/test_pipeline_completion.py
依赖: pytest, numpy, h5py, config, data, src, vis, 标准库
读取配置: 测试用显式采集/编码/并行参数
对外接口: —
"""

from copy import deepcopy
import json
from pathlib import Path
import shutil

import h5py
import mujoco
import numpy as np
import pytest

from config import load_config,load_export_config
from data import EpisodeReader,ArrayArchiveReader,ArrayArchiveWriter
from data.array_archive import DeferredValues,StoredArray
from data.array_codec import PreparedArray,prepare_array,encode_array,inspect_packet
from src.recording import collect
from src.reconstruction import FrameResolver,reconstruct
from src.scene import SurfaceSpec
from src.sensors import ForceEstimator
from src.execution import episode_map
from vis import export_episode,export_dataset


@pytest.fixture(scope='module')
def sources(tmp_path_factory):
    root=tmp_path_factory.mktemp('completion-source')
    cfg=load_config(overrides={'simulation':{'duration_s':.1},'controller':{'mode':'random'},
        'storage':{'output':str(root/'full')},'cameras':{'overhead':{'width':32,'height':24}},
        'modalities':{'cube_force':{'resolution':[8,8]},'table_force':{'resolution':[16,16]}}})
    full=Path(collect(cfg,progress=None)[0]['path'])
    cfg['storage']['output']=str(root/'metadata')
    for value in cfg['modalities'].values():
        value['enabled']=False
    metadata=Path(collect(cfg,progress=None)[0]['path'])
    return full,metadata


def assert_archives_equal(first,second):
    with ArrayArchiveReader(first) as a,ArrayArchiveReader(second) as b:
        assert a.indices == b.indices
        names_a=[];names_b=[];a.file.visit(names_a.append);b.file.visit(names_b.append)
        assert names_a == names_b
        for i in a.indices:
            assert a.array_names(i) == b.array_names(i)
            for name in a.array_names(i):
                np.testing.assert_array_equal(a.array(i,name),b.array(i,name))
                key=f'frames/{i:08d}/arrays/{name}'
                np.testing.assert_array_equal(a.file[key][:],b.file[key][:])
            for name in ('state','qacc','qacc_warmstart','bodies','contacts'):
                assert a.physics(i,name).tobytes() == b.physics(i,name).tobytes()
            for key in ('time','action','terminal','event','calibration','force_diagnostics','flow_pair'):
                assert a.metadata(i)[key] == b.metadata(i)[key]


def test_stored_archive_and_fixed_numeric_export_need_no_decode_or_model(sources,tmp_path,monkeypatch):
    import data.array_archive as archive
    def forbidden(*args,**kwargs):
        raise AssertionError('同设置归档不应解码、编码或创建仿真资源')
    with monkeypatch.context() as patch:
        patch.setattr(archive,'decode_array',forbidden)
        patch.setattr(archive,'encode_array',forbidden)
        patch.setattr(EpisodeReader,'model',forbidden)
        target=reconstruct(sources[0],tmp_path/'reconstructed.h5')
        exported=export_episode(sources[0],tmp_path/'numeric',video=False,
            cfg={'export':{'depth_display':{'mode':'fixed'}}})/'arrays.h5'
    assert_archives_equal(sources[0],target)
    assert_archives_equal(sources[0],exported)


def test_auto_range_only_decodes_first_depth_and_mask(sources,tmp_path,monkeypatch):
    calls=[];decode=StoredArray.decode
    def counted(self):
        calls.append((self.category,self.name));return decode(self)
    def forbidden(*args,**kwargs):
        raise AssertionError('已有数值导出不应创建模型')
    monkeypatch.setattr(StoredArray,'decode',counted)
    monkeypatch.setattr(EpisodeReader,'model',forbidden)
    export_episode(sources[0],tmp_path/'auto',video=False)
    assert sorted(calls) == [('arrays','overhead/depth'),('arrays','overhead/depth_valid')]


def test_explicit_lazy_preview_does_not_load_physics_and_default_reader_stays_eager(sources,monkeypatch):
    calls=[];decode=StoredArray.decode
    def counted(self):
        calls.append((self.category,self.name));return decode(self)
    monkeypatch.setattr(StoredArray,'decode',counted)
    with EpisodeReader(sources[0]) as reader,FrameResolver(reader) as resolver:
        eager=reader.frame(0)
        assert type(eager) is dict and eager['state'].flags.writeable
        arrays,_,_=resolver.resolve(0,{'rgb'},lazy=True)
        assert resolver._model is None and not calls
        assert 'overhead/rgb' in arrays and 'missing' not in arrays and not calls
        assert not arrays['overhead/rgb'].flags.writeable
        assert calls == [('arrays','overhead/rgb')]
        np.testing.assert_array_equal(resolver.last_frame['state'],eager['state'])
        assert calls[-1] == ('physics','state')
    calls.clear()
    with EpisodeReader(sources[0]) as reader,FrameResolver(reader) as resolver:
        resolver.resolve(0,{'rgb'})
        assert not calls  # 普通数组读取也不提前读取未使用的物理字段。
        assert type(resolver.last_frame) is dict
        assert resolver.last_frame['state'].flags.writeable


def test_cold_archive_quantizes_each_image_once_without_float_roundtrip(sources,tmp_path,monkeypatch):
    import data.array_codec as codec
    import data.array_archive as archive
    image_calls=[];baseline_calls=[];quantize=codec.quantize
    def images(*args,**kwargs):
        image_calls.append(1);return quantize(*args,**kwargs)
    def baseline(*args,**kwargs):
        baseline_calls.append(1);return quantize(*args,**kwargs)
    def forbidden(*args,**kwargs):
        raise AssertionError('紧凑归档不应还原已量化浮点值')
    with monkeypatch.context() as patch:
        patch.setattr(codec,'quantize',images)
        patch.setattr(archive,'quantize',baseline)
        patch.setattr(PreparedArray,'decode',forbidden)
        target=reconstruct(sources[1],tmp_path/'cold.h5',names=['rgb','depth','flow'])
    with ArrayArchiveReader(target) as actual:
        assert len(image_calls) == 2*len(actual.indices)
    assert len(baseline_calls) == 1


@pytest.mark.parametrize('kind',['rgb','depth','flow'])
def test_prepared_arrays_preserve_packet_bytes_without_requantization(kind,monkeypatch):
    import data.array_codec as codec
    settings=load_config()['storage']['numeric_export']
    if kind == 'rgb':
        values=np.arange(48,dtype=np.uint8).reshape(4,4,3)*5
        arguments={'rgb_bits':settings['rgb_bits']}
    else:
        values=np.linspace(-.3,1.3,32,dtype=np.float32).reshape(4,4,2) if kind == 'flow' else np.linspace(1.1,1.4,16,dtype=np.float32).reshape(4,4)
        values.reshape(-1)[0]=np.nan
        step=settings['flow_step_px'] if kind == 'flow' else settings['depth_step_m']
        arguments={'step':step}
        if kind == 'depth':
            arguments.update(baseline=np.full(values.shape,13000,np.int64),baseline_id='baseline')
    expected=encode_array(values,**arguments)
    prepared=prepare_array('top/'+kind,values,settings)
    def forbidden(*args,**kwargs):
        raise AssertionError('已准备整数码不能再次量化')
    monkeypatch.setattr(codec,'quantize',forbidden)
    assert encode_array(prepared,**arguments) == expected


def test_same_precision_transcode_uses_integer_codes(sources,tmp_path,monkeypatch):
    with EpisodeReader(sources[0]) as reader:
        cfg=load_export_config(reader.cfg,{'storage':{'numeric_export':{'flow_encoding':'dense'}}})
    def forbidden(*args,**kwargs):
        raise AssertionError('同精度换表示不应还原浮点再量化')
    with monkeypatch.context() as patch:
        patch.setattr(PreparedArray,'decode',forbidden)
        target=reconstruct(sources[0],tmp_path/'dense.h5',cfg=cfg,names=['flow'])
    with ArrayArchiveReader(sources[0]) as a,ArrayArchiveReader(target) as b:
        for i in b.indices:
            np.testing.assert_array_equal(a.array(i,'overhead/flow'),b.array(i,'overhead/flow'))
            header,_=inspect_packet(b.file[f'frames/{i:08d}/arrays/overhead/flow'][:])
            assert header['mode'] == 'dense'


def test_prepared_lossless_fallback_does_not_repeat_failed_quantization(monkeypatch):
    import data.array_codec as codec
    settings=load_config()['storage']['numeric_export'];values=np.asarray([np.inf,1.3,np.nan],np.float32)
    expected=encode_array(values,step=settings['depth_step_m'])
    prepared=prepare_array('top/depth',values,settings)
    def forbidden(*args,**kwargs):
        raise AssertionError('已确认无损回退的数组不应再次尝试量化')
    monkeypatch.setattr(codec,'quantize',forbidden)
    assert encode_array(prepared,step=settings['depth_step_m']) == expected


def test_frame_encoding_submission_is_bounded_and_not_per_array(tmp_path,monkeypatch):
    import data.array_archive as archive
    executor=archive.ThreadPoolExecutor;state={'submitted':0,'pending':0,'maximum':0}
    class TrackingExecutor(executor):
        def submit(self,*args,**kwargs):
            state['submitted']+=1;state['pending']+=1
            state['maximum']=max(state['maximum'],state['pending'])
            future=super().submit(*args,**kwargs);result=future.result
            def consume(*args,**kwargs):
                state['pending']-=1;return result(*args,**kwargs)
            future.result=consume
            return future
    monkeypatch.setattr(archive,'ThreadPoolExecutor',TrackingExecutor)
    with ArrayArchiveWriter(tmp_path/'bounded.h5',load_config()['storage']['numeric_export'],encoding_workers=4) as writer:
        for i in range(12):
            writer.write(i,{'force/a':np.zeros((16,16,3),np.float32),'top/rgb':np.zeros((16,16,3),np.uint8)},
                         {'state':np.zeros(10)},{})
    assert state['submitted'] == 12 and state['maximum'] <= 8 and state['pending'] == 0


def test_parallel_collection_has_identical_frames_and_packets(tmp_path):
    cfg=load_config(overrides={'simulation':{'duration_s':.067,'episodes':2},'controller':{'mode':'random'},
        'storage':{'output':str(tmp_path/'serial')},'cameras':{'overhead':{'width':32,'height':24}},
        'modalities':{'cube_force':{'resolution':[8,8]},'table_force':{'resolution':[16,16]}}})
    serial=collect(cfg,progress=None)
    cfg['storage'].update(output=str(tmp_path/'parallel'),episode_workers=2)
    parallel=collect(cfg,progress=None)
    assert [ep['seed'] for ep in serial] == [ep['seed'] for ep in parallel] == [0,1]
    for first,second in zip(serial,parallel):
        assert_archives_equal(first['path'],second['path'])


def test_parallel_batch_preserves_order_isolates_failure_and_adds_no_files(sources,tmp_path):
    inputs=tmp_path/'input';inputs.mkdir()
    for name in ('a','b'):
        shutil.copyfile(sources[0],inputs/(name+'.h5'))
    options={'video':False,'progress':None,'cfg':{'export':{'depth_display':{'mode':'fixed'}}}}
    serial=export_dataset(inputs,tmp_path/'serial',workers=1,**options)
    parallel=export_dataset(inputs,tmp_path/'parallel',workers=2,**options)
    assert serial['episodes'] == parallel['episodes']
    first=sorted(p.relative_to(tmp_path/'serial') for p in (tmp_path/'serial').rglob('*') if p.is_file())
    second=sorted(p.relative_to(tmp_path/'parallel') for p in (tmp_path/'parallel').rglob('*') if p.is_file())
    assert first == second
    for name in ('a','b'):
        a=tmp_path/'serial'/name/'arrays.h5';b=tmp_path/'parallel'/name/'arrays.h5'
        assert_archives_equal(a,b)
        assert abs(a.stat().st_size-b.stat().st_size) < .01*a.stat().st_size
    (inputs/'000bad.h5').write_bytes(b'invalid')
    result=export_dataset(inputs,tmp_path/'failed',workers=2,**options)
    assert result['exported'] == 2 and result['failed'] == 1 and not result['completed']
    assert result['episodes'][0]['source'] == '000bad.h5'


@pytest.mark.parametrize('value',[0,-1,True,1.5])
def test_invalid_episode_workers_are_rejected(value):
    for section in ('storage','export'):
        with pytest.raises(ValueError,match='episode_workers'):
            load_config(overrides={section:{'episode_workers':value}})


@pytest.mark.parametrize('yaw',[0,23,91])
def test_cropped_fallback_is_byte_exact_to_full_gaussian(yaw):
    model=mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><geom name="table" type="box" size=".5 .5 .02" euler="0 0 {yaw}"/></worldbody></mujoco>')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    surface=SurfaceSpec('table','table_force','table',[0,0,.02],[1,0,0],[0,1,0],[0,0,1],[1,1],[35,37])
    cfg=load_config()['force'];estimator=ForceEstimator(model,[surface],cfg)
    gid=model.geom('table').id;rotation=data.geom_xmat[gid].reshape(3,3)
    points=estimator.grids['table']@rotation.T+data.geom_xpos[gid]
    u,v=rotation@surface.u,rotation@surface.v
    records=[(np.asarray([x,y,.04])@rotation.T,np.asarray(force)) for x,y,force in
             [(.123,.111,[1.,2.,3.]),(.119,.115,[-.2,.1,1.]),(-.47,.48,[.1,.2,.3])]]
    expected=np.zeros(surface.resolution,np.float64)
    pitch=np.asarray(surface.size)/np.asarray(surface.resolution[::-1]);sigma=cfg['fallback_sigma_pixels']
    for position,force in records:
        delta=points-position
        r2=(np.einsum('...i,i->...',delta,u)/pitch[0])**2+(np.einsum('...i,i->...',delta,v)/pitch[1])**2
        kernel=np.exp(-.5*r2/sigma**2);kernel[r2 > (sigma*cfg['fallback_cutoff_sigma'])**2]=0
        expected+=kernel*np.linalg.norm(force)
    actual=estimator._fallback_weights(surface,data,points,u,v,records)
    assert actual.tobytes() == expected.tobytes()


def _save_bundle_in_worker(job):
    from data import save_bundle
    from src.scene import load_scene
    cfg,root=job
    spec=load_scene(cfg,np.random.default_rng(7))
    return save_bundle(root,spec,spec.compile())


def test_parallel_asset_publication_shares_one_valid_bundle_without_temporary_files(tmp_path):
    import hashlib
    import zipfile
    cfg=load_config()
    results=list(episode_map(_save_bundle_in_worker,[(cfg,tmp_path)]*4,2))
    keys={key for _,key in results}
    assert len(keys) == 1 and len(list((tmp_path/'assets').iterdir())) == 1
    key=keys.pop();digest=hashlib.sha256()
    with zipfile.ZipFile(tmp_path/'assets'/(key+'.zip')) as bundle:
        for name in sorted(bundle.namelist()):
            value=bundle.read(name)
            digest.update(name.encode());digest.update(b'\x00');digest.update(len(value).to_bytes(8,'little'));digest.update(value)
    assert digest.hexdigest() == key


def test_parallel_failure_propagates_and_reaps_processes():
    from multiprocessing import active_children
    before={child.pid for child in active_children()}
    with pytest.raises(ValueError):
        list(episode_map(int,['invalid','2','3'],2))
    assert {child.pid for child in active_children()} <= before


def test_storage_only_cache_changes_never_force_rendering(sources,tmp_path,monkeypatch):
    cached=reconstruct(sources[1],tmp_path/'cache.h5',names=['rgb'])
    def forbidden(*args,**kwargs):
        raise AssertionError('仅存储设置变化不能使同精度缓存重新渲染')
    with monkeypatch.context() as patch:
        patch.setattr(EpisodeReader,'model',forbidden)
        output=export_episode(sources[1],tmp_path/'export',video=False,modalities=['rgb'],derived_paths=[cached],
            cfg={'storage':{'numeric_export':{'compression_level':1,'format':'npy'}}})
    manifest=json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    assert all(set(frame['sources'].values()) == {'cached'} for frame in manifest['frames'])


def test_camera_only_reconstruction_does_not_require_force_plugin(sources):
    with EpisodeReader(sources[1]) as reader:
        reader.description['sampler_plugin']='missing_force_plugin:sample'
        with FrameResolver(reader) as resolver:
            arrays,_,_=resolver.resolve(0,{'rgb'})
            assert arrays['overhead/rgb'].shape == (24,32,3)
            assert resolver._estimator is None
