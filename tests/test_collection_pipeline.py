"""验证联合渲染、固定编码、跨回合收尾和各模态独立采集的统一契约。

模块: tests/test_collection_pipeline.py
依赖: pytest, numpy, mujoco, h5py, config, data, src, vis, 标准库
读取配置: storage、modalities 和测试场景配置
对外接口: —
"""

from copy import deepcopy
from pathlib import Path
import json
import struct
import threading

import mujoco
import numpy as np
import pytest

from config import load_config,load_export_config
from data import EpisodeReader,ArrayArchiveReader,EpisodeWriter
from data.array_codec import encode_array,decode_array
from src.recording import collect,RecordSession
from src.reconstruction import reconstruct,FrameResolver
from src.scene import load_scene
from src.sensors import CameraRenderer,CameraSuite
from vis import export_episode


@pytest.mark.parametrize('hidden',[False,True])
@pytest.mark.parametrize('orthographic',[False,True])
def test_joint_renderer_matches_native_rgb_depth_seg_and_restores_flags(hidden,orthographic,monkeypatch):
    cfg=load_config(overrides={'scene':{'hide_target':hidden},
        'cameras':{'overhead':{'width':65,'height':49,'position':[.35,-.45,1.2]}}})
    spec=load_scene(cfg,np.random.default_rng(2));model=spec.compile();data=mujoco.MjData(model)
    model.cam_projection[:]=int(orthographic)
    mujoco.mj_forward(model,data)
    original=mujoco.mjr_render;calls=[]
    def draw(*args):
        calls.append(1);return original(*args)
    monkeypatch.setattr(mujoco,'mjr_render',draw)
    native=mujoco.Renderer(model,height=49,width=65)
    own=CameraRenderer(model,height=49,width=65)
    try:
        native.update_scene(data,camera='overhead')
        expected_rgb=native.render()
        native.enable_depth_rendering();expected_depth=native.render()
        native.enable_segmentation_rendering();expected_seg=native.render()
        assert len(calls) == 3
        calls.clear();own.update_scene(data,camera='overhead')
        flags=own.scene.flags.copy()
        actual_rgb=own.render();actual_depth,actual_seg=own.render_depth_segmentation()
        assert len(calls) == 2
        for actual,expected in ((actual_rgb,expected_rgb),(actual_depth,expected_depth),(actual_seg,expected_seg)):
            assert actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()
        np.testing.assert_array_equal(own.scene.flags,flags)
        np.testing.assert_array_equal(own.render(),expected_rgb)
    finally:
        own.close();native.close()
    own.close()


@pytest.mark.parametrize('mode',['dense','coo','runs'])
def test_fixed_encoder_compresses_once_and_decodes_all_representations(mode,monkeypatch):
    import data.array_codec as codec
    rng=np.random.default_rng(3);values=np.zeros((33,27,2),np.float32)
    values[3:16,5:9]=rng.normal(size=(13,4,2));values[0,0]=np.nan
    calls=[];compress=codec.zlib.compress
    def pack(*args):
        calls.append(1);return compress(*args)
    monkeypatch.setattr(codec.zlib,'compress',pack)
    packet=encode_array(values,step=1/64,encoding=mode)
    assert len(calls) == 1
    size=struct.unpack('<I',packet[4:8])[0]
    assert json.loads(packet[12:12+size])['mode'] == mode
    actual=decode_array(packet)
    np.testing.assert_array_equal(np.isnan(actual),np.isnan(values))
    assert np.nanmax(np.abs(actual-values)) <= 1/128


@pytest.mark.parametrize('field',['depth_encoding','flow_encoding'])
def test_configuration_rejects_automatic_candidate_scanning(field):
    with pytest.raises(ValueError,match='固定编码'):
        load_config(overrides={'storage':{'numeric_export':{field:'auto'}}})


def test_legacy_configuration_accepts_explicit_new_storage_options_without_mutation():
    recorded=load_config()
    recorded['storage'].pop('overlap_episodes')
    recorded['storage']['numeric_export'].pop('depth_encoding')
    recorded['storage']['numeric_export'].pop('flow_encoding')
    before=deepcopy(recorded)
    actual=load_export_config(recorded,{'storage':{'overlap_episodes':False,
        'numeric_export':{'flow_encoding':'coo'}}})
    assert actual['storage']['overlap_episodes'] is False
    assert actual['storage']['numeric_export']['depth_encoding'] == load_config()['storage']['numeric_export']['depth_encoding']
    assert actual['storage']['numeric_export']['flow_encoding'] == 'coo'
    assert recorded == before


@pytest.mark.parametrize('write_mode',['episode','stream'])
@pytest.mark.parametrize('modality',['rgb','depth','seg_semantic','seg_instance','flow','cube_force','table_force'])
def test_each_modality_alone_preserves_sampling_and_matches_reconstruction_export(tmp_path,write_mode,modality,monkeypatch):
    cfg=load_config(overrides={'simulation':{'seed':2,'duration_s':.1},'controller':{'mode':'random'},
        'storage':{'output':str(tmp_path/'source'),'write_mode':write_mode},'scene':{'hide_target':True},
        'cameras':{'overhead':{'width':48,'height':48}},
        'modalities':{'table_force':{'resolution':[16,16]},'cube_force':{'resolution':[8,8]}}})
    for setting in cfg['modalities'].values():
        setting.update(enabled=False,every=2)
    key='seg' if modality.startswith('seg_') else modality
    cfg['modalities'][key]['enabled']=True
    if key == 'seg':
        cfg['modalities'][key].update(semantic=modality == 'seg_semantic',instance=modality == 'seg_instance')
    expected={'rgb':{'overhead/rgb'},'depth':{'overhead/depth','overhead/depth_valid'},
        'seg_semantic':{'overhead/seg_class'},'seg_instance':{'overhead/seg_instance'},
        'flow':{'overhead/flow','overhead/flow_valid','overhead/flow_visible'},
        'cube_force':{'force/xp','force/xn','force/yp','force/yn'},'table_force':{'force/table'}}[modality]
    calls=[];draw=mujoco.mjr_render
    def render(*args):
        calls.append(1);return draw(*args)
    monkeypatch.setattr(mujoco,'mjr_render',render)
    path=Path(collect(cfg,progress=None)[0]['path'])
    assert len(calls) == {'rgb':2,'depth':3,'seg_semantic':2,'seg_instance':2,'flow':4,'cube_force':0,'table_force':0}[modality]
    with EpisodeReader(path) as reader:
        assert set(reader.modality_names()) == expected
        for index in range(4):
            assert 'goal' in reader.frame(index)['event']
            for name in expected:
                value=reader.modality(index,name)
                assert (value is not None) == (index in (0,2))
    derived=reconstruct(path,names=[modality],indices=[0,2])
    exported=export_episode(path,tmp_path/'export',indices=[0,2],video=False,modalities=[modality])/'arrays.h5'
    with ArrayArchiveReader(path) as source:
        for target in (derived,exported):
            with ArrayArchiveReader(target) as actual:
                assert actual.indices == [0,2]
                for index in actual.indices:
                    assert set(actual.array_names(index)) == expected
                    for name in expected:
                        np.testing.assert_array_equal(actual.array(index,name),source.array(index,name))
                        packet=f'frames/{index:08d}/arrays/{name}'
                        np.testing.assert_array_equal(actual.file[packet][:],source.file[packet][:])


def test_cross_episode_overlap_is_bounded_keeps_gl_on_main_and_matches_serial(tmp_path,monkeypatch):
    cfg=load_config(overrides={'simulation':{'episodes':3,'duration_s':.1},'controller':{'mode':'random'},
        'storage':{'output':str(tmp_path/'overlap'),'overlap_episodes':True},
        'cameras':{'overhead':{'width':32,'height':32}},
        'modalities':{'table_force':{'resolution':[16,16]},'cube_force':{'resolution':[8,8]}}})
    started=[threading.Event(),threading.Event()];release=[threading.Event(),threading.Event()]
    finish=EpisodeWriter.finish;record=RecordSession.record;draw=mujoco.mjr_render
    main=threading.get_ident();owners=[]
    def writer_finish(self,*args,**kwargs):
        seed=self.archive.attributes['seed'];owners.append(threading.get_ident())
        if seed < 2:
            started[seed].set()
            assert release[seed].wait(5),'下一回合未在上一回合编码期间开始'
        return finish(self,*args,**kwargs)
    def recording(self,*args,**kwargs):
        seed=self.writer.archive.attributes['seed']
        if seed > 0 and self.writer.count == 0:
            assert started[seed-1].wait(5)
            release[seed-1].set()
        return record(self,*args,**kwargs)
    def render(*args):
        assert threading.get_ident() == main
        return draw(*args)
    monkeypatch.setattr(EpisodeWriter,'finish',writer_finish)
    monkeypatch.setattr(RecordSession,'record',recording)
    monkeypatch.setattr(mujoco,'mjr_render',render)
    parallel=collect(cfg,progress=None)
    assert len(set(owners)) == 1 and owners[0] != main
    monkeypatch.setattr(EpisodeWriter,'finish',finish)
    monkeypatch.setattr(RecordSession,'record',record)
    cfg['storage'].update(output=str(tmp_path/'serial'),overlap_episodes=False)
    serial=collect(cfg,progress=None)
    for first,second in zip(parallel,serial):
        with ArrayArchiveReader(first['path']) as a,ArrayArchiveReader(second['path']) as b:
            assert a.file.attrs['completed'] and b.file.attrs['completed']
            for index in a.indices:
                for name in a.array_names(index):
                    np.testing.assert_array_equal(a.array(index,name),b.array(index,name))
                for name in ('state','qacc','qacc_warmstart','bodies','contacts'):
                    assert a.physics(index,name).tobytes() == b.physics(index,name).tobytes()


def test_background_failure_is_propagated_and_unfinished_file_not_published(tmp_path,monkeypatch):
    cfg=load_config(overrides={'simulation':{'episodes':2,'duration_s':.1},'storage':{'output':str(tmp_path)},
        'cameras':{'overhead':{'width':16,'height':16}},
        'modalities':{name:{'enabled':False} for name in ('rgb','depth','flow','seg','cube_force','table_force')}})
    def fail(*args,**kwargs):
        raise RuntimeError('test background failure')
    monkeypatch.setattr(EpisodeWriter,'finish',fail)
    with pytest.raises(RuntimeError,match='test background failure'):
        collect(cfg,progress=None)
    assert not any(thread.name.startswith('episode-save') for thread in threading.enumerate())
    assert not [path for path in tmp_path.glob('*.h5') if '.partial.' not in path.name]


def test_stream_multi_episode_keeps_writing_on_main_thread(tmp_path,monkeypatch):
    cfg=load_config(overrides={'simulation':{'episodes':2,'duration_s':.1},
        'storage':{'output':str(tmp_path),'write_mode':'stream','overlap_episodes':True},
        'modalities':{name:{'enabled':False} for name in ('rgb','depth','flow','seg','cube_force','table_force')}})
    main=threading.get_ident();finish=EpisodeWriter.finish;owners=[]
    def synchronous_finish(self,*args,**kwargs):
        owners.append(threading.get_ident())
        return finish(self,*args,**kwargs)
    monkeypatch.setattr(EpisodeWriter,'finish',synchronous_finish)
    results=collect(cfg,progress=None)
    assert owners == [main,main]
    for item in results:
        with EpisodeReader(item['path']) as reader:
            assert reader.length == 4 and reader.file.attrs['completed']


@pytest.mark.parametrize('depth_mode,flow_mode',[('dense','runs'),('coo','dense'),('runs','coo')])
def test_explicit_encodings_match_online_metadata_reconstruction_and_export(tmp_path,depth_mode,flow_mode):
    cfg=load_config(overrides={'simulation':{'duration_s':.1},'controller':{'mode':'random'},
        'storage':{'output':str(tmp_path/'online'),'numeric_export':{
            'depth_encoding':depth_mode,'flow_encoding':flow_mode}},
        'cameras':{'overhead':{'width':32,'height':32}},
        'modalities':{name:{'enabled':False} for name in ('rgb','seg','cube_force','table_force')}})
    online=collect(cfg,progress=None)[0]['path']
    cfg['storage']['output']=str(tmp_path/'metadata')
    cfg['modalities']['depth']['enabled']=False;cfg['modalities']['flow']['enabled']=False
    metadata=collect(cfg,progress=None)[0]['path']
    rebuilt=reconstruct(metadata,names=['depth','flow'])
    exported=export_episode(online,tmp_path/'export',video=False,modalities=['depth','flow'])/'arrays.h5'
    with ArrayArchiveReader(online) as source:
        for path in (rebuilt,exported):
            with ArrayArchiveReader(path) as actual:
                assert actual.settings == source.settings
                for index in source.indices:
                    assert actual.array_names(index) == source.array_names(index)
                    for name in source.array_names(index):
                        key=f'frames/{index:08d}/arrays/{name}'
                        packet=source.file[key][:].tobytes()
                        np.testing.assert_array_equal(actual.file[key][:],source.file[key][:])
                        np.testing.assert_array_equal(actual.array(index,name),source.array(index,name))
                        if name.endswith(('/depth','/flow')):
                            size=struct.unpack('<I',packet[4:8])[0]
                            expected=depth_mode if name.endswith('/depth') else flow_mode
                            assert json.loads(packet[12:12+size])['mode'] == expected


@pytest.mark.parametrize('legacy_settings',[False,True])
def test_encoding_only_changes_reuse_same_precision_cache_and_write_requested_mode(tmp_path,monkeypatch,legacy_settings):
    import h5py
    cfg=load_config(overrides={'simulation':{'duration_s':.1},'controller':{'mode':'random'},
        'storage':{'output':str(tmp_path/'source'),'numeric_export':{'flow_encoding':'coo'}},
        'cameras':{'overhead':{'width':32,'height':32}},
        'modalities':{name:{'enabled':False} for name in ('rgb','depth','flow','seg','cube_force','table_force')}})
    source=collect(cfg,progress=None)[0]['path']
    cached=reconstruct(source,names=['flow'],indices=[0])
    if legacy_settings:
        with h5py.File(cached,'r+') as file:
            settings=json.loads(file.attrs['settings'])
            settings.pop('depth_encoding');settings.pop('flow_encoding')
            file.attrs['settings']=json.dumps(settings)
    def unexpected_render(*args,**kwargs):
        raise AssertionError('仅改变编码方式不应重渲染已有的同精度缓存')
    monkeypatch.setattr(CameraSuite,'render',unexpected_render)
    cfg['storage']['numeric_export']['flow_encoding']='runs'
    with EpisodeReader(source) as reader,FrameResolver(reader,cfg,derived_paths=[cached]) as resolver:
        arrays,sources,_=resolver.resolve(0,{'flow'})
        assert sources and set(sources.values()) == {'cached'}
    destination=export_episode(source,tmp_path/'export',indices=[0],video=False,modalities=['flow'],
                               cfg=cfg,derived_paths=[cached])/'arrays.h5'
    with ArrayArchiveReader(destination) as actual:
        np.testing.assert_array_equal(actual.array(0,'overhead/flow'),arrays['overhead/flow'])
        packet=actual.file['frames/00000000/arrays/overhead/flow'][:].tobytes()
        size=struct.unpack('<I',packet[4:8])[0]
        assert json.loads(packet[12:12+size])['mode'] == 'runs'


def test_metadata_export_uses_one_resolver_for_all_formats_without_repeated_geometry(tmp_path,monkeypatch):
    cfg=load_config(overrides={'simulation':{'duration_s':.1},'controller':{'mode':'random'},
        'storage':{'output':str(tmp_path/'online')},'cameras':{'overhead':{'width':48,'height':48}},
        'modalities':{'cube_force':{'enabled':False},'table_force':{'enabled':False}}})
    source=collect(cfg,progress=None)[0]['path']
    cfg['storage']['output']=str(tmp_path/'metadata')
    for setting in cfg['modalities'].values():
        setting['enabled']=False
    metadata=collect(cfg,progress=None)[0]['path']
    calls=[];draw=mujoco.mjr_render
    def render(*args):
        calls.append(1);return draw(*args)
    monkeypatch.setattr(mujoco,'mjr_render',render)
    target=export_episode(metadata,tmp_path/'export',video=False,array_format='both',
        modalities=['rgb','depth','seg_semantic','seg_instance','flow'])
    assert len(calls) == 2*4+1  # RGB + 联合几何每帧各一次，加共享基准。
    with ArrayArchiveReader(source) as original,ArrayArchiveReader(target/'arrays.h5') as compact:
        for index in original.indices:
            for name in original.array_names(index):
                expected=original.array(index,name)
                np.testing.assert_array_equal(compact.array(index,name),expected)
                np.testing.assert_array_equal(np.load(target/f'{index:08d}'/(name.replace('/','_')+'.npy'),
                    allow_pickle=False),expected)
            assert compact.metadata(index)['flow_pair'] == original.metadata(index)['flow_pair']
