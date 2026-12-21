"""验证在线采集、补齐重建与导出共用格式、编码、资产和读取契约。

模块: tests/test_unified_episode.py
依赖: pytest, numpy, h5py, config, data, src, vis, 标准库
读取配置: 采集配置及 storage.numeric_export
对外接口: —
"""

from copy import deepcopy
import json
from pathlib import Path
import shutil

import h5py
import numpy as np
import pytest

from config import load_config,merge_config
from data import EpisodeReader,ArrayArchiveReader
from src.recording import collect
from src.reconstruction import reconstruct,FrameResolver
from vis import export_episode


def test_online_reconstruct_and_export_have_identical_layout_and_array_packets(tmp_path):
    cfg=load_config(overrides={'simulation':{'duration_s':.3},'controller':{'mode':'random','goal_resample_s':.1},
        'storage':{'output':str(tmp_path/'online')},'cameras':{'overhead':{'width':64,'height':48},
        'tilted':{'width':48,'height':32,'position':[.4,-.5,1.2]}},
        'modalities':{'table_force':{'resolution':[16,16]},'cube_force':{'resolution':[8,8]}}})
    full=Path(collect(cfg,progress=None)[0]['path'])
    cfg['storage']['output']=str(tmp_path/'metadata')
    for setting in cfg['modalities'].values():
        setting['enabled']=False
    metadata=Path(collect(cfg,progress=None)[0]['path'])
    derived=reconstruct(metadata)
    exported=export_episode(metadata,tmp_path/'export',video=False)/'arrays.h5'
    repeated=export_episode(full,tmp_path/'repeat',video=False)/'arrays.h5'
    with ArrayArchiveReader(full) as a,ArrayArchiveReader(derived) as b,ArrayArchiveReader(exported) as c,ArrayArchiveReader(repeated) as d:
        assert a.indices == b.indices == c.indices == d.indices == list(range(10))
        for other in (b,c,d):
            assert set(other.file) == set(a.file) == {'frames','baselines','description','assets'}
            assert other.file.attrs['schema_version'] == a.file.attrs['schema_version'] == 2
            assert other.file.attrs['array_archive_version'] == a.file.attrs['array_archive_version'] == 3
            assert other.settings == a.settings
            assert other.description == a.description
        for index in a.indices:
            names=a.array_names(index)
            for other in (b,c,d):
                assert other.array_names(index) == names
                for name in names:
                    np.testing.assert_array_equal(a.array(index,name),other.array(index,name),err_msg=f'{index}/{name}')
                    # 相同场景与参数最终编码载荷也相同，无重编码累积损失。
                    path=f'frames/{index:08d}/arrays/{name}'
                    np.testing.assert_array_equal(a.file[path][:],other.file[path][:],err_msg=path)
                for name in ('state','qacc','qacc_warmstart','bodies','contacts'):
                    assert a.physics(index,name).tobytes() == other.physics(index,name).tobytes()
                assert a.metadata(index)['flow_pair'] == other.metadata(index)['flow_pair']
                assert a.metadata(index)['event'] == other.metadata(index)['event']
        assert not a.array(9,'overhead/flow_valid').any()


def test_archive_version_is_metadata_and_layout_still_guards_model_restore(tmp_path):
    cfg=load_config(overrides={'simulation':{'duration_s':.034},'controller':{'mode':'random'},
                              'storage':{'output':str(tmp_path)}})
    for setting in cfg['modalities'].values():
        setting['enabled']=False
    path=collect(cfg,progress=None)[0]['path']
    with h5py.File(path,'r+') as file:
        file.attrs['mujoco_version']='4.0.0'
    with EpisodeReader(path) as reader:
        assert reader.mujoco_version=='4.0.0'
        assert reader.frame(0)['time']==0.
        assert reader.model().nq==reader.file.attrs['nq']
    with h5py.File(path,'r+') as file:
        layout=json.loads(file.attrs['state_layout'])
        layout[0]['size']+=1
        file.attrs['state_layout']=json.dumps(layout)
    with EpisodeReader(path) as reader:
        assert reader.frame(0)['time']==0.
        with pytest.raises(ValueError,match='积分状态布局'):
            reader.model()


def test_embedded_assets_sparse_source_indices_and_flow_sampling_survive_moving_file(tmp_path):
    cfg=load_config(overrides={'simulation':{'duration_s':.2},'controller':{'mode':'random'},
        'storage':{'output':str(tmp_path/'original')},'cameras':{'overhead':{'width':48,'height':48}},
        'modalities':{'flow':{'every':2},'depth':{'every':2},'seg':{'every':2},
                      'cube_force':{'enabled':False},'table_force':{'enabled':False}}})
    source=collect(cfg,progress=None)[0]['path']
    isolated=tmp_path/'isolated';isolated.mkdir()
    moved=isolated/'standalone.h5';shutil.copyfile(source,moved)
    with EpisodeReader(moved) as reader:
        assert reader.length == 7 and reader.model().nbody > 0
        assert reader.modality(1,'overhead/flow') is None
        assert reader.modality(2,'overhead/flow') is not None
        assert not reader.modality(6,'overhead/flow_valid').any()
    export=export_episode(moved,tmp_path/'sparse',indices=[0,3,6],video=False)/'arrays.h5'
    with EpisodeReader(export) as reader,FrameResolver(reader) as resolver,ArrayArchiveReader(export) as arrays:
        assert reader.source_indices == arrays.indices == [0,3,6]
        assert reader.length == 3
        assert reader.frame(1)['source_index'] == 3
        assert arrays.metadata(3)['flow_pair']['from_index'] == 3
        values,_,_=resolver.resolve(1,{'flow','depth','seg_semantic'})
        np.testing.assert_array_equal(values['overhead/flow'],arrays.array(3,'overhead/flow'))


def test_schema1_legacy_episode_remains_readable_and_converts_to_unified_format(tmp_path):
    cfg=load_config(overrides={'simulation':{'duration_s':.1},'controller':{'mode':'random'},
        'storage':{'output':str(tmp_path)},'cameras':{'overhead':{'width':32,'height':32}},
        'modalities':{'flow':{'enabled':False},'cube_force':{'enabled':False},'table_force':{'enabled':False}}})
    source=collect(cfg,progress=None)[0]['path'];legacy=tmp_path/'legacy.h5'
    with EpisodeReader(source) as reader,h5py.File(legacy,'x') as file:
        file.attrs.update({key:value for key,value in reader.file.attrs.items() if key not in
                           ('array_archive_version','settings','original_array_bytes')})
        file.attrs['schema_version']=1
        file.create_group('frames');file.create_group('modalities')
        frames=[reader.frame(i) for i in range(reader.length)]
        for key in ('time','state','qacc','qacc_warmstart','bodies','terminal'):
            file.create_dataset('frames/'+key,data=np.stack([frame[key] for frame in frames]))
        for key in ('action','patch','event','diagnostics','calibration'):
            values=[frame[key] if key == 'action' else json.dumps(frame[key]) for frame in frames]
            file.create_dataset('frames/'+key,data=values,dtype=h5py.string_dtype('utf-8'))
        file.create_dataset('contacts',data=np.concatenate([frame['contacts'] for frame in frames]))
        file.create_dataset('contact_offsets',data=np.r_[0,np.cumsum([len(frame['contacts']) for frame in frames])])
        for name in reader.modality_names():
            file.create_dataset('modalities/'+name+'/values',data=np.stack([reader.modality(i,name) for i in range(reader.length)]))
            file.create_dataset('modalities/'+name+'/frame_index',data=np.arange(reader.length))
    with EpisodeReader(legacy) as reader:
        assert not reader.compact and reader.length == 4
        np.testing.assert_array_equal(reader.frame(0)['state'],frames[0]['state'])
    converted=export_episode(legacy,tmp_path/'converted',video=False)/'arrays.h5'
    rebuilt=reconstruct(legacy,tmp_path/'rebuilt.h5')
    for path in (converted,rebuilt):
        with EpisodeReader(path) as reader,ArrayArchiveReader(path) as archive:
            assert reader.compact and archive.file.attrs['array_archive_version'] == 3
            assert reader.model().nbody > 0 and reader.length == 4
            for index,frame in enumerate(frames):
                np.testing.assert_array_equal(reader.frame(index)['state'],frame['state'])


def test_camera_precision_overrides_survive_independent_reconstruction_and_reuse_cache(tmp_path,monkeypatch):
    cfg=load_config(overrides={'simulation':{'duration_s':.1},'storage':{'output':str(tmp_path)},
        'cameras':{'overhead':{'width':32,'height':32}}})
    for setting in cfg['modalities'].values():
        setting['enabled']=False
    source=collect(cfg,progress=None)[0]['path']
    updated=merge_config(cfg,{'cameras':{'overhead':{'width':96,'height':80,'position':[.2,-.3,1.1],'fovy':42}},
        'storage':{'numeric_export':{'rgb_bits':8,'depth_step_m':1e-5,'flow_step_px':1/128}}})
    calls=[];geometry=FrameResolver.geometry

    def count_geometry(self,index):
        calls.append(index)
        return geometry(self,index)

    monkeypatch.setattr(FrameResolver,'geometry',count_geometry)
    derived=reconstruct(source,cfg=updated,names=['depth','flow'])
    assert calls == [0,1,2,3]  # 每个几何快照只生成一次，配对元数据不再触发重复渲染。
    with EpisodeReader(source) as reader,FrameResolver(reader,updated) as expected:
        arrays,_,_=expected.resolve(1,{'rgb','depth','flow'})
        raw=expected.geometry(1)['arrays']['overhead/depth']
        finite=np.isfinite(raw)
        assert np.max(np.abs(raw[finite]-arrays['overhead/depth'][finite])) < 5.1e-6
        with EpisodeReader(derived) as standalone,FrameResolver(standalone) as actual:
            values,origins,_=actual.resolve(1,{'rgb','depth','flow'})
            assert standalone.cfg['storage']['numeric_export']['depth_step_m'] == 1e-5
            assert origins['overhead/rgb'] == 'reconstructed'
            for name,value in arrays.items():
                np.testing.assert_array_equal(value,values[name],err_msg=name)
            np.testing.assert_array_equal(expected.geometry(1)['arrays']['overhead/depth'],
                                          actual.geometry(1)['arrays']['overhead/depth'])
        with FrameResolver(reader,updated,derived_paths=[derived]) as cached:
            def fail_geometry(index):
                raise AssertionError('相机覆盖下的匹配光流缓存应直接复用')
            monkeypatch.setattr(cached,'geometry',fail_geometry)
            values,origins,_=cached.resolve(1,{'depth','flow'})
            assert all(value == 'cached' for value in origins.values())
            for name,value in values.items():
                np.testing.assert_array_equal(value,arrays[name],err_msg=name)
