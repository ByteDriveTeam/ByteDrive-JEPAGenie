"""验证回合内存累积、结束后统一压缩写盘、异常前缀和流式兼容。

模块: tests/test_episode_buffering.py
依赖: pytest, numpy, config, data, src, 标准库
读取配置: storage.write_mode, storage.numeric_export
对外接口: —
"""

from copy import deepcopy
import json

import numpy as np
import pytest

from config import load_config
from data import EpisodeReader,ArrayArchiveReader,ArrayArchiveWriter
from src.recording import collect,RecordSession
from src.scene import load_scene
import mujoco


def test_collection_memory_and_stream_modes_have_identical_frames_and_modalities(tmp_path):
    cfg=load_config(overrides={'simulation':{'duration_s':.1},'controller':{'mode':'random'},
        'storage':{'output':str(tmp_path/'memory'),'flush_every':1},
        'cameras':{'overhead':{'width':32,'height':24}},
        'modalities':{'table_force':{'resolution':[16,16]},'cube_force':{'resolution':[8,8]},'depth':{'every':2}}})
    first=collect(cfg,progress=None)[0]
    cfg['storage'].update(write_mode='stream',output=str(tmp_path/'stream'))
    second=collect(cfg,progress=None)[0]
    with EpisodeReader(first['path']) as a,EpisodeReader(second['path']) as b:
        assert a.length == b.length == 4
        assert a.modality_names() == b.modality_names()
        for index in range(a.length):
            fa,fb=a.frame(index),b.frame(index)
            for key in fa:
                if isinstance(fa[key],np.ndarray):
                    np.testing.assert_array_equal(fa[key],fb[key])
                else:
                    assert fa[key] == fb[key]
            for name in a.modality_names():
                np.testing.assert_array_equal(a.modality(index,name),b.modality(index,name))
        assert json.loads(a.file.attrs['metrics'])['storage_build_s'] >= 0


def test_episode_has_no_hdf5_or_compression_until_finish_and_owns_frame_arrays(tmp_path,monkeypatch):
    import data.array_archive as storage
    cfg=load_config(overrides={'storage':{'output':str(tmp_path),'flush_every':1},
        'cameras':{'overhead':{'width':32,'height':24}},
        'modalities':{name:{'enabled':False} for name in ('rgb','depth','flow','seg','cube_force','table_force')}})
    spec=load_scene(cfg,np.random.default_rng(0));model=spec.compile();data=mujoco.MjData(model)
    path=tmp_path/'memory.h5';saved=[];original=storage.save_memory_hdf5
    def save(file,target):
        assert file.driver == 'core' and file.attrs['completed']
        assert not target.exists() and not path.exists()
        saved.append(file.attrs['committed_frames'])
        original(file,target)
    monkeypatch.setattr(storage,'save_memory_hdf5',save)
    with RecordSession(path,cfg,spec,model,0) as session:
        frame,_=session.record(data,'D')
        expected=frame['state'].copy()
        frame['state'][:]=12345  # 调用方复用/修改数组不应污染已提交帧。
        assert session.writer.file is None and session.writer.count == 1
        assert not path.exists() and not path.with_suffix('.partial.h5').exists()
        session.record(data,'W')
        assert not saved
        session.finish('external')
    assert saved == [2]
    with EpisodeReader(path) as reader:
        np.testing.assert_array_equal(reader.frame(0)['state'],expected)
    assert not path.with_suffix('.partial.h5').exists()


def test_compact_archive_defers_compression_and_makes_one_image_write(tmp_path,monkeypatch):
    import data.array_archive as archive
    path=tmp_path/'arrays.h5';settings=load_config()['storage']['numeric_export']
    calls=[];save_calls=[];original_encode=archive.encode_array;original_save=archive.save_memory_hdf5
    def encode(*args,**kwargs):
        calls.append(1);return original_encode(*args,**kwargs)
    def save(file,target):
        assert file.driver == 'core' and not target.exists()
        save_calls.append(1);original_save(file,target)
    monkeypatch.setattr(archive,'encode_array',encode)
    monkeypatch.setattr(archive,'save_memory_hdf5',save)
    image=np.full((8,8,3),100,np.uint8);state=np.array([1.,2.]);meta={'event':{'goal':[1,2]}}
    baseline=np.full((8,8),1.3,np.float32)
    with ArrayArchiveWriter(path,settings) as writer:
        for i in (0,10):
            writer.write(i,{'top/rgb':image,'top/depth':baseline},{'state':state},meta,{'top/depth':baseline})
        assert writer.file is None and not path.exists() and not writer.partial.exists()
        assert not calls and not save_calls and len(writer._raw_baselines) == 1
        image[:]=0;state[:]=99;meta['event']['goal'][0]=99;baseline[:]=0
    assert calls and save_calls == [1]
    with ArrayArchiveReader(path) as reader:
        np.testing.assert_array_equal(reader.physics(0,'state'),[1,2])
        assert reader.metadata(0)['event']['goal'] == [1,2]
        assert reader.array(0,'top/rgb').mean() > 95
        np.testing.assert_allclose(reader.array(10,'top/depth'),1.3)


def test_stream_remains_available_and_invalid_mode_rejected(tmp_path):
    cfg=load_config(overrides={'storage':{'write_mode':'stream'}})
    spec=load_scene(cfg,np.random.default_rng(0));model=spec.compile()
    from data import EpisodeWriter,save_bundle
    bundle_id=save_bundle(tmp_path,spec,model)
    writer=EpisodeWriter(tmp_path/'stream.h5',cfg,bundle_id,spec,0)
    assert writer.partial.exists() and writer.file.driver != 'core'
    writer.abort('empty')
    with pytest.raises(ValueError,match='write_mode'):
        load_config(overrides={'storage':{'write_mode':'bad'}})


def test_sparse_flow_backfill_does_not_scan_pending_and_owns_values(tmp_path):
    class NoScan(list):
        def __iter__(self):
            raise AssertionError('光流回填不能遍历整个回合')
    path=tmp_path/'sparse.h5'
    with ArrayArchiveWriter(path,load_config()['storage']['numeric_export']) as writer:
        for index in (2,100,9000):
            writer.write(index,{}, {},{'event':{'index':index},'sources':{'top/rgb':'recorded'}})
        writer._pending=NoScan(writer._pending)
        flow=np.ones((2,2,2),np.float32)
        writer.add_arrays(100,{'top/flow':flow},{'flow_pair':{'from_index':100,'to_index':101},
                                                'sources':{'top/flow':'recorded'}})
        flow[:]=9
        writer._pending=[writer._pending[i] for i in range(len(writer._pending))]
    with ArrayArchiveReader(path) as reader:
        assert reader.indices == [2,100,9000]
        np.testing.assert_array_equal(reader.array(100,'top/flow'),1)
        assert reader.metadata(100)['flow_pair']['to_index'] == 101
        assert reader.metadata(100)['sources'] == dict.fromkeys(('top/rgb','top/flow'),'recorded')


def test_parallel_encoding_keeps_identical_packets_and_hdf5_calls_on_main_thread(tmp_path,monkeypatch):
    import threading
    import h5py
    import data.array_archive as archive
    import time
    settings=load_config()['storage']['numeric_export']
    rng=np.random.default_rng(42)
    arrays={'top/rgb':rng.integers(0,256,(64,64,3),dtype=np.uint8),
            'top/depth':rng.uniform(.5,1.5,(64,64)).astype(np.float32),
            'top/flow':rng.normal(size=(64,64,2)).astype(np.float32)}
    original=archive.encode_array;threads=set();main=threading.get_ident()

    def encode(*args,**kwargs):
        threads.add(threading.get_ident())
        time.sleep(.002)  # 确保测试确实覆盖多个任务重叠，而非线程池退化为串行。
        return original(*args,**kwargs)

    create=h5py.Group.create_dataset
    def create_dataset(self,*args,**kwargs):
        assert threading.get_ident() == main
        return create(self,*args,**kwargs)

    monkeypatch.setattr(archive,'encode_array',encode)
    monkeypatch.setattr(h5py.Group,'create_dataset',create_dataset)
    for workers in (1,4):
        with ArrayArchiveWriter(tmp_path/f'{workers}.h5',settings,encoding_workers=workers) as writer:
            for index in range(2):
                writer.write(index,arrays,{'state':np.arange(10,dtype=np.float64)},{})
    path=tmp_path/'during.h5'
    with ArrayArchiveWriter(path,settings,encoding_workers=2,encode_during_capture=True) as writer:
        for index in range(5):
            writer.write(index,arrays,{'state':np.arange(10,dtype=np.float64)},{})
        assert writer._pending[0] is not None and len(writer._capture_pending)<4
        assert writer.file is None and not writer.partial.exists()
        writer.add_arrays(0,{'top/extra':np.array([5],np.uint8)})
    assert main in threads and len(threads)>2
    with (h5py.File(tmp_path/'1.h5','r') as first,h5py.File(tmp_path/'4.h5','r') as second,
          h5py.File(path,'r') as during):
        for index in range(2):
            for name in arrays:
                key=f'frames/{index:08d}/arrays/{name}'
                np.testing.assert_array_equal(first[key][:],second[key][:])
                np.testing.assert_array_equal(first[key][:],during[key][:])
    with ArrayArchiveReader(path) as reader:
        np.testing.assert_array_equal(reader.array(0,'top/extra'),[5])
    for value in (0,-1,True,1.5):
        with pytest.raises(ValueError,match='encoding_workers'):
            load_config(overrides={'storage':{'encoding_workers':value}})


@pytest.mark.parametrize('encode_during_capture',(False,True))
def test_parallel_encoder_failure_releases_workers_without_publishing(tmp_path,monkeypatch,encode_during_capture):
    import threading
    import data.array_archive as archive
    original=archive.encode_array

    def encode(array,*args,**kwargs):
        if array.size == 7:
            raise RuntimeError('test encoding failure')
        return original(array,*args,**kwargs)

    monkeypatch.setattr(archive,'encode_array',encode)
    path=tmp_path/'failed.h5'
    with pytest.raises(RuntimeError,match='test encoding failure'):
        with ArrayArchiveWriter(path,load_config()['storage']['numeric_export'],encoding_workers=4,
                                encode_during_capture=encode_during_capture) as writer:
            writer.write(0,{'force/a':np.zeros(8),'force/b':np.zeros(7)},{},{})
    assert writer.closed and (writer.file is None or not writer.file.id.valid) and not path.exists()
    assert not any(thread.name.startswith('array-encode') for thread in threading.enumerate())


def test_discard_joins_capture_encoder_without_opening_a_file(tmp_path):
    path=tmp_path/'discard.h5'
    writer=ArrayArchiveWriter(path,load_config()['storage']['numeric_export'],encoding_workers=2,
                              encode_during_capture=True)
    writer.write(0,{'top/rgb':np.zeros((16,16,3),np.uint8)},{},{})
    writer.discard()
    assert writer.closed and writer.file is None and writer._executor is None
    assert not writer.partial.exists() and not path.exists()


def test_attach_bundle_defers_zip_compression_until_publish(tmp_path, monkeypatch):
    import data.storage as storage_mod
    from data.storage import EpisodeWriter
    from src.physics import snapshot, state_attributes

    calls = 0
    original = storage_mod._bundle_bytes

    def spy_bundle_bytes(entries):
        nonlocal calls
        calls += 1
        return original(entries)

    monkeypatch.setattr(storage_mod, "_bundle_bytes", spy_bundle_bytes)
    cfg = load_config(overrides={'simulation': {'duration_s': .05}})
    spec = load_scene(cfg, np.random.default_rng(0))
    model = mujoco.MjModel.from_xml_string(spec.xml, spec.assets)

    # 未发布直接丢弃的回合不应触发资产 ZIP 压缩。
    dropped = tmp_path / 'dropped.h5'
    writer = EpisodeWriter(dropped, cfg, None, spec, 0)
    writer.attach_bundle(spec, model)
    assert calls == 0
    writer.discard()
    assert calls == 0 and not dropped.exists()

    # 正常发布的回合仅在发布写盘时压缩一次，且可被 EpisodeReader 正常打开。
    published = tmp_path / 'published.h5'
    writer = EpisodeWriter(published, cfg, None, spec, 0)
    writer.set_attributes(**state_attributes(model))
    writer.attach_bundle(spec, model)
    assert calls == 0
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    frame, _obs = snapshot(model, data, list(spec.entities), 'STOP', terminal=True)
    writer.append(frame, {}, {}, {}, {}, {})
    assert calls == 0
    writer.finish('done')
    assert calls == 1 and published.exists()
    with EpisodeReader(published) as reader:
        assert reader.length == 1
        assert reader.model().nq == model.nq
