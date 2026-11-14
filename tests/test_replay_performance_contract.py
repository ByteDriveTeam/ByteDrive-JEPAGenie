"""验证加速路径的完整力场一致性、状态复用以及派生缓存有效性。"""

from copy import deepcopy
import os

import h5py
import mujoco
import numpy as np
import pytest

from config import load_config
from data import EpisodeReader,ArrayArchiveReader
from src.physics import advance, restore
from src.recording import collect, RecordSession
from src.reconstruction import FrameResolver, reconstruct
from src.scene import SurfaceSpec, load_scene
from src.sensors import ForceEstimator, CameraSuite
from vis import export_episode
from vis.export import labels_image


def _metadata_config(tmp_path):
    return load_config(overrides={
        'simulation': {'duration_s': 0.2, 'frame_hz': 30},
        'controller': {'mode': 'random'}, 'storage': {'output': str(tmp_path)},
        'cameras': {'overhead': {'width': 48, 'height': 48}},
        'modalities': {name: {'enabled': False} for name in ('rgb', 'depth', 'flow', 'seg', 'cube_force', 'table_force')},
    })


def test_online_and_cold_reconstruction_render_each_camera_pass_once(tmp_path,monkeypatch):
    cfg=_metadata_config(tmp_path/'online')
    for setting in cfg['modalities'].values():
        setting['enabled']=True
    calls=[];original=mujoco.mjr_render

    def render(self,*args,**kwargs):
        calls.append(1)
        return original(self,*args,**kwargs)

    monkeypatch.setattr(mujoco,'mjr_render',render)
    online=collect(cfg,progress=None)[0]['path']
    with EpisodeReader(online) as reader:
        frames=reader.length
        assert all('seg_geom' not in name for name in reader.modality_names())
    assert len(calls) == 2*frames+1  # RGB 一次、Depth/Seg 联合一次，加共享深度基准。
    cfg['storage']['output']=str(tmp_path/'metadata')
    for setting in cfg['modalities'].values():
        setting['enabled']=False
    source=collect(cfg,progress=None)[0]['path']
    calls.clear()
    reconstruct(source)
    assert len(calls) == 2*frames+1


@pytest.mark.parametrize('kind,size', [('box','0.065 0.035 0.025'), ('sphere','0.06'),
                                      ('capsule','0.035 0.06'), ('cylinder','0.06 0.035')])
def test_cropped_force_matches_full_grid_for_rotated_primitives(kind, size):
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <geom name="table" type="box" size="0.5 0.5 0.02" pos="0 0 -0.02"/>
      <body pos="0.123 0.05 0.015" euler="12 21 31"><freejoint/>
        <geom type="{kind}" size="{size}" mass="1"/></body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    contacts = []
    for index in range(data.ncon):
        contact = data.contact[index]
        wrench = np.empty(6)
        mujoco.mj_contactForce(model, data, index, wrench)
        contacts.append(np.r_[[contact.geom1, contact.geom2, contact.dist], contact.pos, contact.frame, wrench])
    assert contacts
    surface = SurfaceSpec('table', 'table_force', 'table', [0,0,.02], [1,0,0], [0,1,0], [0,0,1], [1,1], [256,256])
    cfg = load_config()['force']
    reference = ForceEstimator(model, [surface], cfg)
    reference._penetration_weights = lambda surface, data, other, points, u, v: np.maximum(-reference.signed_distance(data, other, points), 0)
    reference._add_weighted = lambda field,weights,values: np.add(field,weights[...,None]*values,out=field)
    expected, expected_diag = reference.estimate(data, contacts, {'table_force'})
    actual, actual_diag = ForceEstimator(model, [surface], cfg).estimate(data, contacts, {'table_force'})
    np.testing.assert_array_equal(actual['force/table'], expected['force/table'])
    assert actual_diag == expected_diag


def test_reconstruction_cache_avoids_recomputation_and_is_idempotent(tmp_path, monkeypatch):
    cfg = _metadata_config(tmp_path)
    path = collect(cfg, progress=None)[0]['path']
    derived = reconstruct(path, indices=[0, 1])
    modified = derived.stat().st_mtime_ns
    assert reconstruct(path, indices=[0, 1]) == derived
    assert derived.stat().st_mtime_ns == modified

    def forbidden(*args, **kwargs):
        raise AssertionError('有效缓存不应调用渲染或力估计')

    monkeypatch.setattr(CameraSuite, 'render', forbidden)
    monkeypatch.setattr(ForceEstimator, 'estimate', forbidden)
    with EpisodeReader(path) as reader, FrameResolver(reader) as resolver, ArrayArchiveReader(derived) as file:
        arrays, sources, _ = resolver.resolve(1)
        assert set(sources.values()) == {'cached'}
        assert resolver.cameras.renderers == {}
        for name, value in arrays.items():
            np.testing.assert_array_equal(value, file.array(1,name))
    # 这里验证已缓存原模态零重建；新增光流需要尚未缓存的几何 ID，单独验收。
    exported = export_episode(path, tmp_path/'export', indices=[0], video=False, instance_view='instance',array_format='npy')
    assert (exported/'00000000/overhead_rgb.npy').is_file()


def test_cache_does_not_cross_source_changes_or_force_parameters(tmp_path):
    cfg = _metadata_config(tmp_path)
    path = collect(cfg, progress=None)[0]['path']
    derived = reconstruct(path, names=['table_force'], indices=[0])
    with EpisodeReader(path) as reader:
        altered = deepcopy(reader.cfg)
        altered['force']['fallback_sigma_pixels'] *= 2
        with FrameResolver(reader, altered) as resolver:
            _, sources, _ = resolver.resolve(0, {'table_force'})
            assert set(sources.values()) == {'reconstructed'}
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns+1_000_000))
    with EpisodeReader(path) as reader, FrameResolver(reader) as resolver:
        _, sources, _ = resolver.resolve(0, {'table_force'})
        assert set(sources.values()) == {'reconstructed'}
    with pytest.raises(FileExistsError, match='不匹配'):
        reconstruct(path, names=['table_force'], indices=[0])
    assert derived.is_file()


def test_partial_cache_does_not_hide_missing_frames(tmp_path):
    cfg = _metadata_config(tmp_path)
    path = collect(cfg, progress=None)[0]['path']
    reconstruct(path, names=['table_force'], indices=[0])
    with EpisodeReader(path) as reader, FrameResolver(reader) as resolver:
        _, sources, _ = resolver.resolve(0, {'table_force'})
        assert set(sources.values()) == {'cached'}
        _, sources, _ = resolver.resolve(-1, {'table_force'})
        assert set(sources.values()) == {'reconstructed'}
        assert resolver.last_frame['index'] == reader.length-1


def test_explicit_derived_path_and_clear_reader_error(tmp_path):
    cfg = _metadata_config(tmp_path)
    path = collect(cfg, progress=None)[0]['path']
    custom = reconstruct(path, tmp_path/'custom.h5', names=['table_force'], indices=[0])
    with EpisodeReader(path) as reader, FrameResolver(reader, derived_paths=[custom]) as resolver:
        _, sources, _ = resolver.resolve(0, {'table_force'})
        assert set(sources.values()) == {'cached'}
    with EpisodeReader(custom) as reader:
        assert reader.length == 1 and reader.modality(0,'force/table') is not None


def test_model_and_data_reuse_reset_inertial_constants_on_backward_seek(tmp_path, monkeypatch):
    cfg = _metadata_config(tmp_path)
    spec = load_scene(cfg, np.random.default_rng(0))
    model = spec.compile()
    data = mujoco.MjData(model)
    advance(model, data, 300)
    path = tmp_path/'dynamic.h5'
    with RecordSession(path, cfg, spec, model, 0) as session:
        session.record(data, 'STOP')
        model.body_mass[model.body('t').id] *= 2
        model.body_inertia[model.body('t').id] *= 2
        mujoco.mj_setConst(model, mujoco.MjData(model))
        session.record(data, 'STOP', terminal=True)
        session.finish('test')
    with EpisodeReader(path) as reader:
        factory = reader.model
        calls = []

        def counted():
            calls.append(1)
            return factory()

        monkeypatch.setattr(reader, 'model', counted)
        with FrameResolver(reader) as resolver:
            for index in (1, 0, 1, 0):
                resolver.resolve(index, {'table_force'})
                fresh = factory()
                restore(fresh, reader.frame(index), reader.patches(index))
                np.testing.assert_array_equal(resolver.model.body_subtreemass, fresh.body_subtreemass)
        assert len(calls) == 1


def test_label_lookup_preserves_dense_and_sparse_colors():
    import colorsys
    for values in ([0,1,2,7,11], [0,2_000_000_000]):
        labels = np.asarray(values, np.int32).reshape(1,-1)
        expected = np.zeros((*labels.shape,3), np.uint8)
        for value in values:
            if value:
                expected[labels == value] = np.rint(np.asarray(colorsys.hsv_to_rgb((value*0.618033988749895) % 1,.75,.95))*255).astype(np.uint8)
        np.testing.assert_array_equal(labels_image(labels), expected)


def test_stored_flow_reads_each_physics_frame_once_and_metadata_is_independent(tmp_path,monkeypatch):
    cfg=_metadata_config(tmp_path)
    for setting in cfg['modalities'].values():
        setting['enabled']=True
    source=collect(cfg,progress=None)[0]['path'];calls=[]
    original=EpisodeReader.frame
    def counted(self,index,**kwargs):
        calls.append(index);return original(self,index,**kwargs)
    monkeypatch.setattr(EpisodeReader,'frame',counted)
    with EpisodeReader(source) as reader,FrameResolver(reader) as resolver:
        for index in range(reader.length):
            _,sources,_=resolver.resolve(index)
            assert set(sources.values()) == {'recorded'}
        assert calls == list(range(reader.length))
        metadata=reader.archive.metadata(0)
        metadata['event']['goal'][0]=12345
        assert reader.archive.metadata(0)['event']['goal'][0] != 12345


def test_numeric_export_reuses_packets_without_visualization_encoding_or_rendering(tmp_path,monkeypatch):
    import data.array_archive as archive_module
    import vis.export as export_module
    cfg=_metadata_config(tmp_path/'source')
    for setting in cfg['modalities'].values():
        setting['enabled']=True
    source=collect(cfg,progress=None)[0]['path']
    def forbidden(*args,**kwargs):
        raise AssertionError('已存同设置数值导出不应生成显示图、编码或渲染')
    monkeypatch.setattr(export_module,'modality_images',forbidden)
    monkeypatch.setattr(archive_module,'encode_array',forbidden)
    monkeypatch.setattr(CameraSuite,'render',forbidden)
    monkeypatch.setattr(CameraSuite,'depth_baselines',forbidden)
    target=export_episode(source,tmp_path/'export',indices=[5,0,2],video=False)
    import json
    manifest=json.loads((target/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['depth_display']['ranges_m']['overhead']
    with ArrayArchiveReader(source) as original,ArrayArchiveReader(target/'arrays.h5') as actual:
        assert actual.indices == [0,2,5]
        for index in actual.indices:
            for name in actual.array_names(index):
                key=f'frames/{index:08d}/arrays/{name}'
                np.testing.assert_array_equal(actual.file[key][:],original.file[key][:])
                np.testing.assert_array_equal(actual.array(index,name),original.array(index,name))
            for name in ('state','qacc','qacc_warmstart','bodies','contacts'):
                assert actual.physics(index,name).tobytes() == original.physics(index,name).tobytes()
            assert actual.metadata(index)['flow_pair'] == original.metadata(index)['flow_pair']
