"""验证真实杂物碰撞、类别与实例区分、独立Seg采集及可重建性。

模块: tests/test_clutter_segmentation.py
依赖: pytest, numpy, mujoco, config, data, src
读取配置: scene, cameras, modalities（可见性要求由测试显式指定）
对外接口: —
"""

from copy import deepcopy

import mujoco
import numpy as np
import pytest

from config import load_config
from data import EpisodeReader
from src.physics import advance
from src.recording import collect
from src.reconstruction import FrameResolver
from src.scene import load_scene
from src.sensors import CameraSuite


def test_clutter_layout_and_reproducibility():
    cfg = load_config()
    spec = load_scene(cfg, np.random.default_rng(13))
    repeated = load_scene(cfg, np.random.default_rng(13))
    assert spec.xml == repeated.xml
    count = cfg['scene']['clutter']['sphere_count']+cfg['scene']['clutter']['box_count']
    assert len(spec.randomization['clutter']) == count
    assert len(spec.entities) == 5+count
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert model.nq == 7+7*count and model.nv == 7+6*count
    assert not any(contact.dist < 0 for contact in data.contact[:data.ncon])

    objects = spec.randomization['clutter']
    for obj in objects:
        entity = spec.entities[obj['name']]
        assert entity['class_name'] == obj['kind']
        assert model.body(obj['name']).mocapid[0] == -1
        assert model.body(obj['name']).dofnum[0] == 6
        assert np.all(np.abs(obj['position'][:2]) + obj['bounding_radius'] < cfg['scene']['table_size']/2)
        for other in objects:
            if obj is not other:
                assert np.linalg.norm(np.asarray(obj['position'][:2]) - other['position'][:2]) > obj['bounding_radius'] + other['bounding_radius']
    advance(model, data, 300)
    for obj in objects:
        assert abs(data.xipos[model.body(obj['name']).id, 2] - (obj['size'] if obj['kind'] == 'sphere' else obj['size']/2)) < 0.002


def test_semantic_classes_share_ids_but_instances_are_unique():
    cfg = load_config(overrides={'scene': {'hide_target': False},
                                'cameras': {'overhead': {'width': 192, 'height': 192}}})
    spec = load_scene(cfg, np.random.default_rng(13))
    model = spec.compile()
    data = mujoco.MjData(model)
    advance(model, data, 300)
    with CameraSuite(model, cfg['cameras'], spec.entities) as suite:
        arrays = suite.render(data, {'seg'})
    semantic = arrays['overhead/seg_class']
    instance = arrays['overhead/seg_instance']
    assert semantic.dtype == instance.dtype == np.int32
    for entity in spec.entities.values():
        mask = instance == entity['id']
        assert mask.any(), f'实体 {entity} 未出现在实例图中'
        assert np.all(semantic[mask] == entity['class_id'])
    for kind in ('sphere', 'box'):
        same_class = [spec.entities[obj['name']] for obj in spec.randomization['clutter'] if obj['kind'] == kind]
        assert len({entity['id'] for entity in same_class}) == cfg['scene']['clutter'][kind+'_count']
        assert len({entity['class_id'] for entity in same_class}) == 1
    assert len(np.unique(instance)) > len(np.unique(semantic))


@pytest.mark.parametrize('semantic_enabled,instance_enabled', [(True, False), (False, True)])
def test_segmentation_can_be_recorded_and_rebuilt_independently(tmp_path, semantic_enabled, instance_enabled):
    cfg = load_config(overrides={
        'simulation': {'duration_s': 0.1}, 'controller': {'mode': 'random'},
        'storage': {'output': str(tmp_path)},
        'cameras': {'overhead': {'width': 96, 'height': 96}},
        'modalities': {
            'rgb': {'enabled': False}, 'depth': {'enabled': False}, 'flow': {'enabled': False},
            'cube_force': {'enabled': False}, 'table_force': {'enabled': False},
            'seg': {'semantic': semantic_enabled, 'instance': instance_enabled},
        },
    })
    path = collect(cfg, progress=None)[0]['path']
    recorded_suffix = 'seg_class' if semantic_enabled else 'seg_instance'
    missing_modality = 'seg_instance' if semantic_enabled else 'seg_semantic'
    with EpisodeReader(path) as reader, FrameResolver(reader) as resolver:
        assert reader.modality_names() == ['overhead/' + recorded_suffix]
        arrays, sources, _ = resolver.resolve(0, {'seg_semantic' if semantic_enabled else 'seg_instance'})
        assert list(arrays) == ['overhead/' + recorded_suffix]
        assert list(sources.values()) == ['recorded']
        rebuilt, sources, _ = resolver.resolve(0, {missing_modality})
        assert len(rebuilt) == 1
        assert list(sources.values()) == ['reconstructed']


def test_disabled_clutter_preserves_basic_task_randomization():
    cfg = load_config()
    clutter = load_scene(cfg, np.random.default_rng(42))
    plain_cfg = deepcopy(cfg)
    plain_cfg['scene']['clutter']['enabled'] = False
    plain = load_scene(plain_cfg, np.random.default_rng(42))
    assert len(plain.entities) == 5 and plain.compile().nq == 7
    for name in ('friction', 'rgba', 't_yaw', 'start', 'pusher_start', 'goal'):
        assert plain.randomization[name] == clutter.randomization[name]


def test_legacy_configuration_remains_valid_for_reconstruction():
    from config import merge_config
    cfg = load_config()
    del cfg['scene']['clutter']
    del cfg['modalities']['seg']['semantic']
    del cfg['modalities']['seg']['instance']
    merged = merge_config(cfg, {'cameras': {'overhead': {'width': 128}}})
    assert 'clutter' not in merged['scene']
    assert len(load_scene(merged, np.random.default_rng(0)).entities) == 5


def test_clutter_settings_and_unplaceable_layout_are_rejected():
    with pytest.raises(ValueError, match='sphere_count'):
        load_config(overrides={'scene': {'clutter': {'sphere_count': -1}}})
    with pytest.raises(ValueError, match='modalities.seg.semantic'):
        load_config(overrides={'modalities': {'seg': {'semantic': 'true'}}})
    cfg = load_config(overrides={'scene': {'clutter': {'sphere_count': 100, 'placement_attempts': 2}}})
    with pytest.raises(ValueError, match='无法无重叠放置'):
        load_scene(cfg, np.random.default_rng(1))
