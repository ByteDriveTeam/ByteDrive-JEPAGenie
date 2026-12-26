"""验证安全 YAML 加载行为及 3DWS 全任务采集预设。

模块: tests/test_config_loading.py
依赖: pytest, PyYAML, config
读取配置: config/default.yaml、3DWS 采集预设和临时覆盖
对外接口: —
"""

import pytest
import yaml

import config


@pytest.mark.parametrize('loader',[yaml.SafeLoader,getattr(yaml,'CSafeLoader',yaml.SafeLoader)])
def test_safe_loader_preserves_defaults_overrides_and_freshness(tmp_path,monkeypatch,loader):
    monkeypatch.setattr(config,'_SAFE_LOADER',loader)
    expected=yaml.safe_load((config.ROOT/'config/default.yaml').read_text(encoding='utf-8'))
    assert config.load_config()==expected
    path=tmp_path/'override.yaml'
    path.write_text('world3d:\n  point_cloud: {mode: off}\nsimulation: {seed: 17}\n',encoding='utf-8')
    first=config.load_config(path)
    assert first['world3d']['point_cloud']['mode']=='off' and first['simulation']['seed']==17
    first['world3d']['cameras']['overhead']['width']=1
    path.write_text('simulation: {seed: 23}\n',encoding='utf-8')
    second=config.load_config(path)
    assert second['simulation']['seed']==23
    assert second['world3d']['cameras']==expected['world3d']['cameras']
    path.write_text('!!python/object/apply:builtins.print [unsafe]\n',encoding='utf-8')
    with pytest.raises(yaml.constructor.ConstructorError):
        config.load_config(path)


def test_world3d_all_tasks_preset():
    default = config.load_config()['world3d']
    cloth_preset = config.load_config('config/world3d-cloth-4h.yaml')
    preset_path = 'config/world3d-all-4h.yaml'
    preset = config.load_config(preset_path)
    world = preset['world3d']
    assert world['tasks'] == list(default['limits'])
    assert world['output'] == 'datasets_output/world3d-all-4h'
    assert preset['simulation']['physics_hz'] == 450
    assert world['frame_hz'] == 10
    assert world['rgb_backend'] == 'godot'
    assert world['record_robot_arrays']
    for field in ('cameras', 'point_cloud', 'quotas'):
        assert world[field] == cloth_preset['world3d'][field]
    expected_seconds = {'expert_seconds': 6300, 'expert_mixed_seconds': 7200, 'expert_random_seconds': 900}
    for task in world['tasks']:
        reference = cloth_preset['world3d'] if task == 'cloth' else default
        assert world['limits'][task]['duration_s'] == reference['limits'][task]['duration_s']
        quotas = world['quotas'] | world['limits'][task]['quotas']
        assert {field: quotas[field] for field in expected_seconds} == expected_seconds
        assert quotas['random'] == quotas['failure_limit'] == 0
    assert config.load_config(preset_path, {'world3d': {'tasks': ['rope']}})['world3d']['tasks'] == ['rope']


def test_world3d_performance_config_validation():
    for value in (None, 0, 2):
        assert config.load_config(overrides={'world3d_encoder_decoder': {'validation_num_workers': value}})[
            'world3d_encoder_decoder']['validation_num_workers'] == value
    for value in (-1, 1.5, True, '1'):
        with pytest.raises(ValueError, match='validation_num_workers'):
            config.load_config(overrides={'world3d_encoder_decoder': {'validation_num_workers': value}})

    for key in ('prefetch_validation', 'packed_gaussians'):
        assert config.load_config(overrides={'world3d_encoder_decoder': {key: True}})[
            'world3d_encoder_decoder'][key] is True
        for value in (1, 'true', None):
            with pytest.raises(ValueError, match=key):
                config.load_config(overrides={'world3d_encoder_decoder': {key: value}})

    for value in ('torch', 'cuda'):
        assert config.load_config(overrides={'world3d_encoder_decoder': {'ssim_backend': value}})[
            'world3d_encoder_decoder']['ssim_backend'] == value
    with pytest.raises(ValueError, match='ssim_backend'):
        config.load_config(overrides={'world3d_encoder_decoder': {'ssim_backend': 'triton'}})

    for key in ('sparse_depthwise_backend', 'dense_depthwise_backend', 'point_qk_backend',
                'gaussian_feature_backend', 'gaussian_covariance_backend'):
        for value in ('torch', 'triton'):
            assert config.load_config(overrides={'world3d_encoder_decoder': {key: value}})[
                'world3d_encoder_decoder'][key] == value
        with pytest.raises(ValueError, match=key):
            config.load_config(overrides={'world3d_encoder_decoder': {key: 'cuda'}})

    for value in ('fp32', 'bf16'):
        assert config.load_config(overrides={'world3d_world_model': {'encoding_precision': value}})[
            'world3d_world_model']['encoding_precision'] == value
    with pytest.raises(ValueError, match='encoding_precision'):
        config.load_config(overrides={'world3d_world_model': {'encoding_precision': 'fp16'}})


def test_step_budget_config_validation():
    for section in ('world3d_encoder_decoder', 'world3d_world_model'):
        cfg = config.load_config(overrides={section: {
            'epochs': None, 'total_steps': 20, 'warmup_steps': 4,
            'checkpoint_every_epochs': 0, 'checkpoint_every_steps': 5,
        }})[section]
        assert cfg['epochs'] is None and cfg['total_steps'] == 20 and cfg['warmup_steps'] == 4
        assert cfg['checkpoint_every_epochs'] == 0 and cfg['checkpoint_every_steps'] == 5
        with pytest.raises(ValueError, match='epochs 和 total_steps 不能同时为 null'):
            config.load_config(overrides={section: {'epochs': None, 'total_steps': None}})
        with pytest.raises(ValueError, match='total_steps'):
            config.load_config(overrides={section: {'total_steps': 0}})
        with pytest.raises(ValueError, match='warmup_steps'):
            config.load_config(overrides={section: {'total_steps': 10, 'warmup_steps': 10}})
        with pytest.raises(ValueError, match='checkpoint_every_steps'):
            config.load_config(overrides={section: {'checkpoint_every_steps': -1}})

    enc = config.load_config(overrides={'world3d_encoder_decoder': {
        'total_steps': 100,
        'min_lr_ratio': 0.1,
        'gs_grid_schedule': {'warmup_steps': 10, 'full_prediction_steps': 40},
        'loss_curriculum': {'ramp_steps': 25},
    }})['world3d_encoder_decoder']
    assert enc['min_lr_ratio'] == 0.1
    for invalid_ratio in (-0.01, 1.01, float('nan'), True):
        with pytest.raises(ValueError, match='min_lr_ratio'):
            config.load_config(overrides={'world3d_encoder_decoder': {'min_lr_ratio': invalid_ratio}})
    assert enc['gs_grid_schedule']['warmup_steps'] == 10
    assert enc['gs_grid_schedule']['full_prediction_steps'] == 40
    assert enc['loss_curriculum']['ramp_steps'] == 25
    with pytest.raises(ValueError, match='gs_grid_schedule'):
        config.load_config(overrides={'world3d_encoder_decoder': {
            'gs_grid_schedule': {'warmup_steps': 20, 'full_prediction_steps': 20},
        }})
    with pytest.raises(ValueError, match='解析后的起始步必须早于全预测步'):
        config.load_config(overrides={'world3d_encoder_decoder': {
            'total_steps': 100,
            'gs_grid_schedule': {'warmup_steps': 50, 'full_prediction_steps': None},
        }})
    with pytest.raises(ValueError, match='ramp_steps'):
        config.load_config(overrides={'world3d_encoder_decoder': {
            'loss_curriculum': {'ramp_steps': -1},
        }})

    wm = config.load_config(overrides={'world3d_world_model': {
        'noise_ramp_steps': 12,
        'fp32_steps': [0, 0, 2, 10],
    }})['world3d_world_model']
    assert wm['noise_ramp_steps'] == 12 and wm['fp32_steps'] == [0, 0, 2, 10]
    with pytest.raises(ValueError, match='noise_ramp_steps'):
        config.load_config(overrides={'world3d_world_model': {'noise_ramp_steps': -1}})
    with pytest.raises(ValueError, match='fp32_steps'):
        config.load_config(overrides={'world3d_world_model': {'fp32_steps': [0, 0, 1]}})
    with pytest.raises(ValueError, match='fp32_steps'):
        config.load_config(overrides={'world3d_world_model': {'fp32_steps': [0, 0, 0, -1]}})
