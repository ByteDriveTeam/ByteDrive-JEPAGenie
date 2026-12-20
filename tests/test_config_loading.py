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
