"""验证安全 YAML 加速路径的配置语义、隔离和文件更新行为。

模块: tests/test_config_loading.py
依赖: pytest, PyYAML, config
读取配置: config/default.yaml 和临时覆盖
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
