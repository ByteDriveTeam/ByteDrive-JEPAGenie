"""验证批量可视化的源路径映射、独立配置、缓存复用和逐回合失败隔离。

模块: tests/test_batch_export.py
依赖: pytest, h5py, imageio, config, data, src, vis, 标准库
读取配置: 测试用显式采集与导出配置
对外接口: —
"""

import hashlib
import json
from pathlib import Path
import shutil

import h5py
import imageio.v2 as imageio
import numpy as np
import pytest

from config import load_config
from src.cli import main
from src.recording import collect
from src.reconstruction import reconstruct
from vis import export_dataset


@pytest.fixture(scope='module')
def dataset(tmp_path_factory):
    """两个不同分辨率的真实短回合，使用同名文件和各自相邻缓存。"""
    root = tmp_path_factory.mktemp('batch-input')
    for group, width, height, suffix in [('a',32,24,'.h5'), ('b',40,30,'.hdf5')]:
        cfg = load_config(overrides={
            'simulation': {'duration_s':0.1, 'frame_hz':10, 'episodes':1},
            'storage': {'output':str(root/group)}, 'controller': {'mode':'random'},
            'cameras': {'overhead': {'width':width, 'height':height}},
            'export': {'depth_display': {'palette':'spectrum'}},
            'modalities': {name:{'enabled':False} for name in ('rgb','depth','flow','seg','cube_force','table_force')},
        })
        source = Path(collect(cfg, progress=None)[0]['path'])
        target = source.with_name('trial'+suffix)
        source.rename(target)
        reconstruct(target, names=['rgb','depth'])
    # 派生缓存即使改名也不能被当作原始回合导出。
    shutil.copyfile(next((root/'a').glob('*.derived-*.h5')), root/'renamed-cache.h5')
    (root/'unfinished.partial.h5').write_bytes(b'not yet committed')
    with h5py.File(root/'unrelated.h5', 'w') as file:
        file.create_dataset('example', data=[1])
    with h5py.File(root/'unfinished.h5', 'w') as file:
        file.attrs.update(bundle_id='0'*64, completed=False)
    return root


def _hashes(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob('*') if path.is_file()}


def test_batch_cli_preserves_names_camera_settings_and_explicit_palette(dataset, tmp_path, capsys):
    output = tmp_path/'visualizations'
    overrides = tmp_path/'display.yaml'
    overrides.write_text('export:\n  depth_display:\n    palette: gray\n', encoding='utf-8')
    before = _hashes(dataset)
    main(['export',str(dataset),'--output',str(output),'--preview-only','--video-mode','separate',
          '--modalities','rgb,depth','--frames','0,-1','--config',str(overrides)])
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert '[1/2]' in captured.err and '[2/2]' in captured.err
    assert report['completed'] and report['exported'] == 2 and report['failed'] == 0
    assert report['skipped'] == 6
    assert [(entry['source'],entry['output']) for entry in report['episodes']] == [
        ('a/trial.h5','a/trial'), ('b/trial.hdf5','b/trial')]
    assert json.loads((output/'batch_manifest.json').read_text(encoding='utf-8')) == report
    for group, width, height in [('a',32,24), ('b',40,30)]:
        episode = output/group/'trial'
        manifest = json.loads((episode/'manifest.json').read_text(encoding='utf-8'))
        assert manifest['completed'] and manifest['depth_display']['palette'] == 'gray'
        assert manifest['camera_config']['overhead']['width'] == width
        assert set(manifest['videos']) == {'overhead/rgb','overhead/depth'}
        assert len(manifest['frames']) == 2
        assert all(set(frame['sources'].values()) == {'cached'} for frame in manifest['frames'])
        assert not list(episode.glob('*.npy')) and not (episode/'preview.mp4').exists()
        for name, entry in manifest['videos'].items():
            with imageio.get_reader(episode/entry['path']) as reader:
                frames = list(reader.iter_data())
            assert len(frames) == 2 and frames[0].shape == (height,width,3)
            if name.endswith('/depth'):
                np.testing.assert_array_equal(frames[0][...,0],frames[0][...,1])
    assert _hashes(dataset) == before


def test_batch_continues_after_corrupt_file_and_missing_assets(dataset, tmp_path):
    source = tmp_path/'input'
    shutil.copytree(dataset, source)
    (source/'000broken.h5').write_bytes(b'broken HDF5')
    shutil.copyfile(source/'a/trial.h5', source/'missing-assets.h5')
    with h5py.File(source/'missing-assets.h5','r+') as file:
        del file['assets']
    report = export_dataset(source, tmp_path/'output', indices=(i for i in [0]),
                            video=False, modalities=(name for name in ['depth']), progress=None,array_format='npy')
    assert not report['completed'] and report['failed'] == 2 and report['exported'] == 2
    entries = {entry['source']: entry for entry in report['episodes']}
    assert entries['000broken.h5']['error'].startswith('OSError:')
    assert entries['missing-assets.h5']['error'].startswith('FileNotFoundError:')
    for group in ('a','b'):
        folder = tmp_path/'output'/group/'trial'/'00000000'
        assert (folder/'overhead_depth.png').is_file() and (folder/'overhead_depth.npy').is_file()


def test_batch_protects_existing_outputs(dataset, tmp_path):
    options = dict(indices=[0], video=False, modalities=['depth'], progress=None)
    output = tmp_path/'output'
    first = export_dataset(dataset, output, **options)
    before = {key:value for key,value in _hashes(output).items() if key != 'batch_manifest.json'}
    second = export_dataset(dataset, output, **options)
    assert first['completed'] and second['failed'] == 2 and second['exported'] == 0
    assert all(entry['error'].startswith('FileExistsError:') for entry in second['episodes'])
    assert {key:value for key,value in _hashes(output).items() if key != 'batch_manifest.json'} == before


def test_batch_ignores_target_subtree_and_detects_path_collisions(dataset, tmp_path):
    source = tmp_path/'input'
    shutil.copytree(dataset, source)
    output = source/'visualizations'
    output.mkdir()
    (output/'bad-output.h5').write_bytes(b'must not be scanned')
    report = export_dataset(source, output, indices=[0], video=False, modalities=['depth'], progress=None)
    assert report['exported'] == 2 and report['failed'] == 0
    # 同一目录中相同 stem 的不同扩展名不能相互覆盖。
    shutil.copyfile(source/'a/trial.h5',source/'a/trial.hdf5')
    with pytest.raises(ValueError, match='相同输出目录'):
        export_dataset(source, tmp_path/'collision', progress=None)
    assert not (tmp_path/'collision').exists()
    with pytest.raises(ValueError, match='不能与数据集目录相同'):
        export_dataset(source, source, progress=None)
    empty = tmp_path/'empty'
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match='没有 HDF5'):
        export_dataset(empty, tmp_path/'empty-output', progress=None)


def test_batch_cli_reports_failure_exit_and_rejects_shared_derived(dataset, tmp_path, capsys):
    source = tmp_path/'bad'
    source.mkdir()
    (source/'broken.h5').write_bytes(b'broken')
    with pytest.raises(SystemExit) as error:
        main(['export',str(source),'--output',str(tmp_path/'bad-output'),'--no-video'])
    assert error.value.code == 1
    assert json.loads(capsys.readouterr().out)['failed'] == 1
    with pytest.raises(SystemExit) as error:
        main(['export',str(dataset),'--output',str(tmp_path/'unused'),'--derived','cache.h5'])
    assert error.value.code == 2
    assert '不接受 --derived' in capsys.readouterr().err
