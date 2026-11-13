"""验证主视图面积、固定深度增强和保持原始尺寸的独立模态视频。"""

import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pytest

from config import load_config, load_export_config
from data import EpisodeReader
from src.recording import collect
from src.reconstruction import reconstruct
from vis import export_episode
from vis.presentation import DepthDisplay, compose_preview, heatmap


def test_main_rgb_depth_are_four_times_the_old_panel_area_and_not_overlaid():
    cfg = load_config(overrides={'export':{'layout':{'main_width':512}}})
    rgb = np.full((512,512,3), [30,110,190], np.uint8)
    depth = np.full_like(rgb, [200,170,20])
    small = np.full((256,256,3), [80,40,100], np.uint8)
    images = {'overhead/rgb':rgb, 'overhead/depth':depth,
              'overhead/seg_semantic':small, 'overhead/seg_instance':small, 'force/table/fn':small}
    surfaces = [{'name':'table','modality':'table_force'}]
    for name in ('xp','xn','yp','yn'):
        images[f'force/{name}/fn'] = small
        surfaces.append({'name':name,'modality':'cube_force'})
    frame = {'index':0,'time':0.,'action':'STOP'}
    canvas = np.asarray(compose_preview(images,cfg,frame,surfaces))
    caption = cfg['export']['layout']['caption_height']
    assert canvas.shape == (832,1024,3)
    np.testing.assert_array_equal(canvas[caption:caption+512,:512],rgb)
    np.testing.assert_array_equal(canvas[caption:caption+512,512:],depth)
    assert (512*512)/(256*256) == 4


def test_optional_gray_contrast_is_balanced_range_fixed_and_values_untouched():
    cfg = load_config(overrides={'export':{'depth_display':{'palette':'gray'}}})['export']
    depth = np.array([[1.30,1.24],[np.nan,1.27]],np.float32)
    before = depth.copy()
    old = heatmap(depth,*cfg['depth_range_m'])
    display = DepthDisplay(cfg)
    image = display.image('top',depth)
    old_delta = np.linalg.norm(old[0,0].astype(float)-old[0,1])
    new_delta = np.linalg.norm(image[0,0].astype(float)-image[0,1])
    assert new_delta > old_delta*3
    np.testing.assert_array_equal(image[...,0], image[...,1])
    np.testing.assert_array_equal(image[...,1], image[...,2])
    assert 20 < int(image[0,0,0]) < 90
    assert 140 < int(image[0,1,0]) < 235
    assert not image[1,0].any()
    fixed = display.ranges['top'].copy()
    display.image('top',np.array([[1.3,1.2]],np.float32))
    assert display.ranges['top'] == fixed
    np.testing.assert_array_equal(depth,before)


def test_depth_gray_has_smooth_monotonic_gradient_without_changing_range_per_frame():
    cfg = load_config(overrides={'export':{'depth_display':{'palette':'gray'}}})['export']
    depth = np.linspace(1.22,1.30,256,dtype=np.float32).reshape(1,-1)
    display = DepthDisplay(cfg)
    image = display.image('top',depth)
    gray = image[0,:,0].astype(int)
    assert np.all(np.diff(gray) <= 0)
    assert 130 <= len(np.unique(gray)) <= 190
    assert gray.min() >= 30 and gray.max() <= 225
    span = display.ranges['top'][1]-display.ranges['top'][0]
    assert span == pytest.approx(0.12,abs=1e-6)
    cfg_heatmap = load_config(overrides={'export':{'depth_display':{'palette':'heatmap'}}})['export']
    assert DepthDisplay(cfg_heatmap).image('top',depth).shape == image.shape


def test_default_depth_color_mapping_is_continuous_fixed_and_preserves_values():
    cfg = load_config()['export']
    assert cfg['depth_display']['palette'] == 'spectrum'
    depth = np.linspace(1.22,1.30,256,dtype=np.float32).reshape(1,-1)
    original = depth.copy()
    display = DepthDisplay(cfg)
    image = display.image('top',depth)
    assert np.unique(image.reshape(-1,3),axis=0).shape[0] >= 200
    assert np.max(np.abs(np.diff(image.astype(int),axis=1))) <= 4
    assert np.max(np.abs(image[...,0].astype(int)-image[...,2])) > 60
    assert image.max() < 245
    fixed_range = display.ranges['top'].copy()
    changed = depth.copy()
    changed[0,0] = 1.1
    np.testing.assert_array_equal(display.image('top',changed)[0,1:],image[0,1:])
    assert display.ranges['top'] == fixed_range
    np.testing.assert_array_equal(depth,original)
    invalid = display.image('top',np.array([[np.nan,1.25]],np.float32))
    assert not invalid[0,0].any()


def test_separate_videos_keep_native_odd_dimensions_channels_and_cache(tmp_path):
    cfg = load_config(overrides={
        'simulation':{'duration_s':0.1,'frame_hz':10},
        'controller':{'mode':'random'}, 'storage':{'output':str(tmp_path/'data')},
        'cameras':{'overhead':{'width':65,'height':49}},
        'modalities':{name:{'enabled':False} for name in ('rgb','depth','flow','seg','cube_force','table_force')},
    })
    source = collect(cfg,progress=None)[0]['path']
    reconstruct(source)
    output = export_episode(source,tmp_path/'separate',video_mode='separate',save_arrays=False,
                            modalities=['rgb','depth','seg_semantic','seg_instance'])
    manifest = json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    assert len(manifest['videos']) == 4
    assert not (output/'preview.mp4').exists()
    assert manifest['camera_config'] == cfg['cameras']
    assert all(set(frame['sources'].values()) == {'cached'} for frame in manifest['frames'])
    for description in manifest['videos'].values():
        assert description['overlays'] is False
        assert (description['width'],description['height']) == (65,49)
        reader = imageio.get_reader(output/description['path'])
        frames = list(reader.iter_data())
        reader.close()
        assert len(frames) == 2 and frames[0].shape == (49,65,3)
    assert set(manifest['depth_display']['ranges_m']) == {'overhead'}

    numeric = export_episode(source,tmp_path/'numeric',indices=[0],video=False,modalities=['depth','seg'],array_format='npy')
    with EpisodeReader(source) as reader:
        cfg_export = load_export_config(reader.cfg)
        assert cfg_export['cameras'] == reader.cfg['cameras']
        from src.reconstruction import FrameResolver
        with FrameResolver(reader) as resolver:
            arrays,_,_ = resolver.resolve(0,{'depth','seg'})
        np.testing.assert_array_equal(np.load(numeric/'00000000/overhead_depth.npy'),arrays['overhead/depth'])
        np.testing.assert_array_equal(np.load(numeric/'00000000/overhead_seg_class.npy'),arrays['overhead/seg_class'])


def test_separate_force_videos_include_all_three_components(tmp_path):
    cfg = load_config(overrides={
        'simulation':{'duration_s':0.1,'frame_hz':10}, 'controller':{'mode':'random'},
        'storage':{'output':str(tmp_path/'data')},
        'modalities':{name:{'enabled':False} for name in ('rgb','depth','flow','seg','cube_force','table_force')},
    })
    source = collect(cfg,progress=None)[0]['path']
    output = export_episode(source,tmp_path/'forces',video_mode='separate',save_arrays=False,modalities=['table_force'])
    manifest = json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    assert set(manifest['videos']) == {'force/table/fn','force/table/fu','force/table/fv'}
    assert {entry['channel'] for entry in manifest['videos'].values()} == {0,1,2}
    for entry in manifest['videos'].values():
        reader = imageio.get_reader(output/entry['path'])
        assert reader.get_data(0).shape == (256,256,3)
        reader.close()


def test_export_configuration_validation_and_legacy_fill():
    cfg = load_config()
    legacy = json.loads(json.dumps(cfg))
    for key in ('layout','depth_display','video_mode','video_codec','video_quality','video_pixel_format','video_threads'):
        del legacy['export'][key]
    restored = load_export_config(legacy)
    assert restored['cameras'] == legacy['cameras']
    assert restored['export']['layout']['main_width'] == cfg['export']['layout']['main_width']
    with pytest.raises(ValueError,match='video_mode'):
        load_config(overrides={'export':{'video_mode':'unknown'}})
    with pytest.raises(ValueError,match='percentiles'):
        load_config(overrides={'export':{'depth_display':{'percentiles':[80,20]}}})


def test_current_display_defaults_override_recorded_snapshot_but_not_data():
    from copy import deepcopy
    current = load_config()
    recorded = deepcopy(current)
    recorded['export']['depth_display']['palette'] = 'gray'
    recorded['export']['layout']['main_width'] = 128
    recorded['export']['video_mode'] = 'separate'
    recorded['export']['force_scale_n'] = 123.0
    recorded['export']['depth_display']['gamma'] = 3.0
    recorded['simulation']['frame_hz'] = 30
    recorded['cameras']['overhead']['fovy'] = 35.0
    recorded['modalities']['table_force']['resolution'] = [96,96]
    recorded['force']['fallback_sigma_pixels'] = 2.5
    before = deepcopy(recorded)
    effective = load_export_config(recorded)
    assert effective['export'] == current['export']
    for section in ('simulation','scene','cameras','modalities','force','storage','randomization','controller'):
        assert effective[section] == recorded[section]
    assert recorded == before
    explicit = load_export_config(recorded,{'export':{'depth_display':{'palette':'heatmap'}}})
    assert explicit['export']['depth_display']['palette'] == 'heatmap'
    assert explicit['cameras'] == recorded['cameras']


def test_editing_current_palette_changes_export_without_changing_record(tmp_path,monkeypatch):
    from copy import deepcopy
    import config
    import vis.export as exporter
    from PIL import Image
    cfg = load_config(overrides={
        'simulation':{'duration_s':0.1,'frame_hz':10},'controller':{'mode':'random'},
        'storage':{'output':str(tmp_path/'data')},
        'cameras':{'overhead':{'width':48,'height':48}},
        'export':{'depth_display':{'palette':'gray'}},
        'modalities':{name:{'enabled':False} for name in ('rgb','depth','flow','seg','cube_force','table_force')},
    })
    source = collect(cfg,progress=None)[0]['path']
    reconstruct(source)
    current = load_config()
    gray_defaults = deepcopy(current)
    gray_defaults['export']['depth_display']['palette'] = 'gray'
    monkeypatch.setattr(config,'load_config',lambda:deepcopy(gray_defaults))
    gray = export_episode(source,tmp_path/'gray',indices=[0],video=False,modalities=['depth'],array_format='npy')
    color_defaults = deepcopy(current)
    color_defaults['export']['depth_display']['palette'] = 'spectrum'
    monkeypatch.setattr(config,'load_config',lambda:deepcopy(color_defaults))
    color = export_episode(source,tmp_path/'color',indices=[0],video=False,modalities=['depth'],array_format='npy')
    gray_pixels = np.asarray(Image.open(gray/'00000000/overhead_depth.png'))
    color_pixels = np.asarray(Image.open(color/'00000000/overhead_depth.png'))
    np.testing.assert_array_equal(gray_pixels[...,0],gray_pixels[...,1])
    assert np.any(color_pixels[...,0] != color_pixels[...,1])
    assert not np.array_equal(gray_pixels,color_pixels)
    np.testing.assert_array_equal(np.load(gray/'00000000/overhead_depth.npy'),np.load(color/'00000000/overhead_depth.npy'))
    for folder,palette in ((gray,'gray'),(color,'spectrum')):
        manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        assert manifest['depth_display']['palette'] == palette
        assert set(manifest['frames'][0]['sources'].values()) == {'cached'}
    with EpisodeReader(source) as reader:
        assert reader.cfg['export']['depth_display']['palette'] == 'gray'
    # 模拟 CLI 已解析的显式配置传入 exporter，第二次加载不能吞掉覆盖值。
    explicit = load_export_config(cfg,{'export':{'depth_display':{'palette':'heatmap'}}})
    override = exporter.export_episode(source,tmp_path/'explicit',indices=[0],video=False,cfg=explicit,modalities=['depth'])
    assert json.loads((override/'manifest.json').read_text(encoding='utf-8'))['depth_display']['palette'] == 'heatmap'
