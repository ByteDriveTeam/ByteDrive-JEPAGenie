"""验证几何光流的解析投影、可见性、着色及真实 MuJoCo 导出契约。

模块: tests/test_optical_flow.py
依赖: numpy, mujoco, pytest, config, data, src, vis
读取配置: 显式测试配置
对外接口: —
"""

from copy import deepcopy
import json

import imageio.v2 as imageio
import mujoco
import numpy as np
import pytest

from config import load_config
from data import EpisodeReader
from src.recording import RecordSession
from src.reconstruction import FrameResolver,FlowResolver,project_flow
from src.scene import load_scene
from vis import export_episode,export_dataset
from vis.presentation import flow_image,labels_image


def _plane():
    depth = np.ones((9,9),np.float32)
    return {'arrays':{'top/depth':depth,'top/depth_valid':np.ones((9,9),bool),
                      'top/seg_geom':np.zeros((9,9),np.int32)},
            'positions':np.array([[0.,0.,1.]]),'rotations':np.eye(3)[None], 'sizes':np.ones((1,3)),
            'calibration':{'top':{'K':[[8.,0.,4.],[0.,8.,4.],[0.,0.,1.]],
                                 'camera_to_world_R':np.diag([1.,-1.,-1.]).tolist(),
                                 'camera_to_world_t':[0.,0.,0.], 'near':0.01,'far':5.}}}


def test_flow_translation_rotation_camera_motion_and_visibility():
    current = _plane()
    moved = deepcopy(current)
    moved['positions'][0,0] += 0.25
    flow,valid,visible = project_flow(current,moved,'top')
    np.testing.assert_allclose(flow[...,0],2)
    np.testing.assert_allclose(flow[...,1],0)
    assert valid.all() and visible[:,:7].all() and not visible[:,7:].any()
    rotated = deepcopy(current)
    rotated['rotations'][0] = [[0,-1,0],[1,0,0],[0,0,1]]
    flow,_,_ = project_flow(current,rotated,'top')
    np.testing.assert_allclose(flow[4,5],[-1,1])
    camera = deepcopy(current)
    camera['calibration']['top']['camera_to_world_t'] = [0.25,0,0]
    flow,_,_ = project_flow(current,camera,'top')
    np.testing.assert_allclose(flow[...,0],-2)
    occluded = deepcopy(current)
    occluded['arrays']['top/depth'][:,:] = 0.5
    flow,valid,visible = project_flow(current,occluded,'top')
    assert valid.all() and not visible.any()
    np.testing.assert_allclose(flow,0)


def test_flow_invalid_and_terminal_are_not_fabricated_zero_motion():
    current = _plane()
    changed = deepcopy(current)
    changed['sizes'][0,0] = 2
    for following in (None,changed):
        flow,valid,visible = project_flow(current,following,'top')
        assert np.isnan(flow).all() and not valid.any() and not visible.any()
    current['arrays']['top/seg_geom'][0,0] = -1
    flow,valid,_ = project_flow(current,deepcopy(current),'top')
    assert np.isnan(flow[0,0]).all() and not valid[0,0]


def test_projection_cache_preserves_values_and_invalidates_pose_camera_depth_and_geometry():
    current=_plane()
    for key in ('positions','rotations','sizes'):
        current[key]=np.concatenate((current[key],current[key].copy()))
    current['arrays']['top/seg_geom'][2:5,2:5]=1
    cache={}
    for step in range(11):
        following=deepcopy(current)
        following['positions'][1,0]+=.01
        if step == 2:
            following['arrays']['top/depth'][1:3,1:3]=.5  # 静态表面前方出现遮挡。
        elif step == 3:
            following['calibration']['top']['camera_to_world_t'][0]+=.03
        elif step == 4:
            following['sizes'][0,0]*=1.1
        elif step == 5:
            following['arrays']['top/seg_geom'][3:6,3:6]=1
        elif step == 6:
            following['positions'][0,0]+=.02
        elif step == 7:
            following['rotations'][0]=[[0,-1,0],[1,0,0],[0,0,1]]
        elif step == 8:
            following['arrays']['top/depth_valid'][0,:]=False
        elif step == 9:
            following['arrays']['top/depth_valid'][0,:]=True
        expected=project_flow(current,following,'top')
        actual=project_flow(current,following,'top',cache)
        for first,second in zip(expected,actual):
            np.testing.assert_array_equal(first,second)
        current=following


def test_flow_colors_have_fixed_direction_magnitude_and_invalid_rule():
    vectors = np.array([[[12,0],[0,-12],[-12,0],[0,12],[0,0],[np.nan,np.nan]]],np.float32)
    image = flow_image(vectors,12)
    np.testing.assert_array_equal(image[0,0],[255,0,0])
    np.testing.assert_array_equal(image[0,4],[255,255,255])
    np.testing.assert_array_equal(image[0,5],[0,0,0])
    assert len(np.unique(image[0,:4],axis=0)) == 4
    doubled = np.concatenate((vectors,vectors),axis=1)
    np.testing.assert_array_equal(flow_image(doubled,12)[:,:6],image)
    with pytest.raises(ValueError,match='instance_view'):
        load_config(overrides={'export':{'instance_view':'unknown'}})
    with pytest.raises(ValueError,match='max_displacement_px'):
        load_config(overrides={'export':{'flow_display':{'max_displacement_px':0}}})


def test_label_colors_follow_documented_class_table_and_stable_instance_ids():
    labels = np.arange(8,dtype=np.int32).reshape(1,-1)
    expected = [[0,0,0],[61,114,242],[167,242,61],[242,61,220],
                [61,242,212],[242,159,61],[106,61,242],[68,242,61]]
    np.testing.assert_array_equal(labels_image(labels)[0],expected)
    # ID 6 和 7 的球体实例颜色不同；共享 class_id=6 时语义色相同。
    instance = labels_image(np.array([[6,7,8]],np.int32))
    semantic = labels_image(np.array([[6,6,6]],np.int32))
    assert len(np.unique(instance[0],axis=0)) == 3
    np.testing.assert_array_equal(semantic,np.repeat(instance[:,:1],3,axis=1))


@pytest.fixture
def moving_episode(tmp_path):
    cfg = load_config(overrides={
        'storage':{'output':str(tmp_path)},
        'scene':{'clutter':{'enabled':False}},
        'cameras':{'overhead':{'width':96,'height':96}},
        'modalities':{name:{'enabled':False} for name in ('rgb','depth','flow','seg','cube_force','table_force')},
    })
    spec = load_scene(cfg,np.random.default_rng(0))
    model = spec.compile()
    data = mujoco.MjData(model)
    source = tmp_path/'motion.h5'
    with RecordSession(source,cfg,spec,model,0) as session:
        for index in range(3):
            data.time = index/30
            data.qpos[model.jnt_qposadr[model.joint('pusher_x').id]] = index*0.01
            mujoco.mj_forward(model,data)
            session.record(data,'D')
        session.finish('completed')
    return source


def test_real_scene_flow_matches_analytic_projection_and_static_background(moving_episode):
    with EpisodeReader(moving_episode) as reader, FrameResolver(reader) as resolver:
        flow_resolver = FlowResolver(resolver)
        arrays,pair = flow_resolver.resolve(0)
        labels = resolver.resolve(0,{'seg_instance'})[0]['overhead/seg_instance']
        mask = (labels == 5) & arrays['overhead/flow_valid']
        assert mask.any()
        # 解析投影使用未经量化的几何深度，不用训练格式中的有损深度计算期望。
        depth = resolver.geometry(0)['arrays']['overhead/depth']
        expected = np.asarray(pair['calibration']['overhead']['K'])[0,0]*0.01/depth[mask]
        np.testing.assert_allclose(arrays['overhead/flow'][mask,0],expected,rtol=1e-5,atol=1e-5)
        np.testing.assert_allclose(arrays['overhead/flow'][labels == 1],0,atol=1e-5)
        assert pair['to_index'] == 1 and pair['dt_s'] == pytest.approx(1/30)
        # 随机访问末帧后返回早期帧，位移和帧配对仍一致。
        terminal,info = flow_resolver.resolve(-1)
        assert info['to_index'] is None and np.isnan(terminal['overhead/flow']).all()
        repeated,_ = flow_resolver.resolve(0)
        np.testing.assert_array_equal(repeated['overhead/flow'],arrays['overhead/flow'])


def test_export_replaces_default_instance_view_but_preserves_integer_labels(moving_episode,tmp_path):
    output = export_episode(moving_episode,tmp_path/'default',indices=[0,2],video=False,array_format='npy')
    manifest = json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['instance_view'] == 'flow'
    assert manifest['frames'][0]['index'] == 0 and manifest['frames'][0]['flow_pair']['to_index'] == 1
    assert manifest['frames'][1]['flow_pair']['to_index'] is None
    folder = output/'00000000'
    assert (folder/'overhead_flow.png').is_file() and not (folder/'overhead_seg_instance.png').exists()
    assert np.load(folder/'overhead_seg_instance.npy').dtype == np.int32
    assert np.load(folder/'overhead_flow.npy').shape == (96,96,2)
    assert np.load(folder/'overhead_flow_visible.npy').dtype == bool
    metadata = json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    assert metadata['time'] == 0 and metadata['calibration']['overhead']['width'] == 96
    assert metadata['calibration']['overhead']['K'][0][2] == pytest.approx(47.5)
    np.testing.assert_array_equal(manifest['label_coloring']['semantic_rgb']['1'],labels_image(np.array([[1]]))[0,0])
    both = export_episode(moving_episode,tmp_path/'both',indices=[0,2],video_mode='both',save_arrays=False,
                          modalities=['flow','seg_instance','seg_semantic'])
    description = json.loads((both/'manifest.json').read_text(encoding='utf-8'))
    assert set(description['videos']) == {'combined','overhead/flow','overhead/seg_instance','overhead/seg_semantic'}
    for entry in description['videos'].values():
        with imageio.get_reader(both/entry['path']) as reader:
            assert len(list(reader.iter_data())) == 2
    instance = export_episode(moving_episode,tmp_path/'instance',indices=[0],video=False,instance_view='instance',array_format='npy')
    assert (instance/'00000000/overhead_seg_instance.png').exists()
    assert not (instance/'00000000/overhead_flow.npy').exists()


def test_batch_flow_only_uses_original_adjacent_frames(moving_episode,tmp_path):
    report = export_dataset(moving_episode.parent,tmp_path/'batch',indices=[0,2],video=False,
                            modalities=['flow'],progress=None,array_format='npy')
    assert report['completed'] and report['exported'] == 1
    output = tmp_path/'batch/motion'
    manifest = json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['frames'][0]['flow_pair']['to_index'] == 1
    assert manifest['frames'][0]['sources'] == {'overhead/flow':'geometry',
                                               'overhead/flow_valid':'geometry','overhead/flow_visible':'geometry'}
    assert (output/'00000000/overhead_flow.png').is_file()
    assert not (output/'00000000/overhead_depth.npy').exists()
