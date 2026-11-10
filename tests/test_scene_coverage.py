"""验证全桌面采样、交互布局、持续探索及动态目标的精确重建。

模块: tests/test_scene_coverage.py
依赖: numpy, mujoco, pytest, config, src, data
读取配置: scene.sampling, scene.clutter, controller, simulation
对外接口: —
"""

from copy import deepcopy

import mujoco
import numpy as np
import pytest

from config import load_config
from data import EpisodeReader
from src.control import make_controller
from src.physics import restore
from src.recording import collect
from src.reconstruction import FrameResolver
from src.scene import load_scene


def test_sampling_covers_table_and_all_initial_shapes_fit_without_overlap():
    cfg = load_config()
    starts,goals,path_counts = [],[],[]
    for seed in range(100):
        spec = load_scene(cfg,np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[0]))
        start=np.asarray(spec.randomization['start']); goal=np.asarray(spec.task['goal'])
        yaw=spec.randomization['t_yaw']
        rotation=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        margin=cfg['scene']['sampling']['boundary_margin']
        bound=cfg['scene']['table_size']/2-margin
        for box in spec.task['t_boxes']:
            vertices=(np.asarray(box['center'][:2])+np.asarray(box['half_size'][:2])*
                      [[1,1],[1,-1],[-1,1],[-1,-1]]) @ rotation.T
            assert np.all(np.abs(vertices+start) <= bound+1e-12)
            assert np.all(np.abs(vertices+goal) <= bound+1e-12)
        assert np.linalg.norm(goal-start) >= cfg['scene']['sampling']['minimum_goal_distance']
        assert np.all(np.abs(spec.randomization['pusher_start'])+spec.task['pusher_half'] <= bound+1e-12)
        starts.append(start);goals.append(goal)
        path_counts.append(sum(obj['placement_region']=='path' for obj in spec.randomization['clutter']))
        if seed in (0,1,13,50,99):
            model=spec.compile();data=mujoco.MjData(model);mujoco.mj_forward(model,data)
            assert not any(contact.dist < -1e-9 for contact in data.contact[:data.ncon])
    for values in (np.asarray(starts),np.asarray(goals)):
        assert np.all(values.min(axis=0) < -0.30) and np.all(values.max(axis=0) > 0.30)
        assert len(set(map(tuple,values > 0))) == 4
    assert np.mean(path_counts) >= 3
    assert max(np.linalg.norm(np.asarray(goals)-starts,axis=1)) > 0.6


def test_legacy_sampler_and_clear_layout_keep_old_random_sequence():
    cfg=load_config(overrides={'scene':{'sampling':{'mode':'legacy'},'clutter':{'placement':'clear',
        'sphere_count':3,'box_count':3,'sphere_radius':[0.018,0.030],'box_size':[0.035,0.060]}}})
    historical=deepcopy(cfg)
    del historical['scene']['sampling']
    for key in ('placement','path_fraction','path_band'):
        del historical['scene']['clutter'][key]
    a=load_scene(cfg,np.random.default_rng(9))
    b=load_scene(historical,np.random.default_rng(9))
    assert a.xml == b.xml and a.randomization == b.randomization
    assert np.max(np.abs(a.randomization['start'])) <= cfg['scene']['initial_jitter']
    assert 0.16 <= np.linalg.norm(np.asarray(a.task['goal'])-a.randomization['start']) <= 0.26


def test_random_and_feedback_exploration_use_reproducible_sustained_actions():
    for mode in ('random','feedback'):
        cfg=load_config(overrides={'controller':{'mode':mode,'action_hold_s':[0.2,0.2],
                                                 'exploration_probability':1.0}})
        first=make_controller(cfg,np.random.default_rng(0))
        second=make_controller(cfg,np.random.default_rng(0))
        sequence=[first.choose(None,None,{}) for _ in range(60)]
        assert sequence == [second.choose(None,None,{}) for _ in range(60)]
        assert len(set(sequence)) >= 2
        assert all(len(set(sequence[index:index+6])) == 1 for index in range(0,60,6))
    legacy=load_config(overrides={'controller':{'exploration_probability':0}})
    policy=make_controller(legacy,np.random.default_rng(0))
    assert policy.mode == 'approach'


def test_goal_changes_are_frame_aligned_and_reconstruct_exactly(tmp_path):
    cfg=load_config(overrides={
        'simulation':{'duration_s':0.3},'controller':{'mode':'random','goal_resample_s':0.1},
        'storage':{'output':str(tmp_path/'full')},'cameras':{'overhead':{'width':64,'height':64}},
        'modalities':{'cube_force':{'enabled':False},'table_force':{'enabled':False}},
    })
    first=collect(cfg,progress=None)[0]
    metadata=deepcopy(cfg)
    metadata['storage']['output']=str(tmp_path/'metadata')
    for spec in metadata['modalities'].values():
        spec['enabled']=False
    second=collect(metadata,progress=None)[0]
    assert first['status'] == second['status'] == 'duration'
    assert first['frames'] == second['frames'] == 10
    assert first['goal_changes'] == second['goal_changes'] == 2
    with EpisodeReader(first['path']) as a,EpisodeReader(second['path']) as b,FrameResolver(b) as resolver:
        for index in (6,0,3,9):
            fa,fb=a.frame(index),b.frame(index)
            for key in ('state','qacc','qacc_warmstart','bodies','contacts'):
                np.testing.assert_array_equal(fa[key],fb[key])
            assert fa['event'] == fb['event']
            if index in (3,6):
                assert fb['event']['goal_changed']
                assert fb['event']['goal_change_reason'] == 'periodic'
                assert 'body_pos' in fb['patch']
            # 直接 restore 应从资产基线应用累计补丁；FrameResolver 内部自动执行基线复位。
            model=b.model()
            data=restore(model,fb,b.patches(index))
            np.testing.assert_allclose(data.xpos[model.body('target').id,:2],fb['event']['goal'],atol=1e-12)
            arrays,_,_=resolver.resolve(index,{'rgb','depth','seg'})
            for name,value in arrays.items():
                np.testing.assert_array_equal(value,a.modality(index,name))
            target=data.xipos[model.body('t').id,:2]
            assert fb['event']['metrics']['distance'] == pytest.approx(np.linalg.norm(target-fb['event']['goal']))


def test_success_is_event_by_default_but_can_still_end_task(tmp_path):
    cfg=load_config(overrides={
        'simulation':{'duration_s':0.1},
        'controller':{'mode':'random','success_distance':2.,'success_speed':1000.,'success_frames':1},
        'storage':{'output':str(tmp_path/'coverage')},
        'modalities':{name:{'enabled':False} for name in ('rgb','depth','flow','seg','cube_force','table_force')},
    })
    coverage=collect(cfg,progress=None)[0]
    assert coverage['status'] == 'duration' and coverage['frames'] == 4
    assert coverage['goals_reached'] == 4 and coverage['goal_changes'] == 3
    cfg['simulation']['end_on_success']=True
    cfg['storage']['output']=str(tmp_path/'task')
    task=collect(cfg,progress=None)[0]
    assert task['status'] == 'success' and task['frames'] == 1
    assert task['goal_changes'] == 0


@pytest.mark.parametrize('override',[
    {'scene':{'sampling':{'mode':'unknown'}}},
    {'scene':{'sampling':{'boundary_margin':0.4}}},
    {'scene':{'sampling':{'pusher_near_probability':1.1}}},
    {'scene':{'clutter':{'path_fraction':-0.1}}},
    {'controller':{'exploration_probability':1.1}},
    {'controller':{'action_hold_s':[0.6,0.2]}},
    {'simulation':{'end_on_success':'false'}},
])
def test_coverage_config_rejects_invalid_ranges(override):
    with pytest.raises(ValueError):
        load_config(overrides=override)
