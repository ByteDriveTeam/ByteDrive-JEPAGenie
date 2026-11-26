"""验证双臂采集配额、点云裁剪及多相机回合契约。"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from config import load_config, project_path
from data import EpisodeReader
from src.reconstruction import reconstruct
from src.world3d import collect_world3d
from src.world3d import collector
from src.world3d.points import SurfaceCloud
from src.world3d.tasks import TaskPolicy


def test_cloud_uses_current_geometry_and_workspace():
    model=mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <body pos=".14 0 0"><freejoint/><geom type="sphere" size=".025" rgba="1 0 0 1"/></body>
      <flexcomp name="cloth" type="grid" dim="2" count="4 4 1" spacing=".03 .03 .03"
                pos="0 0 .03" rgba="0 1 0 1"><edge equality="true"/></flexcomp>
    </worldbody></mujoco>
    """)
    data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    cloud=SurfaceCloud(model,data,[-.09,-.09,0],[.09,.09,.09],.006,1000)
    first,first_color=cloud.sample(data)
    np.testing.assert_allclose(first[:,2],.03)
    assert np.all(first_color[:,1]==255)
    data.qpos[:3]=[.055,0,.035]
    data.qpos[7+2]+=0.013
    mujoco.mj_forward(model,data)
    points,colors=cloud.sample(data)
    np.testing.assert_array_equal(points,cloud.sample(data)[0])
    assert points.dtype==np.float32 and colors.dtype==np.uint8
    assert points.shape==colors.shape and np.all(points>=np.array([-.09,-.09,0]))
    assert np.all(points<=np.array([.09,.09,.09]))
    assert np.any(colors[:,0]==255) and np.max(points[colors[:,1]==255,2])>.03


def test_quota_caps_failures_keeps_random_and_counts_published_frames(tmp_path,monkeypatch):
    cfg=load_config(overrides={'world3d':{'quotas':{
        'expert':1,'expert_mixed':1,'random':1,'retries':2,'failure_limit':1}}})
    outcomes=iter([False,False,True,False,True,False])
    publications=[]

    class Writer:
        def finish(self,status,result):
            publications.append(result['group'])

    def attempt(cfg,task,group,seed,path,capacity):
        success=next(outcomes)
        result={'status':'success' if success else 'timeout','simulated_frames':5,
                'frames':5,'quota_eligible':success}
        if not success and group!='random' and not capacity:
            return None,{**result,'discarded':True}
        result['group']=group if success or group=='random' else 'failure'
        return Writer(),result

    monkeypatch.setattr(collector,'_attempt',attempt)
    result=collector._collect_task(cfg,'cloth',tmp_path)
    assert not result['unmet']
    assert result['total_frames']==20 and result['simulated_frames']==30
    assert result['groups']['expert']['discarded']==1
    assert result['groups']['expert_mixed']['discarded']==1
    assert publications==['failure','expert','expert_mixed','random']


def test_random_preferences_hold_for_twenty_frames_and_preserve_direction():
    settings=load_config()['world3d']
    lower,upper=np.asarray([settings['limits']['pusht'][key] for key in ('lower','upper')])
    position=np.array([[-.168,-.054,.106],[.152,-.054,.106]])
    control=SimpleNamespace(model=None,data=None,lower=lower,upper=upper,safe_lower=lower+.004,
                            safe_upper=upper-.004,park=position.copy(),
                            positions=lambda:position,grips=[None,None])
    draws=[]

    class RecordedRng:
        def __init__(self):
            self.generator=np.random.default_rng(11)

        def __getattr__(self,name):
            return getattr(self.generator,name)

        def choice(self,count,*,p):
            self.last_probabilities=p.copy()
            choice=self.generator.choice(count,p=p)
            draws.append(int(choice))
            return choice

    rng=RecordedRng()
    policy=TaskPolicy(control,{'name':'pusht','workspace':[lower,upper],
                               'goal_xy':[.055,-.055],'goal_yaw':0.},'random',rng,settings)
    blocks=[]
    for index in range(60):
        if index%20==0:
            start=position.copy()
        commands=policy.choose(index,{})
        event=policy.random_action
        probabilities=np.asarray(event['probabilities'])
        np.testing.assert_array_equal(probabilities,rng.last_probabilities)
        assert event['block_start']==index-index%20 and event['choice']==draws[-1]
        assert 1<probabilities.max()/probabilities.min()<=1.30
        if index%20==0:
            blocks.append(event['probabilities'])
        else:
            assert event['probabilities']==blocks[-1]
        target=np.stack([command.position for command in commands])
        assert np.all(target>=policy.random_lower) and np.all(target<=policy.random_upper)
        displacement=target-position
        position+=displacement/np.maximum(1,np.linalg.norm(displacement,axis=1,keepdims=True)/.0036)
        if index%20==19:
            assert len(set(draws[-20:]))>1
            assert np.linalg.norm(position-start)>.015
    assert len(draws)==60 and len({tuple(block) for block in blocks})==3


def test_real_episode_multicamera_and_numeric_copy(tmp_path):
    default=load_config()['world3d']
    if not (project_path(default['robot_assets'])/'aloha.xml').is_file():
        pytest.skip('需要 README 指定的 ALOHA 资产')
    cameras={name:{'modalities':[]} for name in default['cameras']}
    cameras['overhead'].update(width=64,height=48,every=2,modalities=['depth'])
    cameras['wrist_left'].update(width=56,height=40,near=.023,far=.38,every=3,modalities=['rgb'])
    cfg=load_config(overrides={'world3d':{'output':str(tmp_path),'tasks':['cloth'],
        'max_points':512,'point_spacing_m':.012,'limits':{'cloth':{'duration_s':.08}},
        'quotas':{'expert':0,'expert_mixed':0,'random':1,'failure_limit':0},'cameras':cameras}})
    report=collect_world3d(cfg,progress=None)
    assert report['completed'] and report['total_frames']==5
    path,=Path(report['output']).glob('cloth/*.h5')
    with EpisodeReader(path) as reader:
        assert reader.file.attrs['group']=='random'
        assert reader.length==report['total_frames']
        assert reader.frame(-1)['terminal'] and not reader.frame(-1)['event']['action_valid']
        assert reader.frame(0)['event']['random_action']['block_start']==0
        assert 'random_action' not in reader.frame(-1)['event']
        assert reader.modality(0,'wrist_left/rgb').shape==(40,56,3)
        assert reader.modality(1,'wrist_left/rgb') is None
        assert reader.modality(0,'overhead/depth').shape==(48,64)
        assert reader.frame(1)['calibration']['wrist_left']['near']==.023
        assert reader.modality(0,'robot/cartesian_action').shape==(2,10)
        xyz=reader.modality(0,'point_cloud/xyz')
        target=reconstruct(path,tmp_path/'points.h5',names=['point_cloud','robot'],indices=[0])
    with EpisodeReader(target) as result:
        np.testing.assert_array_equal(result.modality(0,'point_cloud/xyz'),xyz)
        assert result.modality(0,'wrist_left/rgb') is None
