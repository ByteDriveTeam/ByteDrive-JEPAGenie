"""验证隐藏目标仅保留元数据，并贯穿采集、补齐、缓存、导出和外部场景。

模块: tests/test_target_visibility.py
依赖: pytest, numpy, mujoco, config, data, src, vis, 标准库
读取配置: scene.hide_target 及测试采集/输出配置
对外接口: —
"""

from copy import deepcopy
from pathlib import Path
from xml.etree.ElementTree import fromstring,tostring,SubElement

import mujoco
import numpy as np
import pytest

from config import load_config,load_export_config,merge_config,target_is_hidden
from data import EpisodeReader,ArrayArchiveReader,canonical_array
from src.recording import collect,RecordSession
from src.reconstruction import FrameResolver,reconstruct
from src.scene import load_scene
from src.sensors import CameraSuite
from vis import export_episode,export_dataset


@pytest.fixture
def episodes(tmp_path):
    cfg=load_config(overrides={'simulation':{'seed':2,'duration_s':.2},
        'scene':{'hide_target':False,'clutter':{'enabled':False}},'controller':{'mode':'random','goal_resample_s':.1},
        'storage':{'output':str(tmp_path/'visible')},
        'cameras':{'overhead':{'width':96,'height':96},'tilted':{'width':80,'height':64,'position':[.4,-.5,1.2]}},
        'modalities':{'table_force':{'resolution':[16,16]},'cube_force':{'resolution':[8,8]}}})
    visible=Path(collect(cfg,progress=None)[0]['path'])
    cfg['scene']['hide_target']=True
    cfg['storage']['output']=str(tmp_path/'hidden')
    hidden=Path(collect(cfg,progress=None)[0]['path'])
    cfg['storage']['output']=str(tmp_path/'metadata')
    for setting in cfg['modalities'].values():
        setting['enabled']=False
    metadata=Path(collect(cfg,progress=None)[0]['path'])
    return visible,hidden,metadata


def test_hidden_collection_and_metadata_synthesis_match_without_target_pixels(episodes,tmp_path):
    visible,hidden,metadata=episodes
    derived=reconstruct(metadata)
    exported=export_episode(metadata,tmp_path/'export',video=False,array_format='both')/'arrays.h5'
    with EpisodeReader(visible) as shown,EpisodeReader(hidden) as unseen,FrameResolver(unseen) as resolver:
        assert shown.length == unseen.length == 7
        assert any((shown.modality(i,'overhead/seg_class') == 3).any() for i in range(shown.length))
        for i in range(unseen.length):
            first,second=shown.frame(i),unseen.frame(i)
            assert first['event'] == second['event'] and 'goal' in second['event']
            for name in ('state','qacc','qacc_warmstart','bodies','contacts'):
                assert first[name].tobytes() == second[name].tobytes()
            for camera in unseen.cfg['cameras']:
                assert not (unseen.modality(i,camera+'/seg_class') == 3).any()
                assert not (unseen.modality(i,camera+'/seg_instance') == 3).any()
            snapshot=resolver.geometry(i)
            for camera in unseen.cfg['cameras']:
                assert not np.isin(snapshot['arrays'][camera+'/seg_geom'],np.flatnonzero(resolver.cameras.target_geoms)).any()
        ordinary=resolver.depth_baselines(0,['table','walls'])
        with_target=resolver.depth_baselines(0,['table','walls','target'])
        for name in ordinary:
            np.testing.assert_array_equal(ordinary[name],with_target[name])
        with CameraSuite(unseen.model(),unseen.cfg['cameras'],unseen.description['entities']) as raw:
            assert raw.hide_target is True  # 独立模型资产也保留隐藏分组。
    with ArrayArchiveReader(hidden) as original:
        for path in (derived,exported):
            with EpisodeReader(path) as reader,ArrayArchiveReader(path) as actual:
                assert target_is_hidden(reader.cfg)
                for i in original.indices:
                    assert actual.array_names(i) == original.array_names(i)
                    for name in original.array_names(i):
                        np.testing.assert_array_equal(original.array(i,name),actual.array(i,name))
                        key=f'frames/{i:08d}/arrays/{name}'
                        np.testing.assert_array_equal(original.file[key][:],actual.file[key][:])
    assert not (np.load(tmp_path/'export/00000000/overhead_seg_class.npy') == 3).any()


def test_overrides_invalidate_recorded_images_and_caches_in_export_and_batch(episodes,tmp_path):
    visible,hidden,_=episodes
    visible_cache=reconstruct(visible)
    with EpisodeReader(visible) as reader,EpisodeReader(hidden) as reference:
        cfg=load_export_config(reader.cfg,{'scene':{'hide_target':True}})
        with pytest.raises(ValueError,match='不匹配'):
            FrameResolver(reader,cfg,derived_paths=[visible_cache])
        with FrameResolver(reader,cfg) as resolver:
            arrays,sources,_=resolver.resolve(0)
            for name,value in arrays.items():
                np.testing.assert_array_equal(value,reference.modality(0,name))
                assert sources[name] == ('recorded' if name.startswith('force/') else 'reconstructed')
        hidden_cache=reconstruct(visible,cfg=cfg)
        with FrameResolver(reader,cfg,derived_paths=[hidden_cache]) as resolver:
            _,sources,_=resolver.resolve(0)
            assert all(source == 'cached' for name,source in sources.items() if not name.startswith('force/'))
    # 直接导出已有全模态回合与批量路径都不能复用带目标的旧图像。
    export=export_episode(visible,tmp_path/'override-export',cfg={'scene':{'hide_target':True}},video=False)/'arrays.h5'
    report=export_dataset(visible.parent,tmp_path/'batch',cfg={'scene':{'hide_target':True}},video=False,progress=None)
    assert report['completed'] and report['exported'] == 1
    batch=tmp_path/'batch'/visible.stem/'arrays.h5'
    for path in (export,batch):
        with EpisodeReader(path) as reader:
            assert target_is_hidden(reader.cfg)
            assert not (reader.modality(0,'overhead/seg_class') == 3).any()
    with EpisodeReader(hidden) as reader,EpisodeReader(visible) as reference:
        cfg=load_export_config(reader.cfg,{'scene':{'hide_target':False}})
        with FrameResolver(reader,cfg) as resolver:
            arrays,_,_=resolver.resolve(0)
            for name,value in arrays.items():
                np.testing.assert_array_equal(value,reference.modality(0,name))


def test_external_target_children_metadata_and_runtime_camera_changes(tmp_path):
    cfg=load_config(overrides={'scene':{'clutter':{'enabled':False}},'cameras':{'overhead':{'width':96,'height':96}},
        'modalities':{'cube_force':{'enabled':False},'table_force':{'enabled':False}}})
    spec=load_scene(cfg,np.random.default_rng(np.random.SeedSequence(2).spawn(3)[0]))
    xml=fromstring(spec.xml)
    marker=xml.find(".//body[@name='target']");marker.set('name','waypoint')
    geom=marker.find('geom');marker.remove(geom)
    SubElement(marker,'body',name='marker_child').append(geom)
    spec.xml=tostring(xml,encoding='unicode')
    spec.entities['waypoint']={**spec.entities.pop('target'),'id':23,'class_id':19,'class_name':'waypoint','role':'target'}
    cfg['scene']['hide_target']=True  # 外部工厂的模型仍为可见 group=1，核心采集层负责隐藏。
    model=spec.compile();data=mujoco.MjData(model);groups=model.geom_group.copy()
    path=tmp_path/'external.h5';expected=[];goals=[]
    with CameraSuite(model,cfg['cameras'],spec.entities,hide_target=False) as shown,RecordSession(path,cfg,spec,model,2) as session:
        for index in range(2):
            data.time=index/30
            model.cam_pos[model.camera('overhead').id,0]+=.01
            spec.task['goal'][0]+=.02
            model.body_pos[model.body('waypoint').id,:2]=spec.task['goal']
            mujoco.mj_forward(model,data)
            goals.append(list(spec.task['goal']))
            expected.append(shown.render(data,{'rgb','depth','seg'}))
            session.record(data,'STOP')
            np.testing.assert_array_equal(groups,model.geom_group)
        session.finish('external')
    with EpisodeReader(path) as reader:
        cfg=load_export_config(reader.cfg,{'scene':{'hide_target':False}})
        with FrameResolver(reader,cfg) as resolver:
            assert resolver.camera_parameters_compatible and not resolver.camera_compatible
            for index in (1,0):
                assert reader.frame(index)['event']['goal'] == goals[index]
                assert not (reader.modality(index,'overhead/seg_class') == 19).any()
                assert not (reader.modality(index,'overhead/seg_instance') == 23).any()
                actual,_,_=resolver.resolve(index,{'rgb','depth','seg'})
                for name,value in expected[index].items():
                    np.testing.assert_array_equal(actual[name],canonical_array(name,value,reader.archive.settings))


def test_hide_target_boolean_and_legacy_data_policy(monkeypatch):
    import config
    cfg=load_config(overrides={'scene':{'hide_target':False}})
    assert not target_is_hidden(cfg)
    old=deepcopy(cfg);del old['scene']['hide_target']
    current=deepcopy(cfg);current['scene']['hide_target']=True
    monkeypatch.setattr(config,'load_config',lambda:deepcopy(current))
    assert not target_is_hidden(load_export_config(old))
    assert target_is_hidden(load_export_config(old,{'scene':{'hide_target':True}}))
    assert target_is_hidden(merge_config(old,{'scene':{'hide_target':True}}))
    assert 'hide_target' not in old['scene']
    from config.schema import validate_config
    for value in (0,1,'true',None):
        invalid=deepcopy(cfg);invalid['scene']['hide_target']=value
        with pytest.raises(ValueError,match='hide_target'):
            validate_config(invalid)
