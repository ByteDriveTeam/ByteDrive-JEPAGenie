"""逐任务验证 Godot 采集、跨后端重建和数值/视频导出。

模块: scripts/verify_godot.py
依赖: config, data, src.world3d, src.reconstruction, vis, numpy, imageio
读取配置: 默认 world3d；命令行仅覆盖验证输出和短回合长度
对外接口: main
说明: 使用真实 MuJoCo、Godot 和 Blender；不会安装依赖或修改原记录。
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import imageio.v2 as imageio
import numpy as np

from config import load_config
from data import EpisodeReader
from src.reconstruction import reconstruct
from src.world3d import collect_world3d
from vis import export_episode


def compare(source,target,indices):
    """检查渲染器之外的全部载荷；RGB 和点云颜色只检查形状、类型及非空。"""
    counts={'physics':0,'arrays':0,'rgb':0}
    with EpisodeReader(source) as original,EpisodeReader(target) as rendered:
        assert original.bundle_id==rendered.bundle_id
        for position,index in enumerate(indices):
            a=original.frame(index)
            b=rendered.frame(position)
            assert a['source_index']==b['source_index']
            assert a['time']==b['time'] and a['calibration']==b['calibration']
            for name in ('state','qacc','qacc_warmstart','bodies','contacts'):
                np.testing.assert_array_equal(a[name],b[name])
                counts['physics']+=1
            names=set(original.archive.array_names(a['source_index']))
            assert names==set(rendered.archive.array_names(b['source_index']))
            for name in names:
                x=original.modality(index,name)
                y=rendered.modality(position,name)
                assert x.shape==y.shape and x.dtype==y.dtype
                if name.endswith('/rgb') or name=='point_cloud/color':
                    assert y.size and y.max()>0
                    counts['rgb']+=1
                else:
                    np.testing.assert_array_equal(x,y)
                    counts['arrays']+=1
    return counts


def main():
    """所有任务共用默认五相机规格；结果附实际后端和对照计数。"""
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--tasks',help='可先用 cloth,rope 检查柔体；默认全部任务')
    parser.add_argument('--seconds',type=float,default=.12)
    parser.add_argument('--skip-blender',action='store_true')
    args=parser.parse_args()
    output=Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    defaults=load_config()
    tasks=args.tasks.split(',') if args.tasks else defaults['world3d']['tasks']
    camera_modes={name:{'modalities':['rgb','depth','seg_semantic','seg_instance']}
                  for name in defaults['world3d']['cameras']}
    cfg=load_config(overrides={'world3d':{'output':str(output/'collection'),'tasks':tasks,
        'quotas':{'expert':0,'expert_mixed':0,'random':1,'failure_limit':0,'retries':0},
        'limits':{task:{'duration_s':args.seconds} for task in tasks},'cameras':camera_modes},
        'storage':{'episode_workers':1}})
    started=time.perf_counter()
    collection=collect_world3d(cfg)
    assert collection['completed']
    result={'collection':collection,'tasks':{},'scope':'Real short random episodes, five default cameras; not full expert-success or long-run acceptance.'}
    for task in tasks:
        source,=Path(collection['output']).glob(task+'/*.h5')
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        with EpisodeReader(source) as reader:
            assert reader.file.attrs['rgb_backend']=='godot'
            assert 'godot_gpu_device' in reader.file.attrs
            indices=[i for i in range(reader.length) if reader.modality(i,'overhead/rgb') is not None]
            assert indices[0]==0 and indices[-1]==reader.length-1
        # 先生成原生 OpenGL 版本，再由同一状态恢复 Godot，覆盖两次方向转换。
        native=reconstruct(source,output/(task+'-opengl.h5'),indices=indices,rgb_backend='opengl')
        restored=reconstruct(native,output/(task+'-godot.h5'),rgb_backend='godot')
        native_counts=compare(source,native,indices)
        godot_counts=compare(native,restored,list(range(len(indices))))
        exported=export_episode(native,output/(task+'-export'),indices=[0,len(indices)-1],
            cfg={'export':{'world3d_rgb_backend':'godot','video_mode':'separate'}},
            modalities=['rgb','depth','seg_semantic','seg_instance','point_cloud'],array_format='both')
        manifest=json.loads((exported/'manifest.json').read_text(encoding='utf-8'))
        assert manifest['completed'] and manifest['rgb_rendering']['backend']=='godot'
        videos=0
        for video in exported.rglob('*.mp4'):
            with imageio.get_reader(video) as decoder:
                assert decoder.count_frames()==2
                assert decoder.get_data(0).size
            videos+=1
        assert videos>=15
        assert hashlib.sha256(source.read_bytes()).hexdigest()==digest
        result['tasks'][task]={'source':str(source),'indices':indices,'opengl':native_counts,
                               'godot':godot_counts,'export':str(exported),'videos_decoded':videos}
        (output/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(task,'collection / reconstruction / export OK',flush=True)
    if not args.skip_blender:
        source=Path(result['tasks'][tasks[0]]['source'])
        path=reconstruct(source,output/'blender-preserved.h5',indices=[0],rgb_backend='blender')
        with EpisodeReader(path) as reader:
            assert reader.file.attrs['rgb_backend']=='blender' and 'blender_gpu_device' in reader.file.attrs
        result['blender']=compare(source,path,[0])
    result['wall_s']=time.perf_counter()-started
    (output/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'tasks':list(result['tasks']),'wall_s':result['wall_s']},indent=2),flush=True)


if __name__=='__main__':
    main()
