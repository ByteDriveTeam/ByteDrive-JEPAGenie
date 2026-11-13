"""测量真实 MuJoCo 的采集、收尾编码、冷重建和已存模态读取。

模块: scripts/profile_pipeline.py
依赖: config, data, src.recording, src.reconstruction, h5py, 标准库
读取配置: 当前默认采集配置；时长、回合数和输出目录由 CLI 显式指定
对外接口: main
说明: 支持实现快照交替计时和载荷一致性对照；剖析与普通计时分开。
"""

import argparse
import cProfile
import json
import os
from pathlib import Path
import platform
import pstats
import sys
import time


def main():
    """每次测量使用新目录，保留全部源回合、计时和可选剖析证据。"""
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--duration',required=True,type=float)
    parser.add_argument('--episodes',type=int,default=1,help='连续采集回合数，用于测量跨回合重叠吞吐')
    parser.add_argument('--implementation',type=Path)
    parser.add_argument('--profile',action='store_true')
    parser.add_argument('--reference',type=Path,help='另一轮输出目录；计时后逐项核对数组、编码载荷和物理状态')
    args=parser.parse_args()
    implementation=(args.implementation or Path(__file__).resolve().parents[1]).resolve()
    sys.path.insert(0,str(implementation))
    from config import load_config
    from data import EpisodeReader,ArrayArchiveReader
    from src.recording import collect
    from src.reconstruction import FrameResolver,reconstruct
    import h5py
    import mujoco

    output=Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    cfg=load_config(overrides={'simulation':{'duration_s':args.duration,'episodes':args.episodes},
                               'storage':{'output':str(output/'online')}})
    report={'implementation':str(implementation),'duration_s':args.duration,'profiled':args.profile,
            'python':platform.python_version(),'mujoco':mujoco.__version__,'cpu_count':os.cpu_count(),
            'cameras':cfg['cameras'],'operations':{}}

    def measure(name,operation):
        profiler=cProfile.Profile() if args.profile else None
        started=time.perf_counter()
        if profiler:
            profiler.enable()
        result=operation()
        if profiler:
            profiler.disable()
        elapsed=time.perf_counter()-started
        item={'wall_s':elapsed}
        if profiler:
            profiler.dump_stats(output/(name+'.prof'))
            stats=pstats.Stats(profiler)
            item['hotspots']=[{'file':key[0],'line':key[1],'function':key[2],
                               'calls':value[1],'self_s':value[2],'cumulative_s':value[3]}
                              for key,value in sorted(stats.stats.items(),key=lambda item:item[1][3],reverse=True)[:45]]
        report['operations'][name]=item
        print(f'{name}: {elapsed:.3f} s',flush=True)
        return result

    online=measure('collect',lambda:collect(cfg,progress=None))
    def storage_metrics(paths):
        items=[]
        for path in paths:
            with h5py.File(path,'r') as file:
                items.append({'path':str(path),'metrics':json.loads(file.attrs['metrics']),
                              'file_bytes':Path(path).stat().st_size})
        return {'episodes':items,'file_bytes':sum(item['file_bytes'] for item in items)}
    report['operations']['collect'].update(storage_metrics([item['path'] for item in online]))
    cfg['storage']['output']=str(output/'metadata')
    for setting in cfg['modalities'].values():
        setting['enabled']=False
    metadata=measure('collect_metadata',lambda:collect(cfg,progress=None))
    targets=measure('reconstruct',lambda:[reconstruct(item['path'],output/f'reconstructed_{index:06d}.h5')
                                         for index,item in enumerate(metadata)])
    report['operations']['reconstruct'].update(storage_metrics(targets))

    def read_all():
        count=0
        for item in online:
            with EpisodeReader(item['path']) as reader,FrameResolver(reader) as resolver:
                for index in range(reader.length):
                    resolver.resolve(index)
                count+=reader.length
        return count

    report['frames']=measure('read_recorded',read_all)
    report['episodes']=args.episodes
    report['paths']={'online':online[0]['path'],'metadata':metadata[0]['path'],'reconstruction':str(targets[0])}
    report['episode_paths']=[{'online':a['path'],'metadata':b['path'],'reconstruction':str(c)}
                             for a,b,c in zip(online,metadata,targets)]
    if args.reference is not None:
        import hashlib
        import numpy as np
        reference=json.loads((args.reference/'timing.json').read_text(encoding='utf-8'))
        compared=[]
        references=reference.get('episode_paths',[reference['paths']])
        assert len(references) == len(online)
        for previous,current in zip(references,report['episode_paths']):
            source=Path(previous['online'])
            before=hashlib.sha256(source.read_bytes()).hexdigest()
            with ArrayArchiveReader(source) as original,EpisodeReader(source) as original_scene:
                for label in ('online','reconstruction'):
                    path=current[label];arrays=physics=identical_packets=0
                    with ArrayArchiveReader(path) as actual,EpisodeReader(path) as actual_scene:
                        assert actual.indices == original.indices
                        # 固定编码可以改变包表示，但精度、解码结果和物理契约必须不变。
                        precision=lambda values:{key:value for key,value in values.items()
                                                 if key not in ('depth_encoding','flow_encoding')}
                        assert precision(actual.settings) == precision(original.settings)
                        assert actual.description == original.description
                        for position,index in enumerate(original.indices):
                            assert actual.array_names(index) == original.array_names(index)
                            for name in original.array_names(index):
                                np.testing.assert_array_equal(original.array(index,name),actual.array(index,name))
                                key=f'frames/{index:08d}/arrays/{name}'
                                identical_packets+=int(np.array_equal(original.file[key][:],actual.file[key][:]))
                                arrays+=1
                            for name in ('state','qacc','qacc_warmstart','bodies','contacts'):
                                assert original.physics(index,name).tobytes() == actual.physics(index,name).tobytes()
                                physics+=1
                            first,second=original.metadata(index),actual.metadata(index)
                            for name in ('event','calibration','time','action','terminal','flow_pair'):
                                assert first[name] == second[name],(index,name)
                            assert original_scene.patches(position) == actual_scene.patches(position)
                    compared.append({'path':str(path),'kind':label,'modality_arrays':arrays,'physics_arrays':physics,
                                     'exact_decoded':True,'identical_packets':identical_packets})
            assert hashlib.sha256(source.read_bytes()).hexdigest() == before
            compared[-1].update(source=str(source),source_sha256=before,source_unchanged=True)
        report['consistency']={'reference':str(args.reference),'compared':compared}
    (output/'timing.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(output/'timing.json',flush=True)


if __name__ == '__main__':
    main()
