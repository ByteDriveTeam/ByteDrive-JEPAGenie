"""测量真实 MuJoCo 的采集、收尾编码、冷重建和已存模态读取。

模块: scripts/profile_pipeline.py
依赖: config, data, src.recording, src.reconstruction, h5py, 标准库
读取配置: 当前默认采集配置；时长和输出目录由 CLI 显式指定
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
    cfg=load_config(overrides={'simulation':{'duration_s':args.duration,'episodes':1},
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

    online=measure('collect',lambda:collect(cfg,progress=None))[0]
    with h5py.File(online['path'],'r') as file:
        report['operations']['collect'].update(metrics=json.loads(file.attrs['metrics']),file_bytes=Path(online['path']).stat().st_size)
    cfg['storage']['output']=str(output/'metadata')
    for setting in cfg['modalities'].values():
        setting['enabled']=False
    metadata=measure('collect_metadata',lambda:collect(cfg,progress=None))[0]
    target=measure('reconstruct',lambda:reconstruct(metadata['path'],output/'reconstructed.h5'))
    with h5py.File(target,'r') as file:
        report['operations']['reconstruct'].update(storage_build_s=json.loads(file.attrs['metrics'])['storage_build_s'],
                                                   file_bytes=target.stat().st_size)

    def read_all():
        with EpisodeReader(online['path']) as reader,FrameResolver(reader) as resolver:
            for index in range(reader.length):
                resolver.resolve(index)
            return reader.length

    report['frames']=measure('read_recorded',read_all)
    report['paths']={'online':online['path'],'metadata':metadata['path'],'reconstruction':str(target)}
    if args.reference is not None:
        import hashlib
        import numpy as np
        reference=json.loads((args.reference/'timing.json').read_text(encoding='utf-8'))
        source=Path(reference['paths']['online'])
        before=hashlib.sha256(source.read_bytes()).hexdigest()
        compared=[]
        with ArrayArchiveReader(source) as original,EpisodeReader(source) as original_scene:
            for label,path in (('online',online['path']),('reconstruction',target)):
                arrays=physics=0
                with ArrayArchiveReader(path) as actual,EpisodeReader(path) as actual_scene:
                    assert actual.indices == original.indices
                    assert actual.settings == original.settings and actual.description == original.description
                    for position,index in enumerate(original.indices):
                        assert actual.array_names(index) == original.array_names(index)
                        for name in original.array_names(index):
                            np.testing.assert_array_equal(original.array(index,name),actual.array(index,name))
                            key=f'frames/{index:08d}/arrays/{name}'
                            np.testing.assert_array_equal(original.file[key][:],actual.file[key][:])
                            arrays+=1
                        for name in ('state','qacc','qacc_warmstart','bodies','contacts'):
                            assert original.physics(index,name).tobytes() == actual.physics(index,name).tobytes()
                            physics+=1
                        first,second=original.metadata(index),actual.metadata(index)
                        for name in ('event','calibration','time','action','terminal','flow_pair'):
                            assert first[name] == second[name],(index,name)
                        assert original_scene.patches(position) == actual_scene.patches(position)
                compared.append({'path':str(path),'kind':label,'modality_arrays':arrays,'physics_arrays':physics,
                                 'exact_decoded_and_encoded':True})
        assert hashlib.sha256(source.read_bytes()).hexdigest() == before
        report['consistency']={'reference':str(source),'source_sha256':before,'source_unchanged':True,'compared':compared}
    (output/'timing.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(output/'timing.json',flush=True)


if __name__ == '__main__':
    main()
