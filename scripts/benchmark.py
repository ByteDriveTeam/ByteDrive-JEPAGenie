"""独立测量固定种子下的反馈成功率，不渲染或写入大型样本。

模块: scripts/benchmark.py
依赖: config, src.scene, src.physics, src.control, numpy, mujoco
读取配置: simulation, scene, controller, randomization
对外接口: run_benchmark, main
"""

import argparse
from copy import deepcopy
import json
import time
import numpy as np
import mujoco
from config import load_config,project_path
from src.scene import load_scene
from src.physics import advance
from src.control import make_controller,apply_action,task_metrics


def run_benchmark(cfg,count=20):
    """评估初始单目标成功率；关闭探索混合，不执行覆盖采集的持续换目标。"""
    cfg=deepcopy(cfg)
    if 'exploration_probability' in cfg['controller']:
        cfg['controller']['exploration_probability']=0
    rows=[]
    for seed in range(cfg['simulation']['seed'],cfg['simulation']['seed']+count):
        t=time.perf_counter(); streams=np.random.SeedSequence(seed).spawn(2)
        spec=load_scene(cfg,np.random.default_rng(streams[0])); model=spec.compile(); data=mujoco.MjData(model)
        advance(model,data,round(cfg['simulation']['settle_s']*cfg['simulation']['physics_hz']))
        data.time=0.; policy=make_controller(cfg,np.random.default_rng(streams[1])); success=0
        limit=round(cfg['simulation']['duration_s']*cfg['simulation']['frame_hz'])
        for index in range(limit+1):
            mujoco.mj_fwdPosition(model,data); mujoco.mj_fwdVelocity(model,data)
            metrics=task_metrics(model,data,spec.task)
            passed=metrics['distance'] <= cfg['controller']['success_distance'] and metrics['speed'] <= cfg['controller']['success_speed']
            success=success+1 if passed else 0
            if success >= cfg['controller']['success_frames']:
                break
            if index == limit:
                break
            action=policy.choose(model,data,spec.task)
            apply_action(model,data,spec.task,action)
            advance(model,data,cfg['simulation']['physics_hz']//cfg['simulation']['frame_hz'])
        row={'seed':seed,'success':success >= cfg['controller']['success_frames'],'distance':metrics['distance'],
             'simulation_s':float(data.time),'wall_s':time.perf_counter()-t,'randomization':spec.randomization}
        rows.append(row)
        print(json.dumps({k:v for k,v in row.items() if k != 'randomization'}),flush=True)
    return {'successes':sum(row['success'] for row in rows),'count':count,'rows':rows}


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--count',type=int,default=20); parser.add_argument('--config'); parser.add_argument('--output',required=True)
    args=parser.parse_args(); result=run_benchmark(load_config(args.config),args.count)
    path=project_path(args.output); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
