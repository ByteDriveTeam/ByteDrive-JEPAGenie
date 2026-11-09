"""管理采集、检查、重建、导出命令；业务实现通过包公共接口调用。

模块: src/cli.py
依赖: config, src.recording, src.reconstruction, data, vis, 标准库
读取配置: CLI 显式覆盖及统一 YAML
对外接口: main
"""

import argparse
import json
from config import load_config,project_path


def _indices(text):
    if text is None:
        return None
    return [int(value) for value in text.split(',')]


def main(argv=None):
    """CLI 入口；失败保留 traceback 以方便追溯真实原因。"""
    parser=argparse.ArgumentParser(description='MuJoCo Push T 多模态采集和精确帧重建')
    sub=parser.add_subparsers(dest='command',required=True)
    collect_parser=sub.add_parser('collect')
    collect_parser.add_argument('--config')
    collect_parser.add_argument('--output')
    collect_parser.add_argument('--seed',type=int)
    collect_parser.add_argument('--episodes',type=int)
    collect_parser.add_argument('--duration',type=float)
    collect_parser.add_argument('--mode',choices=['random','feedback','plugin'])
    collect_parser.add_argument('--metadata-only',action='store_true')
    for command in ('inspect','reconstruct','export'):
        child=sub.add_parser(command)
        child.add_argument('episode')
        if command != 'inspect':
            child.add_argument('--output')
            child.add_argument('--frames',help='逗号分隔的输出帧号')
        if command == 'reconstruct':
            child.add_argument('--config',help='覆盖相机/力图参数')
            child.add_argument('--modalities',help='rgb,depth,seg_semantic,seg_instance,cube_force,table_force；seg 同时选择两种分割')
        if command == 'export':
            child.add_argument('--no-video',action='store_true')
            child.add_argument('--preview-only',action='store_true',help='仅生成视频、三张综合预览及清单')
    args=parser.parse_args(argv)
    if args.command == 'collect':
        from src.recording import collect
        overrides={}
        simulation={key:getattr(args,key) for key in ('seed','episodes') if getattr(args,key) is not None}
        if args.duration is not None:
            simulation['duration_s']=args.duration
        if simulation:
            overrides['simulation']=simulation
        if args.mode:
            overrides['controller']={'mode':args.mode}
        if args.output:
            overrides['storage']={'output':args.output}
        if args.metadata_only:
            overrides['modalities']={name:{'enabled':False} for name in ('rgb','depth','seg','cube_force','table_force')}
        print(json.dumps(collect(load_config(args.config,overrides)),ensure_ascii=False,indent=2))
    elif args.command == 'inspect':
        from data import EpisodeReader
        with EpisodeReader(project_path(args.episode)) as reader:
            summary={key:str(value) for key,value in reader.file.attrs.items() if key not in ('config',)}
            summary.update(frames=reader.length,modalities=reader.modality_names(),randomization=reader.description['randomization'],
                           entities=reader.description['entities'],
                           semantic_classes={str(value['class_id']):value.get('class_name',str(value['class_id']))
                                             for value in reader.description['entities'].values()},
                           file_bytes=reader.path.stat().st_size,asset_bytes=(reader.path.parent/'assets'/(reader.bundle_id+'.zip')).stat().st_size)
            print(json.dumps(summary,ensure_ascii=False,indent=2))
    elif args.command == 'reconstruct':
        from src.reconstruction import reconstruct
        cfg=None
        if args.config:
            # 基于采集配置递归覆盖，不能以当前默认值覆盖旧记录参数。
            from data import EpisodeReader
            import yaml
            from config import merge_config
            with EpisodeReader(project_path(args.episode)) as reader:
                cfg=reader.cfg
            cfg=merge_config(cfg,yaml.safe_load(project_path(args.config).read_text(encoding='utf-8')))
        print(reconstruct(project_path(args.episode),project_path(args.output) if args.output else None,cfg,
                          args.modalities.split(',') if args.modalities else None,_indices(args.frames)))
    else:
        from vis import export_episode
        print(export_episode(project_path(args.episode),args.output,_indices(args.frames),False if args.no_video else None,not args.preview_only))


if __name__ == '__main__':
    main()
