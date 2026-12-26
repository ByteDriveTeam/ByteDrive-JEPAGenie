"""管理采集、重建、导出、离线标准化、训练、验证及潜变量采样命令。

模块: src/cli.py
依赖: config, src.recording, src.reconstruction, src.training（训练命令延迟导入）, data, vis, PyYAML, 标准库
读取配置: CLI 显式覆盖及统一 YAML
对外接口: main
"""

import argparse
from contextlib import nullcontext, redirect_stdout
import json
import os
import sys
from config import load_config,project_path
from config.checks.world3d_world_model import STAGE_COUNT


def _indices(text):
    if text is None:
        return None
    return [int(value) for value in text.split(',')]


def _physics_options(args):
    simulation={}
    if args.physics_backend is not None:
        simulation['physics_backend']=args.physics_backend
    cuda={key:value for key,value in (('device',args.cuda_device),('batch_size',args.batch_size)) if value is not None}
    if cuda:
        simulation['cuda']=cuda
    return simulation


def main(argv=None):
    """CLI 入口；失败保留 traceback 以方便追溯真实原因。"""
    parser=argparse.ArgumentParser(description='MuJoCo Push T 多模态采集、重建与因果世界模型训练')
    sub=parser.add_subparsers(dest='command',required=True)
    collect_parser=sub.add_parser('collect')
    collect_parser.add_argument('--config')
    collect_parser.add_argument('--output')
    collect_parser.add_argument('--seed',type=int)
    collect_parser.add_argument('--episodes',type=int)
    collect_parser.add_argument('--workers',type=int,help='独立回合进程数，覆盖 storage.episode_workers')
    collect_parser.add_argument('--duration',type=float)
    collect_parser.add_argument('--mode',choices=['random','feedback','plugin'])
    collect_parser.add_argument('--metadata-only',action='store_true')
    world_parser=sub.add_parser('collect-3d',help='采集双臂任务和工作区点云')
    world_parser.add_argument('--config')
    world_parser.add_argument('--output')
    world_parser.add_argument('--seed',type=int)
    world_parser.add_argument('--workers',type=int,help='并行任务数，覆盖 storage.episode_workers')
    world_parser.add_argument('--tasks',help='逗号分隔的任务名')
    world_parser.add_argument('--rgb-backend',choices=['godot','opengl','blender'],help='3D RGB 渲染后端')
    for collector in (collect_parser,world_parser):
        collector.add_argument('--physics-backend',choices=['cpu','cuda'])
        collector.add_argument('--batch-size',type=int,help='同一 CUDA 设备的并行回合数')
        collector.add_argument('--cuda-device',type=int,help='CUDA 设备编号')
    for command in ('stats', 'train'):
        child = sub.add_parser(command)
        child.add_argument('--config')
        if command == 'stats':
            child.add_argument('--output', help='标准化JSON及同名共享投影表的输出位置')
        else:
            child.add_argument('--resume')
            child.add_argument('--device')
            child.add_argument('--max-steps', type=int)
    child = sub.add_parser('train-3dws-encoder-decoder', help='训练 3DWS 彩色点云自编码器')
    child.add_argument('--config')
    child.add_argument('--data')
    child.add_argument('--output')
    child.add_argument('--device')
    child.add_argument('--total-steps', type=int)
    child.add_argument('--max-steps', type=int)
    child.add_argument('--resume', help='检查点路径或 latest')
    for command, fields in (
        ('prepare-3dws-world-model', ('data', 'encoder-checkpoint', 'cache')),
        ('train-3dws-world-model', ('manifest', 'output')),
    ):
        child = sub.add_parser(command)
        for name in ('config', 'device', *fields):
            child.add_argument(f'--{name}')
        if command == 'train-3dws-world-model':
            child.add_argument('--stage', type=int, choices=range(1, STAGE_COUNT + 1), required=True)
            child.add_argument('--total-steps', type=int)
            child.add_argument('--max-steps', type=int)
            checkpoint = child.add_mutually_exclusive_group()
            checkpoint.add_argument('--resume', help='同一阶段的检查点路径或 latest')
            checkpoint.add_argument('--init-from', help='上一阶段检查点，仅继承模型权重')
    child = sub.add_parser('validate')
    child.add_argument('checkpoint')
    child.add_argument('--device', default='auto')
    child.add_argument('--data', help='迁移数据目录；使用检查点内冻结的验证划分')
    child = sub.add_parser('sample')
    child.add_argument('checkpoint')
    child.add_argument('episode')
    child.add_argument('--block', type=int, required=True, help='从0计数的当前三帧块')
    child.add_argument('--actions', required=True, help='按前一块/当前块/预测块顺序给出9个逗号分隔动作')
    child.add_argument('--output', required=True)
    child.add_argument('--device', default='auto')
    child.add_argument('--seed', type=int)
    child.add_argument('--samples', type=int)
    for command in ('inspect','reconstruct','export'):
        child=sub.add_parser(command)
        child.add_argument('episode', help='原始回合文件；export 也支持数据集目录')
        if command != 'inspect':
            child.add_argument('--output')
            child.add_argument('--frames',help='逗号分隔的输出帧号')
            child.add_argument('--rgb-backend',choices=['recorded','godot','opengl','blender'],
                               help='3D RGB 来源；默认 recorded，其他值按原曝光重渲染')
        if command == 'reconstruct':
            child.add_argument('--config',help='覆盖相机、力图或 scene.hide_target 数据生成参数')
            child.add_argument('--modalities',help='旧回合可选相机和力模态；3D 回合另可选 point_cloud、robot 或具体数组路径')
        if command == 'export':
            child.add_argument('--workers',type=int,help='目录批量导出的独立回合进程数')
            child.add_argument('--config',help='覆盖布局、深度显示、相机或 scene.hide_target 的 YAML')
            child.add_argument('--no-video',action='store_true')
            child.add_argument('--preview-only',action='store_true',help='只生成视频及清单；组合模式另有三张综合预览')
            child.add_argument('--array-format',choices=['compact','npy','both'],help='紧凑数值包（默认）、兼容逐帧 NPY/PNG，或两者')
            child.add_argument('--derived',action='append',help='显式复用指定派生 HDF5，可重复指定；默认自动查找同目录标准命名缓存')
            child.add_argument('--video-mode',choices=['combined','separate','both'],help='组合视频、独立模态视频，或同时导出')
            child.add_argument('--instance-view',choices=['flow','instance','both'],help='默认实例显示替换为光流，也可恢复实例或同时显示')
            child.add_argument('--modalities',help='选择可视化模态。3D 回合可选 point_cloud 和 robot/finger_contact_field')
    args=parser.parse_args(argv)
    if args.command == 'train-3dws-encoder-decoder':
        from src.training.world3d.encoder_decoder import train
        key = 'world3d_encoder_decoder'
        overrides = {name: getattr(args, name) for name in ('data', 'output', 'device', 'total_steps', 'max_steps')
                     if getattr(args, name) is not None}
        settings = load_config(args.config, {key: overrides})[key]
        result = train(settings, args.resume)
        if os.environ.get("RANK", "0") == "0":
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.command in ('prepare-3dws-world-model', 'train-3dws-world-model'):
        from src.training.world3d.world_model import prepare, train
        key = 'world3d_world_model'
        names = ('data', 'encoder_checkpoint', 'cache', 'manifest', 'output', 'device', 'total_steps', 'max_steps')
        overrides = {name: value for name in names if (value := getattr(args, name, None)) is not None}
        settings = load_config(args.config, {key: overrides})[key]
        result = (prepare(settings) if args.command == 'prepare-3dws-world-model'
                  else train(settings, args.stage, args.resume, args.init_from))
        if args.command == 'prepare-3dws-world-model' or os.environ.get("RANK", "0") == "0":
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.command in ('stats', 'train', 'validate', 'sample'):
        if args.command in ('stats', 'train'):
            overrides = {}
            for argument, field in (('output', 'statistics'), ('device', 'device'), ('max_steps', 'max_steps')):
                value = getattr(args, argument, None)
                if value is not None:
                    overrides[field] = value
            cfg = load_config(args.config, {'training': overrides} if overrides else None)
            if args.command == 'stats':
                from data import prepare_statistics
                report = prepare_statistics(cfg)
                print(json.dumps({'statistics': cfg['training']['statistics'],
                                  'identity': report['identity'], 'episodes': report['episodes']},
                                 ensure_ascii=False, indent=2))
            else:
                from src.training import train
                print(json.dumps(train(cfg, args.resume), ensure_ascii=False, indent=2))
        elif args.command == 'validate':
            from src.training import validate_checkpoint
            print(json.dumps(validate_checkpoint(args.checkpoint, args.device, args.data),
                             ensure_ascii=False, indent=2))
        else:
            from src.training import sample_episode
            print(json.dumps(sample_episode(args.checkpoint, args.episode, args.block,
                                           args.actions.split(','), args.output, args.device,
                                           args.seed, args.samples), ensure_ascii=False, indent=2))
        return
    if args.command == 'collect-3d':
        from src.world3d import collect_world3d
        overrides={}
        world={}
        if args.rgb_backend is not None:
            world['rgb_backend']=args.rgb_backend
        if args.tasks is not None:
            world['tasks']=args.tasks.split(',')
        if args.output is not None:
            world['output']=args.output
        if world:
            overrides['world3d']=world
        simulation=_physics_options(args)
        if args.seed is not None:
            simulation['seed']=args.seed
        if simulation:
            overrides['simulation']=simulation
        if args.workers is not None:
            overrides['storage']={'episode_workers':args.workers}
        cfg=load_config(args.config,overrides)
        with redirect_stdout(sys.stderr) if cfg['simulation']['physics_backend']=='cuda' else nullcontext():
            report=collect_world3d(cfg,progress=lambda line:print(line,file=sys.stderr))
        print(json.dumps(report,ensure_ascii=False,indent=2))
        if not report['completed']:
            raise SystemExit(2)
    elif args.command == 'collect':
        from src.recording import collect
        overrides={}
        simulation=_physics_options(args)
        simulation.update({key:getattr(args,key) for key in ('seed','episodes') if getattr(args,key) is not None})
        if args.duration is not None:
            simulation['duration_s']=args.duration
        if simulation:
            overrides['simulation']=simulation
        if args.mode:
            overrides['controller']={'mode':args.mode}
        storage={}
        if args.output:
            storage['output']=args.output
        if args.workers is not None:
            storage['episode_workers']=args.workers
        if storage:
            overrides['storage']=storage
        if args.metadata_only:
            overrides['modalities']={name:{'enabled':False} for name in ('rgb','depth','flow','seg','cube_force','table_force')}
        cfg=load_config(args.config,overrides)
        with redirect_stdout(sys.stderr) if cfg['simulation']['physics_backend']=='cuda' else nullcontext():
            results=collect(cfg)
        print(json.dumps(results,ensure_ascii=False,indent=2))
    elif args.command == 'inspect':
        from data import EpisodeReader
        with EpisodeReader(project_path(args.episode)) as reader:
            summary={key:str(value) for key,value in reader.file.attrs.items() if key not in ('config',)}
            summary.update(frames=reader.length,modalities=reader.modality_names(),randomization=reader.description['randomization'],
                           entities=reader.description['entities'],
                           semantic_classes={str(value['class_id']):value.get('class_name',str(value['class_id']))
                                             for value in reader.description['entities'].values()},
                           file_bytes=reader.path.stat().st_size,asset_bytes=len(reader.bundle_bytes))
            print(json.dumps(summary,ensure_ascii=False,indent=2))
    elif args.command == 'reconstruct':
        from src.reconstruction import reconstruct
        cfg=None
        if args.config:
            import yaml
            cfg=yaml.safe_load(project_path(args.config).read_text(encoding='utf-8'))
            if not isinstance(cfg,dict):
                parser.error('--config 必须包含 YAML 配置映射')
        print(reconstruct(project_path(args.episode),project_path(args.output) if args.output else None,cfg,
                          args.modalities.split(',') if args.modalities else None,_indices(args.frames),
                          rgb_backend=args.rgb_backend))
    else:
        from vis import export_episode, export_dataset
        cfg = None
        if args.config:
            import yaml
            cfg = yaml.safe_load(project_path(args.config).read_text(encoding='utf-8'))
            if not isinstance(cfg, dict):
                parser.error('--config 必须包含 YAML 配置映射')
        source = project_path(args.episode)
        if args.rgb_backend is not None:
            cfg=cfg or {}
            cfg.setdefault('export',{})['world3d_rgb_backend']=args.rgb_backend
        options = dict(indices=_indices(args.frames), video=False if args.no_video else None,
                       save_arrays=not args.preview_only, cfg=cfg, video_mode=args.video_mode,
                       modalities=args.modalities.split(',') if args.modalities else None, instance_view=args.instance_view,
                       array_format=args.array_format)
        if source.is_dir():
            if args.derived:
                parser.error('目录批量导出不接受 --derived；各回合会自动复用其同目录匹配缓存')
            if args.output is None:
                parser.error('目录批量导出需要 --output 指定目标目录')
            report = export_dataset(source, args.output, **options,workers=args.workers, progress=lambda text: print(text, file=sys.stderr))
            print(json.dumps(report, ensure_ascii=False, indent=2))
            if not report['completed']:
                raise SystemExit(1)
        else:
            if args.workers is not None:
                parser.error('--workers 用于目录批量导出')
            print(export_episode(source, args.output, **options,
                                 derived_paths=[project_path(path) for path in args.derived] if args.derived else None))


if __name__ == '__main__':
    main()
