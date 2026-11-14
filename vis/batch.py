"""递归发现数据集中的原始回合，按源文件路径批量导出可视化。

模块: vis/batch.py
依赖: h5py, config, vis.export, src.execution, 标准库
读取配置: export 及每个回合保存的数据配置
对外接口: export_dataset
说明: 支持有界独立回合进程；失败逐项记录，不改写源数据和已有回合输出。
"""

import json
import os
from pathlib import Path

import h5py

from config import project_path,load_config
from src.execution import episode_map
from .export import export_episode


def export_dataset(directory, output, indices=None, video=None, save_arrays=True,
                   cfg=None, video_mode=None, modalities=None, progress=print, instance_view=None,array_format=None,workers=None):
    """按相对子目录和无扩展名源文件名导出，返回批次清单字典。

    directory/output 为数据集与目标目录；相对路径基于项目根目录。
    其余导出选项与 export_episode 相同，cfg 对各回合独立应用。
    跳过 partial、派生缓存及其他格式的 HDF5。损坏或导出失败的回合
    记入 batch_manifest.json，继续后续回合；已有输出仍拒绝覆盖。
    输入目录无 HDF5 时抛出 FileNotFoundError，路径冲突抛出 ValueError。
    """
    source_root = project_path(directory)
    output_root = project_path(output)
    if not source_root.is_dir():
        raise NotADirectoryError(f'数据集目录不存在: {source_root}')
    if source_root == output_root:
        raise ValueError('目标目录不能与数据集目录相同')
    nested_output = output_root.is_relative_to(source_root)
    candidates = []
    for parent, children, files in os.walk(source_root):
        # 输出允许位于数据集内部，但其内容不能再次成为本批次输入。
        children[:] = sorted(name for name in children
                             if not nested_output or not (Path(parent) / name).resolve().is_relative_to(output_root))
        candidates.extend(Path(parent) / name for name in sorted(files)
                          if os.path.splitext(name)[1].lower() in ('.h5', '.hdf5'))
    if not candidates:
        raise FileNotFoundError(f'数据集目录中没有 HDF5 文件: {source_root}')
    report = {'input': str(source_root), 'output': str(output_root), 'completed': False,
              'exported': 0, 'failed': 0, 'skipped': 0, 'episodes': [], 'skipped_files': []}
    tasks = []
    destinations = set()
    for source in candidates:
        relative = source.relative_to(source_root)
        entry = {'source': relative.as_posix(), 'output': relative.with_suffix('').as_posix()}
        reason = None
        try:
            if source.stem.lower().endswith('.partial'):
                reason = '未完成的 partial 记录'
            else:
                with h5py.File(source, 'r') as file:
                    if 'source_bundle' in file.attrs and 'parameters' in file.attrs:
                        reason = '派生缓存'
                    elif 'bundle_id' not in file.attrs:
                        reason = '派生缓存' if 'source_bundle' in file.attrs else '非原始回合 HDF5'
                    elif not file.attrs.get('completed', False):
                        reason = '未完成的回合'
        except Exception as error:
            entry.update(status='failed', error=f'{type(error).__name__}: {error}')
        if reason:
            report['skipped_files'].append({'source': relative.as_posix(), 'reason': reason})
            report['skipped'] += 1
            continue
        target = (output_root / relative.with_suffix('')).resolve()
        if not target.is_relative_to(output_root):
            raise ValueError(f'回合输出必须位于目标目录内: {target}')
        if target in destinations:
            raise ValueError(f'多个源文件映射到相同输出目录: {target}')
        destinations.add(target)
        tasks.append((source, target, entry))
    if not tasks:
        raise FileNotFoundError(f'数据集中没有可导出的原始回合（已排除缓存和未完成记录）: {source_root}')
    output_root.mkdir(parents=True, exist_ok=True)
    # 帧选择等迭代器要固定下来，不能在首个回合消费后使后续回合变空。
    selected = list(indices) if indices is not None else None
    names = list(modalities) if modalities is not None else None
    if workers is None:
        workers=(cfg or {}).get('export',{}).get('episode_workers',load_config()['export']['episode_workers'])
    if type(workers) is not int or workers < 1:
        raise ValueError('export episode workers 必须为正整数')
    options=dict(indices=selected,video=video,save_arrays=save_arrays,cfg=cfg,video_mode=video_mode,
                 modalities=names,instance_view=instance_view,array_format=array_format)
    entries=[None]*len(tasks)
    def jobs():
        for number,(source,target,entry) in enumerate(tasks,1):
            if progress:
                progress(f'[{number}/{len(tasks)}] {entry["source"]} -> {entry["output"]}')
            yield source,target,entry,options
    for index,entry in episode_map(_export_episode,jobs(),min(workers,len(tasks))):
        entries[index]=entry
        report['exported' if entry['status'] == 'exported' else 'failed'] += 1
        if progress and entry['status'] == 'failed':
            progress(f'  失败: {entry["error"]}')
    report['episodes']=entries
    report['completed'] = report['failed'] == 0
    (output_root / 'batch_manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def _export_episode(job):
    """回合资源全部在当前进程创建/关闭，失败仅影响本回合清单。"""
    source,target,entry,options=job
    if entry.get('status') != 'failed':
        try:
            export_episode(source,target,**options)
            entry['status']='exported'
        except Exception as error:
            entry.update(status='failed',error=f'{type(error).__name__}: {error}')
    return entry
