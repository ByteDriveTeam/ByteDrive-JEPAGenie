"""校验源记录身份并读取可复用的独立派生数据，避免重复重建。

模块: src/reconstruction/cache.py
依赖: h5py, json, pathlib
读取配置: 已保存派生文件的 parameters.config（含隐藏目标、3D RGB 后端与质量）和编码精度（忽略包表示）
对外接口: DerivedCache, source_identity, matches_source
"""

import json
from pathlib import Path

import h5py
from data import ArrayArchiveReader
from config import target_is_hidden


def source_identity(reader):
    """源文件不改写；大小、修改时间、资产和已提交帧数共同防止误用旧缓存。"""
    stat = reader.path.stat()
    return {'source': reader.path.name, 'source_bundle': reader.bundle_id,
            'source_bytes': stat.st_size, 'source_mtime_ns': stat.st_mtime_ns,
            'source_frames': reader.length, 'cache_version': 1}


def matches_source(file, reader):
    """只有完整且具有当前身份字段的派生文件允许自动复用。"""
    return bool(file.attrs.get('completed', False)) and all(
        file.attrs.get(key) == value for key, value in source_identity(reader).items())


def _render_parameters(cfg,world3d=False):
    """显示布局、调色和视频编码不影响已缓存的原始数组。"""
    result={'cameras': cfg['cameras'], 'hide_target':target_is_hidden(cfg), 'force': cfg['force'],
            'resolutions': {name: cfg['modalities'][name]['resolution'] for name in ('cube_force', 'table_force')}}
    if world3d:
        from config import load_export_config
        effective=load_export_config(cfg)
        selection=cfg['export'].get('world3d_rgb_backend','recorded')
        settings=effective['world3d']
        backend=settings['rgb_backend'] if selection=='recorded' else selection
        result['world3d']={'selection':selection,'backend':backend,'cameras':settings['cameras']}
        if backend=='godot':
            result['world3d']['settings']=cfg['world3d'].get('godot',settings['godot'])
        elif backend=='blender':
            result['world3d']['settings']=settings['blender_gpu_backend']
    return result


def _numeric_parameters(settings):
    """只比较解码精度；表示、基准、压缩级别和导出格式不改变数值。"""
    return {'rgb_bits':settings.get('rgb_bits',8),'depth_step_m':settings['depth_step_m'],
            'flow_step_px':settings['flow_step_px']}


class DerivedCache:
    """只打开匹配同一源文件和参数的派生缓存；不自动创建或修改文件。"""
    def __init__(self, reader, cfg, paths=None):
        self.files = []
        self.archives = {}
        self.source_indices=reader.source_indices
        self._last_key = None
        self._last_metadata = None
        explicit = paths is not None
        if paths is None:
            paths = sorted(reader.path.parent.glob(reader.path.stem+'.derived-*.h5'))
        try:
            for path in paths:
                file = h5py.File(Path(path), 'r')
                try:
                    parameters=json.loads(file.attrs['parameters'])['config']
                    world3d=reader.file.attrs.get('pipeline')=='world3d'
                    compatible = (matches_source(file, reader) and
                                  _render_parameters(parameters,world3d) == _render_parameters(cfg,world3d))
                    if compatible and file.attrs.get('array_archive_version') == 3:
                        from config import load_export_config
                        compatible=(_numeric_parameters(json.loads(file.attrs['settings'])) ==
                                    _numeric_parameters(load_export_config(cfg)['storage']['numeric_export']))
                except (KeyError, ValueError, TypeError):
                    compatible = False
                if compatible:
                    self.files.append(file)
                    if file.attrs.get('array_archive_version') == 3:
                        self.archives[file.filename]=ArrayArchiveReader(file.filename)
                else:
                    file.close()
                    if explicit:
                        raise ValueError(f'指定派生文件未完成或不匹配当前源记录和参数: {path}')
        except BaseException:
            self.close()
            raise

    def read(self, index, name,*,lazy=False):
        """返回 (array, metadata) 或 None；同一帧的标定/诊断只解析一次。"""
        index=self.source_indices[index]
        group_path = f'frames/{index:08d}'
        for file in self.files:
            archive=self.archives.get(file.filename)
            if archive is not None:
                if index not in archive.index_set:
                    continue
                value=archive.array(index,name,missing_ok=True,lazy=lazy)
                if value is None:
                    continue
                metadata=archive.metadata(index)
                return value,{'calibration':metadata['calibration'],'diagnostics':metadata['force_diagnostics'],
                                                 'flow_pair':metadata.get('flow_pair')}
            path = group_path+'/'+name
            if path not in file:
                continue
            key = (file.filename, index)
            if key != self._last_key:
                group = file[group_path]
                self._last_metadata = {key: json.loads(group.attrs[key]) for key in ('calibration', 'diagnostics')}
                self._last_key = key
            return file[path][:], self._last_metadata
        return None

    def close(self):
        for archive in self.archives.values():
            archive.close()
        self.archives.clear()
        for file in self.files:
            file.close()
        self.files.clear()

    def rgb_attributes(self,backend):
        """返回已核对来源和参数的缓存所记录的真实渲染元信息。"""
        for file in self.files:
            if file.attrs.get('rgb_backend')==backend:
                return {key:value for key,value in file.attrs.items() if key.startswith(backend+'_')}
        return {}
