"""导出紧凑数值包或兼容 NPY，以及组合或独立模态视频。

模块: vis/export.py
依赖: numpy, Pillow, imageio, data, src.reconstruction, config, vis.presentation
读取配置: export
对外接口: export_episode
"""

import json
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from PIL import Image
import imageio.v2 as imageio
from config import project_path, load_export_config, merge_config
from data import EpisodeReader,ArrayArchiveWriter
from src.reconstruction import FrameResolver, FlowResolver
from .presentation import heatmap, labels_image, DepthDisplay, modality_images, compose_preview


def _video_description(name, image, relative, settings):
    entry = {'path': relative, 'width': image.shape[1], 'height': image.shape[0],
             'fps': settings['video_fps'], 'codec': settings['video_codec'],
             'pixel_format': settings['video_pixel_format'], 'overlays': False}
    if name.startswith('force/'):
        component = name.rsplit('/',1)[1]
        entry.update(source_array=name.rsplit('/',1)[0], channel={'fn':0,'fu':1,'fv':2}[name.rsplit('/',1)[1]],
                     representation='force_colormap', units='N/cell',
                     display_range=[0,settings['force_scale_n']] if component == 'fn' else [-settings['force_scale_n'],settings['force_scale_n']])
    elif name.endswith('/depth'):
        entry.update(source_array=name, representation='normalized_depth_'+settings['depth_display']['palette'], units='m')
    elif name.endswith('/seg_semantic'):
        entry.update(source_array=name.rsplit('/',1)[0]+'/seg_class', representation='semantic_palette')
    elif name.endswith('/seg_instance'):
        entry.update(source_array=name, representation='instance_palette')
    elif name.endswith('/flow'):
        entry.update(source_array=name, representation='forward_flow_hsv', units='pixels/recorded_frame_interval',
                     channels=['du_right','dv_down'], max_displacement_px=settings['flow_display']['max_displacement_px'],
                     valid_mask=name+'_valid', visible_mask=name+'_visible')
    else:
        entry.update(source_array=name, representation='rgb')
    return entry


def export_episode(path,output=None,indices=None,video=None,save_arrays=True,derived_paths=None,
                   cfg=None,video_mode=None,modalities=None,instance_view=None,array_format=None):
    """导出数值及显示视频；compact 量化 RGB/深度/光流，npy 保持原值。

    原始米制深度/整数标签保存在 HDF5 或 NPY，彩色视频是显示映射。
    数据参数以记录配置为基础，显示选项读取当前默认值；cfg 为显式覆盖。
    默认用几何光流替换实例显示，保留实例数值；显式 modalities 精确选择。
    """
    with EpisodeReader(path) as reader:
        cfg = load_export_config(reader.cfg, cfg)
        if video_mode is not None:
            cfg = merge_config(cfg, {'export': {'video_mode': video_mode}})
        if instance_view is not None:
            cfg = merge_config(cfg, {'export': {'instance_view': instance_view}})
        settings = cfg['export']
        numeric = cfg['storage']['numeric_export'].copy()
        if array_format is not None:
            if array_format not in ('compact','npy','both'):
                raise ValueError('array_format 必须为 compact/npy/both')
            numeric['format']=array_format
        explicit_modalities = modalities is not None
        requested = set(modalities) if explicit_modalities else {'rgb','depth','seg_semantic','seg_instance','cube_force','table_force'}
        if not explicit_modalities and settings['instance_view'] in ('flow','both'):
            requested.add('flow')
        include_flow = 'flow' in requested
        requested.discard('flow')
        enabled_video = settings['video'] if video is None else video
        mode = settings['video_mode']
        if not enabled_video and not save_arrays:
            raise ValueError('必须至少启用视频或数值数组导出')
        selected = list(range(reader.length)) if indices is None else [i if i >= 0 else reader.length+i for i in indices]
        if not selected:
            raise ValueError('没有可导出的输出帧')
        if any(not 0 <= i < reader.length for i in selected):
            raise IndexError('导出帧号超出回合范围')
        root=project_path(output) if output else project_path(settings['output'])/Path(path).stem
        root.mkdir(parents=True,exist_ok=True)
        if (root/'manifest.json').exists():
            raise FileExistsError(f'拒绝覆盖已导出目录: {root}')
        depth_display = DepthDisplay(settings)
        writers = {}
        manifest={'episode':Path(path).name,'bundle_id':reader.bundle_id,'frames':[],
                  'force_scale_n':settings['force_scale_n'],'depth_range_m':settings['depth_range_m'],
                  'entities':reader.description['entities'],
                  'semantic_classes':{str(value['class_id']):value.get('class_name',str(value['class_id']))
                                      for value in reader.description['entities'].values()},
                  'video_mode': mode, 'videos': {}, 'layout': settings['layout'],
                  'depth_display': {**settings['depth_display'], 'ranges_m': depth_display.ranges},
                  'instance_view':settings['instance_view'],
                  'flow':{'direction':'i_to_i_plus_1', 'units':'pixels/recorded_frame_interval',
                          'channels':['du_right','dv_down'], 'last_frame':'NaN with false masks',
                          'visibility':'nearest pixel geometry and depth consistency; raster approximation',
                          'display':settings['flow_display']} if include_flow else None,
                  'label_coloring':{'rule':'HSV((id * 0.618033988749895) % 1, 0.75, 0.95), RGB rounded to uint8; 0 is black',
                                    'semantic_rgb':{str(i):labels_image(np.array([[i]],np.int32))[0,0].tolist()
                                                    for i in {0,*(entity['class_id'] for entity in reader.description['entities'].values())}},
                                    'instance_rgb':{str(i):labels_image(np.array([[i]],np.int32))[0,0].tolist()
                                                    for i in {0,*(entity['id'] for entity in reader.description['entities'].values())}}},
                  'camera_config': cfg['cameras'], 'completed': False}
        manifest['numeric_export']={**numeric,'path':'arrays.h5' if save_arrays and numeric['format'] in ('compact','both') else None}

        def append_video(name, image, relative):
            if name not in writers:
                target = (root/relative).resolve()
                if not target.is_relative_to(root.resolve()):
                    raise ValueError('视频路径必须位于导出目录内')
                target.parent.mkdir(parents=True, exist_ok=True)
                writers[name] = imageio.get_writer(target, fps=settings['video_fps'],
                    codec=settings['video_codec'], quality=settings['video_quality'],
                    pixelformat=settings['video_pixel_format'], macro_block_size=1,
                    output_params=['-threads', str(settings['video_threads'])])
                manifest['videos'][name] = _video_description(name, image, relative, settings)
                if name == 'combined':
                    manifest['videos'][name].update(representation='combined_preview', overlays=True)
                    manifest['videos'][name].pop('source_array')
            writers[name].append_data(image)

        with FrameResolver(reader,cfg,derived_paths=derived_paths) as resolver,ExitStack() as numeric_stack:
            description={key:manifest[key] for key in ('episode','bundle_id','entities','semantic_classes','label_coloring','camera_config','flow')}
            archive=numeric_stack.enter_context(ArrayArchiveWriter(root/'arrays.h5',numeric,description)) if save_arrays and numeric['format'] in ('compact','both') else None
            flow_resolver = FlowResolver(resolver) if include_flow else None
            try:
                for index in selected:
                    arrays,sources,diagnostics=resolver.resolve(index,requested)
                    frame=resolver.last_frame
                    calibration = getattr(resolver,'calibration',{})
                    flow_pair = None
                    if flow_resolver is not None:
                        generated,flow_pair = flow_resolver.resolve(index)
                        arrays.update(generated)
                        sources.update({name:'geometry' for name in generated})
                        calibration = flow_pair['calibration']
                    images = modality_images(arrays, depth_display, settings['force_scale_n'],
                        tangential=enabled_video and mode in ('separate', 'both'),
                        flow_scale=settings['flow_display']['max_displacement_px'])
                    if not explicit_modalities and settings['instance_view'] == 'flow':
                        images = {name:image for name,image in images.items() if not name.endswith('/seg_instance')}
                    directory=root/f'{index:08d}'
                    if save_arrays:
                        metadata={'time':float(frame['time']),'action':frame['action'],
                            'terminal':bool(frame['terminal']),'event':frame['event'],'patch':frame['patch'],'calibration':calibration,
                            'sources':sources,'force_diagnostics':diagnostics,'depth_display_ranges_m':depth_display.ranges,
                            'flow_pair':{key:value for key,value in flow_pair.items() if key != 'calibration'} if flow_pair else None}
                        physics={key:frame[key] for key in ('state','qacc','qacc_warmstart','bodies','contacts')}
                        if archive is not None:
                            baselines=resolver.depth_baselines(index,numeric['baseline_classes']) if any(name.endswith('/depth') for name in arrays) else None
                            archive.write(index,arrays,physics,metadata,baselines)
                        if numeric['format'] in ('npy','both'):
                            directory.mkdir(exist_ok=False)
                            for key,value in physics.items():
                                np.save(directory/(key+'.npy'),value,allow_pickle=False)
                            (directory/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
                            for name,value in arrays.items():
                                stem=name.replace('/','_')
                                np.save(directory/(stem+'.npy'),value,allow_pickle=False)
                                display_name = name.rsplit('/',1)[0]+'/seg_semantic' if name.endswith('/seg_class') else name+'/fn' if name.startswith('force/') else name
                                if display_name in images:
                                    Image.fromarray(images[display_name]).save(directory/(stem+'.png'))
                    if enabled_video and mode in ('combined', 'both'):
                        canvas = compose_preview(images, cfg, frame, reader.description['surfaces'])
                        if index in (selected[0],selected[len(selected)//2],selected[-1]):
                            canvas.save(root/f'preview_{index:08d}.png')
                        append_video('combined', np.asarray(canvas), 'preview.mp4')
                    if enabled_video and mode in ('separate', 'both'):
                        for name, image in images.items():
                            append_video(name, image, 'videos/'+name+'.mp4')
                    entry = {'index':index,'time':float(frame['time']),'sources':sources}
                    if flow_pair is not None:
                        entry['flow_pair'] = {key:value for key,value in flow_pair.items() if key != 'calibration'}
                    manifest['frames'].append(entry)
            finally:
                for writer in writers.values():
                    writer.close()
        manifest['completed'] = True
        if archive is not None:
            size=(root/'arrays.h5').stat().st_size
            manifest['numeric_export'].update(original_array_bytes=archive.original_bytes,file_bytes=size,
                                               compression_ratio=archive.original_bytes/size if size else None)
        (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        return root
