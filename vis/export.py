"""按需导出数值与视频，复用同设置载荷并跳过无消费者的显示图。

模块: vis/export.py
依赖: numpy, Pillow, imageio, data, src.reconstruction, config, vis.presentation, vis.world3d
读取配置: export、scene.hide_target 及记录中的数据配置
对外接口: export_episode
"""

import json
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from PIL import Image
import imageio.v2 as imageio
from config import project_path, load_export_config, merge_config, target_is_hidden
from data import EpisodeReader,ArrayArchiveWriter,frame_metadata
from data.array_archive import DeferredValues
from src.reconstruction import FrameResolver
from .presentation import heatmap, labels_image, DepthDisplay, modality_images, compose_preview, compose_world3d_preview
from .world3d import World3DDisplay


def _video_description(name, image, relative, settings):
    entry = {'path': relative, 'width': image.shape[1], 'height': image.shape[0],
             'fps': settings['video_fps'], 'codec': settings['video_codec'],
             'pixel_format': settings['video_pixel_format'], 'overlays': False}
    if name==World3DDisplay.point_view:
        entry.update(source_arrays=[World3DDisplay.point_position,World3DDisplay.point_color],
                     representation='workspace_point_cloud')
    elif name==World3DDisplay.contact_view:
        scale=settings['finger_contact_scale_n']
        entry.update(source_array=World3DDisplay.contact_field,representation='finger_pad_force_field',
                     units='N/cell',channels=['Fn','Fu','Fv'],display_range=[[0,scale],[-scale,scale],[-scale,scale]],
                     overlays=True)
    elif name.startswith('force/'):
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
    """导出数值及显示视频；compact 按配置量化，npy 保存当前解码值。

    原始米制深度/整数标签保存在 HDF5 或 NPY，彩色视频是显示映射。
    数据参数以记录配置为基础，显示选项读取当前默认值；cfg 为显式覆盖。
    默认用几何光流替换实例显示，保留实例数值；显式 modalities 精确选择。
    """
    rgb_requested=(cfg or {}).get('export',{}).get('world3d_rgb_backend','recorded')
    with EpisodeReader(path,allow_world3d_render_upgrade=rgb_requested!='recorded') as reader:
        world3d=reader.file.attrs.get('pipeline')=='world3d'
        if rgb_requested!='recorded' and not world3d:
            raise ValueError('RGB 后端重渲染只支持 3DWS 回合')
        explicit_fps='video_fps' in (cfg or {}).get('export',{})
        cfg = load_export_config(reader.cfg, cfg)
        if video_mode is not None:
            cfg = merge_config(cfg, {'export': {'video_mode': video_mode}})
        if instance_view is not None:
            cfg = merge_config(cfg, {'export': {'instance_view': instance_view}})
        settings = cfg['export']
        if world3d and not explicit_fps:
            settings['video_fps']=reader.cfg['simulation']['frame_hz']
        cameras=(reader.description['task'].get('cameras',cfg['world3d']['cameras'])
                 if world3d else cfg['cameras'])
        numeric = cfg['storage']['numeric_export'].copy()
        if array_format is not None:
            if array_format not in ('compact','npy','both'):
                raise ValueError('array_format 必须为 compact/npy/both')
            numeric['format']=array_format
        explicit_modalities = modalities is not None
        requested=(set(modalities) if explicit_modalities else None if world3d else
                   {'rgb','depth','seg_semantic','seg_instance','cube_force','table_force'})
        if not world3d and not explicit_modalities and settings['instance_view'] in ('flow','both'):
            requested.add('flow')
        include_flow = requested is not None and 'flow' in requested
        enabled_video = settings['video'] if video is None else video
        needs_images=enabled_video or (save_arrays and numeric['format'] in ('npy','both'))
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
                  'camera_config': cameras, 'hide_target':target_is_hidden(cfg), 'completed': False}
        if world3d:
            manifest.update(pipeline='world3d',workspace=reader.description['task']['workspace'])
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
                elif name==World3DDisplay.point_view and not world_display.has_colors:
                    manifest['videos'][name]['source_arrays']=[World3DDisplay.point_position]
            writers[name].append_data(image)

        with FrameResolver(reader,cfg,derived_paths=derived_paths,
                           world3d_rgb_backend=settings.get('world3d_rgb_backend','recorded')) as resolver,ExitStack() as numeric_stack:
            world_display=None
            world_tiles={}
            if world3d and needs_images:
                names=resolver.world3d_modality_names(requested)
                world_display=World3DDisplay(reader,names,cameras,settings['point_cloud_view_size'],depth_display,
                                              finger_contact_scale_n=settings['finger_contact_scale_n'],
                                              sample_modality=resolver.world3d_display_modality)
                if enabled_video and not (world_display.has_points or world_display.camera_paths or world_display.contact_chart):
                    raise ValueError('没有可显示的 3D 点云、相机或指端力模态')
            context=reader.archive_context(cfg)
            archive=numeric_stack.enter_context(ArrayArchiveWriter(root/'arrays.h5',numeric,**context,
                encoding_workers=cfg['storage'].get('encoding_workers'))) if save_arrays and numeric['format'] in ('compact','both') else None
            copy_packets=(archive is not None and archive.can_copy_from(reader.archive) and
                          resolver.camera_compatible and resolver.force_compatible)
            try:
                for index in selected:
                    arrays,sources,diagnostics=resolver.resolve(index,requested,
                        prepare_baselines=archive is not None and not copy_packets and not world3d,lazy=True)
                    frame=resolver.last_frame
                    calibration = getattr(resolver,'calibration',{})
                    flow_pair = resolver.flow_pair if include_flow else None
                    if include_flow:
                        # 沿用导出清单的 geometry 来源标签；数值及几何复用只走统一解析器。
                        sources={name:('geometry' if origin == 'reconstructed' and
                            name.rsplit('/',1)[-1] in ('flow','flow_valid','flow_visible') else origin)
                            for name,origin in sources.items()}
                    images = modality_images(arrays, depth_display, settings['force_scale_n'],
                        tangential=enabled_video and mode in ('separate', 'both'),
                        flow_scale=settings['flow_display']['max_displacement_px']) if needs_images else {}
                    if not needs_images:
                        for name in arrays:
                            if name.endswith('/depth'):
                                camera=name.rsplit('/',1)[0]
                                if camera not in depth_display.ranges:
                                    if settings['depth_display']['mode'] == 'fixed':
                                        depth_display.prepare_range(camera)
                                    else:
                                        depth_display.prepare_range(camera,arrays[name],arrays.get(camera+'/depth_valid'))
                    if not world3d and not explicit_modalities and settings['instance_view'] == 'flow':
                        images = {name:image for name,image in images.items() if not name.endswith('/seg_instance')}
                    shown,samples=world_display.frame(index,arrays,images) if world_display else (images,{})
                    directory=root/f'{index:08d}'
                    if save_arrays:
                        pair={key:value for key,value in flow_pair.items() if key != 'calibration'} if flow_pair else None
                        metadata=frame_metadata(frame,calibration,sources,diagnostics,pair)
                        physics_names=('state','qacc','qacc_warmstart','bodies','contacts')
                        physics=frame.subset(physics_names) if isinstance(frame,DeferredValues) else {key:frame[key] for key in physics_names}
                        if archive is not None:
                            # 抽帧输出保留原始源帧号，并把其之前累计的模型变更带入本帧。
                            cumulative=resolver.scene_patch(index)
                            if copy_packets and set(sources.values()) <= {'recorded'}:
                                archive.write_encoded(frame.get('source_index',index),reader.archive,arrays,{**metadata,'patch':cumulative})
                            else:
                                baselines=(resolver.depth_baselines(index,numeric['baseline_classes'])
                                           if not world3d and archive.needs_baselines(arrays) else None)
                                archive.write(frame.get('source_index',index),arrays,physics,{**metadata,'patch':cumulative},baselines)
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
                            if World3DDisplay.point_view in shown:
                                Image.fromarray(shown[World3DDisplay.point_view]).save(directory/'point_cloud.png')
                            if World3DDisplay.contact_view in shown:
                                Image.fromarray(shown[World3DDisplay.contact_view]).save(directory/'finger_contact_force.png')
                    if enabled_video and mode in ('combined', 'both'):
                        canvas=(compose_world3d_preview(shown,samples,cfg,frame,tile_cache=world_tiles) if world_display else
                                compose_preview(images,cfg,frame,reader.description['surfaces']))
                        if index in (selected[0],selected[len(selected)//2],selected[-1]):
                            canvas.save(root/f'preview_{index:08d}.png')
                        append_video('combined', np.asarray(canvas), 'preview.mp4')
                    if enabled_video and mode in ('separate', 'both'):
                        for name, image in shown.items():
                            append_video(name, image, 'videos/'+name+'.mp4')
                    entry = {'index':index,'time':float(frame['time']),'sources':sources}
                    if samples:
                        camera_samples={name:source for name,source in samples.items() if name!=World3DDisplay.point_view}
                        if camera_samples:
                            entry['camera_samples']=camera_samples
                        if World3DDisplay.point_view in samples:
                            entry['point_cloud_sample']=samples[World3DDisplay.point_view]
                    if flow_pair is not None:
                        entry['flow_pair'] = {key:value for key,value in flow_pair.items() if key != 'calibration'}
                    manifest['frames'].append(entry)
            finally:
                for writer in writers.values():
                    writer.close()
            attributes=resolver.rgb_attributes
            if resolver.rgb_used:
                import mujoco
                manifest['rgb_rendering']={'backend':resolver.rgb_backend,**attributes,
                                           'mujoco_version':mujoco.__version__}
                if archive is not None:
                    archive.set_attributes(rgb_backend=resolver.rgb_backend,render_mujoco_version=mujoco.__version__,
                                           **attributes)
            elif world3d:
                manifest['rgb_rendering']={'backend':reader.file.attrs.get('rgb_backend','opengl')}
                for key in ('blender_version','blender_gpu_backend','blender_gpu_device','godot_version',
                            'godot_gpu_backend','godot_gpu_device','godot_rendering_method','godot_render_settings'):
                    if key in reader.file.attrs:
                        manifest['rgb_rendering'][key]=reader.file.attrs[key]
        manifest['completed'] = True
        if archive is not None:
            size=(root/'arrays.h5').stat().st_size
            manifest['numeric_export'].update(original_array_bytes=archive.original_bytes,file_bytes=size,
                                               compression_ratio=archive.original_bytes/size if size else None)
        (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        return root
