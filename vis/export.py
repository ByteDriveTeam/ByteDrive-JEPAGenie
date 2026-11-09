"""导出原始数值、PNG 预览及带固定力色标的综合视频。

模块: vis/export.py
依赖: numpy, Pillow, imageio, data, src.reconstruction, config
读取配置: export
对外接口: export_episode
"""

import json
import colorsys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import imageio.v2 as imageio
from config import project_path
from data import EpisodeReader
from src.reconstruction import FrameResolver


def heatmap(values,low,high):
    """固定线性色标：黑/蓝→青→黄；NaN 显示黑色。"""
    x=np.clip((np.nan_to_num(values,nan=low)-low)/(high-low),0,1)
    return (255*np.stack((np.clip(2*x-1,0,1),np.clip(2*x,0,1),np.clip(2-2*x,0,1)*np.minimum(3*x,1)),axis=-1)).astype(np.uint8)


def labels_image(labels):
    """稳定类别/实例 ID 的高对比伪色；0 为黑色。"""
    rgb = np.zeros((*labels.shape, 3), np.uint8)
    for identifier in np.unique(labels):
        if identifier == 0:
            continue
        color = colorsys.hsv_to_rgb((int(identifier)*0.618033988749895) % 1, 0.75, 0.95)
        rgb[labels == identifier] = np.rint(np.asarray(color)*255).astype(np.uint8)
    return rgb


def _panel(array,label,size=256):
    image=Image.fromarray(array).resize((size,size),Image.Resampling.NEAREST)
    ImageDraw.Draw(image).rectangle((0,0,size,20),fill=(0,0,0))
    ImageDraw.Draw(image).text((5,4),label,fill=(255,255,255))
    return image


def export_episode(path,output=None,indices=None,video=None,save_arrays=True):
    """导出无损 .npy 与 PNG；MP4 仅作预览，不作为数值数据来源。"""
    with EpisodeReader(path) as reader,FrameResolver(reader) as resolver:
        cfg=reader.cfg
        root=project_path(output) if output else project_path(cfg['export']['output'])/Path(path).stem
        root.mkdir(parents=True,exist_ok=True)
        if (root/'manifest.json').exists():
            raise FileExistsError(f'拒绝覆盖已导出目录: {root}')
        selected=list(range(reader.length)) if indices is None else list(indices)
        writer=None
        manifest={'episode':Path(path).name,'bundle_id':reader.bundle_id,'frames':[],
                  'force_scale_n':cfg['export']['force_scale_n'],'depth_range_m':cfg['export']['depth_range_m'],
                  'entities':reader.description['entities'],
                  'semantic_classes':{str(value['class_id']):value.get('class_name',str(value['class_id']))
                                      for value in reader.description['entities'].values()}}
        try:
            if cfg['export']['video'] if video is None else video:
                writer=imageio.get_writer(root/'preview.mp4',fps=cfg['export']['video_fps'],codec='libx264',quality=8,macro_block_size=1)
            for index in selected:
                arrays,sources,diagnostics=resolver.resolve(index)
                directory=root/f'{index:08d}'
                if save_arrays:
                    directory.mkdir(exist_ok=False)
                frame=reader.frame(index)
                if save_arrays:
                    for key in ('state','qacc','qacc_warmstart','bodies','contacts'):
                        np.save(directory/(key+'.npy'),frame[key],allow_pickle=False)
                    (directory/'metadata.json').write_text(json.dumps({'time':float(frame['time']),'action':frame['action'],
                        'terminal':bool(frame['terminal']),'event':frame['event'],'patch':frame['patch'],'calibration':frame['calibration'],
                        'sources':sources,'force_diagnostics':diagnostics},ensure_ascii=False,indent=2),encoding='utf-8')
                for name,value in arrays.items() if save_arrays else ():
                    stem=name.replace('/','_')
                    np.save(directory/(stem+'.npy'),value,allow_pickle=False)
                    if name.endswith('/rgb'):
                        preview=value
                    elif name.endswith('/depth'):
                        preview=heatmap(value,*cfg['export']['depth_range_m'])
                    elif 'seg_' in name:
                        preview=labels_image(value)
                    elif name.startswith('force/'):
                        preview=heatmap(value[...,0],0,cfg['export']['force_scale_n'])
                    else:
                        continue
                    Image.fromarray(preview).save(directory/(stem+'.png'))
                if writer is not None:
                    camera=next(iter(cfg['cameras']))
                    panels=[]
                    for cname in cfg['cameras']:
                        panels.extend([_panel(arrays[cname+'/rgb'],cname+' RGB'),
                                       _panel(heatmap(arrays[cname+'/depth'],*cfg['export']['depth_range_m']),cname+' depth [m]'),
                                       _panel(labels_image(arrays[cname+'/seg_class']),cname+' semantic'),
                                       _panel(labels_image(arrays[cname+'/seg_instance']),cname+' instance')])
                    for name,value in arrays.items():
                        if name.startswith('force/'):
                            panels.append(_panel(heatmap(value[...,0],0,cfg['export']['force_scale_n']),name+f' Fn [0,{cfg["export"]["force_scale_n"]}] N/cell'))
                    columns=4; rows=(len(panels)+columns-1)//columns
                    canvas=Image.new('RGB',(columns*256,rows*256+32),(20,20,20))
                    for i,panel in enumerate(panels):
                        canvas.paste(panel,((i%columns)*256,(i//columns)*256))
                    ImageDraw.Draw(canvas).text((8,rows*256+8),f'frame={index} t={float(frame["time"]):.4f}s action={frame["action"]}',fill=(255,255,255))
                    if index in (selected[0],selected[len(selected)//2],selected[-1]):
                        canvas.save(root/f'preview_{index:08d}.png')
                    writer.append_data(np.asarray(canvas))
                manifest['frames'].append({'index':index,'time':float(frame['time']),'sources':sources})
        finally:
            if writer is not None:
                writer.close()
        (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        return root
