"""提供紧凑主视图布局、固定深度增强及模态到显示图像的转换。

模块: vis/presentation.py
依赖: numpy, Pillow, 标准库
读取配置: export.layout, export.depth_display, export.depth_range_m, export.force_scale_n
对外接口: heatmap, labels_image, flow_image, DepthDisplay, modality_images, compose_preview, compose_world3d_preview
说明: 显示变换不修改输入的深度、分割或力数组。
"""

import colorsys
from functools import lru_cache
import math

import numpy as np
from PIL import Image, ImageDraw


def heatmap(values, low, high):
    """固定线性色标，NaN 为黑色。"""
    x = np.clip((np.nan_to_num(values, nan=low)-low)/(high-low), 0, 1)
    channels = (np.clip(2*x-1, 0, 1), np.clip(2*x, 0, 1), np.clip(2-2*x, 0, 1)*np.minimum(3*x, 1))
    return (255*np.stack(channels, axis=-1)).astype(np.uint8)


@lru_cache(maxsize=4096)
def _label_color(identifier):
    if identifier == 0:
        return np.zeros(3, np.uint8)
    color = colorsys.hsv_to_rgb((identifier*0.618033988749895) % 1, 0.75, 0.95)
    return np.rint(np.asarray(color)*255).astype(np.uint8)


def labels_image(labels):
    """稳定类别/实例 ID 的高对比伪色；0 为黑色。"""
    maximum = int(labels.max(initial=0))
    if labels.min(initial=0) >= 0 and maximum <= labels.size:
        palette = np.stack([_label_color(identifier) for identifier in range(maximum+1)])
        return palette[labels]
    rgb = np.zeros((*labels.shape, 3), np.uint8)
    for identifier in np.unique(labels):
        rgb[labels == identifier] = _label_color(int(identifier))
    return rgb


def flow_image(flow, max_displacement, valid=None):
    """方向映射 HSV 色相，位移映射饱和度；静止白色、无效黑色。"""
    mask = np.isfinite(flow).all(axis=-1)
    if valid is not None:
        mask &= valid
    values = np.where(mask[...,None],flow,0)
    hue = (np.arctan2(-values[...,1],values[...,0])/(2*np.pi)) % 1
    saturation = np.clip(np.linalg.norm(values,axis=-1)/max_displacement,0,1)
    position = hue*6
    sector = position.astype(int) % 6
    fraction = position-np.floor(position)
    one = np.ones_like(saturation)
    p,q,t = 1-saturation,1-saturation*fraction,1-saturation*(1-fraction)
    rgb = np.stack((np.choose(sector,[one,q,p,p,t,one]),
                    np.choose(sector,[t,one,one,q,p,p]),
                    np.choose(sector,[p,p,t,one,one,q])),axis=-1)
    result = np.rint(rgb*255).astype(np.uint8)
    result[~mask] = 0
    return result


class DepthDisplay:
    """固定逐相机深度范围，以连续颜色插值保留表面渐变。"""
    def __init__(self, export_cfg):
        self.cfg = export_cfg['depth_display']
        self.fixed_range = export_cfg['depth_range_m']
        self.ranges = {}

    def prepare_range(self, camera, depth=None, valid=None):
        """仅确定清单需要的深度范围，不分配显示 RGB 图。"""
        if camera in self.ranges:
            return self.ranges[camera]
        if self.cfg['mode'] == 'fixed':
            self.ranges[camera]=list(self.fixed_range)
            return self.ranges[camera]
        mask = np.isfinite(depth)
        if valid is not None:
            mask &= valid
        if camera not in self.ranges:
            if self.cfg['mode'] == 'auto' and mask.any():
                low, high = np.percentile(depth[mask], self.cfg['percentiles'])
                middle = (low+high)/2
                span = max(float(high-low), self.cfg['minimum_span_m'])
                low = middle-span/2-self.cfg['padding_m']
                high = middle+span/2+self.cfg['padding_m']
                self.ranges[camera] = [float(low), float(high)]
            else:
                self.ranges[camera] = list(self.fixed_range)
        return self.ranges[camera]

    def image(self, camera, depth, valid=None):
        """返回 uint8 RGB 增强图，原始 float32 米制深度保持不变。"""
        mask = np.isfinite(depth)
        if valid is not None:
            mask &= valid
        low, high = self.prepare_range(camera,depth,valid)
        normalized = np.clip((depth-low)/(high-low), 0, 1)
        if self.cfg['near_bright']:
            normalized = 1-normalized
        normalized = np.power(normalized, self.cfg['gamma'])
        if self.cfg['palette'] == 'gray':
            intensity = np.rint(np.where(mask, normalized, 0)*255).astype(np.uint8)
            result = np.repeat(intensity[..., None], 3, axis=-1)
        elif self.cfg['palette'] == 'spectrum':
            colors = np.asarray(self.cfg['color_stops'], dtype=np.float64)
            position = np.where(mask, normalized, 0)*(len(colors)-1)
            left = np.minimum(position.astype(np.intp), len(colors)-2)
            fraction = (position-left)[..., None]
            result = np.rint(colors[left]*(1-fraction)+colors[left+1]*fraction).astype(np.uint8)
        else:
            result = heatmap(normalized, 0, 1)
        result[~mask] = 0
        return result


def _signed_force_image(values, scale):
    normalized = np.clip(values/scale, -1, 1)
    return (255*np.stack((np.maximum(normalized, 0), np.zeros_like(normalized), np.maximum(-normalized, 0)), axis=-1)).astype(np.uint8)


def modality_images(arrays, depth_display, force_scale, tangential=True, flow_scale=None):
    """产生原始空间分辨率的显示图；三路力通道分别输出，均无文字叠加。"""
    images = {}
    for name, value in arrays.items():
        if name.endswith('/rgb'):
            images[name] = value
        elif name.endswith('/depth'):
            camera = name.rsplit('/', 1)[0]
            images[name] = depth_display.image(camera, value, arrays.get(camera+'/depth_valid'))
        elif name.endswith('/seg_class'):
            images[name.rsplit('/', 1)[0]+'/seg_semantic'] = labels_image(value)
        elif name.endswith('/seg_instance'):
            images[name] = labels_image(value)
        elif name.endswith('/flow'):
            images[name] = flow_image(value,flow_scale,arrays.get(name+'_valid'))
        elif name.startswith('force/'):
            images[name+'/fn'] = heatmap(value[..., 0], 0, force_scale)
            if tangential:
                images[name+'/fu'] = _signed_force_image(value[..., 1], force_scale)
                images[name+'/fv'] = _signed_force_image(value[..., 2], force_scale)
    return images


def _tile(array, label, width, height, caption, background):
    """标题置于图片外；等比缩放，不裁剪或覆盖数据区域。"""
    image = Image.new('RGB', (width, height+caption), background)
    source = Image.fromarray(array)
    scale = min(width/source.width, height/source.height)
    size = (max(1, round(source.width*scale)), max(1, round(source.height*scale)))
    source = source.resize(size, Image.Resampling.NEAREST)
    image.paste(source, ((width-size[0])//2, caption+(height-size[1])//2))
    if caption:
        ImageDraw.Draw(image).text((5, max(0, (caption-12)//2)), label, fill=(255,255,255))
    return image


def _force_group(images, keys, size, caption, background):
    side = math.ceil(math.sqrt(len(keys)))
    rows = math.ceil(len(keys)/side)
    cell_width, cell_height = size//side, size//rows
    image = Image.new('RGB', (size, size+caption), background)
    if caption:
        ImageDraw.Draw(image).text((5, 3), 'cube faces Fn [N/cell]', fill=(255,255,255))
    for index, key in enumerate(keys):
        inner_caption = min(caption, max(0,cell_height-1))
        tile = _tile(images[key], key.split('/')[-2], cell_width, cell_height-inner_caption, inner_caption, background)
        image.paste(tile, ((index%side)*cell_width, caption+(index//side)*cell_height))
    return image


def compose_preview(images, cfg, frame, surfaces):
    """RGB/Depth 大图在上，Seg/桌面/四侧力图紧凑排列在下。"""
    layout = cfg['export']['layout']
    main = layout['main_width']
    caption, status = layout['caption_height'], layout['status_height']
    background = tuple(layout['background'])
    primary = [(name, image) for camera in cfg['cameras'] for name in (camera+'/rgb', camera+'/depth') if (image := images.get(name)) is not None]
    width = main*min(2, max(1, len(primary)))
    rows = []
    for index in range(0, len(primary), 2):
        batch = primary[index:index+2]
        tile_width = width//len(batch)
        height = max(round(tile_width*image.shape[0]/image.shape[1]) for _, image in batch)
        row = Image.new('RGB', (width, height+caption), background)
        for column, (name, image) in enumerate(batch):
            row.paste(_tile(image, name, tile_width, height, caption, background), (column*tile_width, 0))
        rows.append(row)

    secondary = []
    small = main//2
    for camera in cfg['cameras']:
        for suffix in ('seg_semantic', 'flow', 'seg_instance'):
            name = camera+'/'+suffix
            if name in images:
                secondary.append(_tile(images[name], name, small, small, caption, background))
    cube_keys = []
    for surface in surfaces:
        key = 'force/'+surface['name']+'/fn'
        if key not in images:
            continue
        if surface['modality'] == 'cube_force':
            cube_keys.append(key)
        else:
            secondary.append(_tile(images[key], key+' [N/cell]', small, small, caption, background))
    if cube_keys:
        secondary.append(_force_group(images, cube_keys, small, caption, background))
    columns = max(1, width//small)
    for index in range(0, len(secondary), columns):
        batch = secondary[index:index+columns]
        row = Image.new('RGB', (width, small+caption), background)
        for column, tile in enumerate(batch):
            # 稀疏模态组合允许居中留边，但不拉伸标签和力图的空间比例。
            left, right = column*width//len(batch), (column+1)*width//len(batch)
            row.paste(tile, (left+(right-left-tile.width)//2,0))
        rows.append(row)
    height = sum(row.height for row in rows)+status
    canvas = Image.new('RGB', (width, max(1,height)), background)
    offset = 0
    for row in rows:
        canvas.paste(row, (0,offset))
        offset += row.height
    if status:
        ImageDraw.Draw(canvas).text((8, offset+max(0,(status-12)//2)),
            f'frame={frame["index"]}  t={float(frame["time"]):.4f}s  action={frame["action"]}', fill=(255,255,255))
    return canvas


def compose_world3d_preview(images,samples,cfg,frame,*,tile_cache=None):
    """绘制定尺点云与相机，复用本次导出中未换曝光的图块。"""
    layout=cfg['export']['layout']
    main=layout['main_width']
    caption,status=layout['caption_height'],layout['status_height']
    background=tuple(layout['background'])
    columns=min(3,max(1,len(images)))
    rows=max(1,math.ceil(len(images)/columns))
    canvas=Image.new('RGB',(main*columns,(main+caption)*rows+status),background)
    for index,(name,image) in enumerate(images.items()):
        tag={'point_cloud/view':'Point cloud','robot/finger_contact_view':'Finger contact force'}.get(name,name)
        if name in samples and samples[name]!=frame['source_index']:
            tag+=f"  [{samples[name]}]" if samples[name] is not None else '  [no sample]'
        key=(tag,main,caption,background)
        cached=tile_cache.get(name) if tile_cache is not None else None
        if cached is not None and cached[0] is image and cached[1]==key:
            tile=cached[2]
        else:
            tile=_tile(image,tag,main,main,caption,background)
            if tile_cache is not None:
                tile_cache[name]=(image,key,tile)
        canvas.paste(tile,((index%columns)*main,(index//columns)*(main+caption)))
    if status:
        ImageDraw.Draw(canvas).text((8,(main+caption)*rows+max(0,(status-12)//2)),
            f'frame={frame["source_index"]}  t={float(frame["time"]):.4f}s',fill=(255,255,255))
    return canvas
