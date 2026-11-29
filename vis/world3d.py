"""从 3D 回合的记录数组生成点云、相机和指端接触力预览。

模块: vis/world3d.py
依赖: numpy, Pillow, data, vis.presentation
读取配置: 记录的工作区、相机尺寸及导出指端力满量程
对外接口: World3DDisplay
"""

from itertools import product

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from .presentation import modality_images


class _FingerForceChart:
    """复用原力图的颜色规则，显示四个内侧指腹各自的三通道密集网格。"""

    def __init__(self,scale_n):
        self.scale_n=scale_n
        self.square=Image.new('RGB',(512,512),(21,27,35))
        self.label=ImageFont.load_default(size=20)
        self.rows=range(78,478,103)
        self.columns=(19,184,349)
        canvas=ImageDraw.Draw(self.square)
        canvas.text((19,11),f'Inner pads  |  {scale_n:g} N/cell full scale',font=self.label,fill='#f1f5f9')
        for x,name in zip(self.columns,('Fn normal','Fu signed','Fv signed')):
            canvas.text((x,45),name,font=self.label,fill='#b9c6d6')
        names=('Left arm / left finger','Left arm / right finger',
               'Right arm / left finger','Right arm / right finger')
        for y,name in zip(self.rows,names):
            canvas.text((19,y),name,font=self.label,fill='#d0dbe6')
        self.last=None

    def image(self,value):
        key=None if value is None else value.tobytes()
        if self.last is not None and self.last[0]==key:
            return self.last[1]
        canvas=self.square.copy()
        draw=ImageDraw.Draw(canvas)
        if value is None:
            draw.text((19,483),'No force field sample',font=self.label,fill='#b9c6d6')
        else:
            for y,field in zip(self.rows,value.reshape(4,*value.shape[-3:])):
                panels=modality_images({'force/pad':field},None,self.scale_n)
                for x,channel in zip(self.columns,('fn','fu','fv')):
                    tile=Image.fromarray(panels[f'force/pad/{channel}']).resize((143,60),Image.Resampling.NEAREST)
                    canvas.paste(tile,(x,y+28))
        image=np.asarray(canvas)
        self.last=key,image
        return image


class World3DDisplay:
    """按固定任务框绘制点云，并为稀疏视图复用最近一次采样。"""

    point_view='point_cloud/view'
    point_position='point_cloud/xyz'
    point_color='point_cloud/color'
    contact_view='robot/finger_contact_view'
    contact_field='robot/finger_contact_field'

    def __init__(self,reader,names,cameras,size,depth_display,*,finger_contact_scale_n=None,sample_modality=None):
        self.reader,self.cameras=reader,cameras
        self.sample_modality=sample_modality or reader.modality
        self.depth_display=depth_display
        self.size=size
        self.has_points=self.point_position in names
        self.has_colors=self.point_color in names
        self.contact_chart=(_FingerForceChart(finger_contact_scale_n)
                            if finger_contact_scale_n is not None and self.contact_field in names else None)
        self.camera_paths={}
        for camera in cameras:
            for suffix,label in (('rgb','rgb'),('depth','depth'),('seg_class','seg_semantic'),
                                 ('seg_instance','seg_instance')):
                path=f'{camera}/{suffix}'
                if path in names:
                    self.camera_paths[f'{camera}/{label}']=path
        self.camera_cache={}
        if self.has_points:
            self.point_cache=(-1,None)
            # 使用同一个正交视点和比例，避免物体运动时自动取景漂移。
            view=np.array([1.,-1.5,1.2])
            view/=np.linalg.norm(view)
            right=np.cross([0.,0.,1.],view)
            right/=np.linalg.norm(right)
            self.projection=np.column_stack((right,np.cross(right,view),view))
            corners=np.array(list(product(*zip(*reader.description['task']['workspace']))))
            corners=corners@self.projection[:,:2]
            self.center=(corners.min(axis=0)+corners.max(axis=0))/2
            self.scale=0.9*(self.size-2)/np.ptp(corners,axis=0).max()

    def _point_image(self,points,colors):
        image=np.empty((self.size,self.size,3),np.uint8)
        image[:]=(224,230,236)
        if points is None or len(points)==0:
            return image
        coords=points@self.projection
        pixel=np.rint((coords[:,:2]-self.center)*self.scale+(self.size-1)/2).astype(np.intp)
        near_first=np.argsort(-coords[:,2],kind='stable')
        x,y=pixel[near_first].T
        # 两像素的点覆盖在原始分辨率下也可辨认，每个像素选离视点最近的点。
        xx=x[:,None]+np.array([0,1,0,1])
        yy=y[:,None]+np.array([0,0,1,1])
        valid=(xx>=0)&(xx<self.size)&(yy>=0)&(yy<self.size)
        indices,first=np.unique((yy*self.size+xx)[valid],return_index=True)
        if colors is None:
            image.reshape(-1,3)[indices]=(36,88,132)
        else:
            point_ids=np.broadcast_to(near_first[:,None],valid.shape)[valid][first]
            image.reshape(-1,3)[indices]=colors[point_ids]
        return image

    def _point_sample(self,index,arrays):
        if self.point_position in arrays:
            image=self._point_image(arrays[self.point_position],arrays.get(self.point_color))
            self.point_cache=(index,image)
            return self.point_cache
        previous,image=self.point_cache
        if previous>=index:
            previous,image=-1,None
        for sample in range(index-1,previous,-1):
            points=self.reader.modality(sample,self.point_position)
            if points is not None:
                colors=self.sample_modality(sample,self.point_color) if self.has_colors else None
                self.point_cache=(sample,self._point_image(points,colors))
                return self.point_cache
        return previous,image if image is not None else self._point_image(None,None)

    def _camera_image(self,index,name,images):
        if name in images:
            self.camera_cache[name]=(index,images[name])
            return self.camera_cache[name]
        previous,image=self.camera_cache.get(name,(-1,None))
        if previous>=index:
            previous,image=-1,None
        path=self.camera_paths[name]
        camera=path.rsplit('/',1)[0]
        for sample in range(index-1,previous,-1):
            value=self.sample_modality(sample,path)
            if value is not None:
                arrays={path:value}
                if path.endswith('/depth'):
                    arrays[camera+'/depth_valid']=self.reader.modality(sample,camera+'/depth_valid')
                image=modality_images(arrays,self.depth_display,0)[name]
                self.camera_cache[name]=(sample,image)
                return sample,image
        if image is None:
            cfg=self.cameras[camera]
            image=np.zeros((cfg['height'],cfg['width'],3),np.uint8)
        return previous,image

    def frame(self,index,arrays,images):
        """返回固定布局的显示图和各自的源帧号。"""
        shown,samples={},{}
        if self.has_points:
            source,shown[self.point_view]=self._point_sample(index,arrays)
            samples[self.point_view]=int(self.reader.source_indices[source]) if source>=0 else None
        if self.contact_chart is not None:
            shown[self.contact_view]=self.contact_chart.image(arrays.get(self.contact_field))
        for name in self.camera_paths:
            source,shown[name]=self._camera_image(index,name,images)
            samples[name]=int(self.reader.source_indices[source]) if source>=0 else None
        return shown,samples
