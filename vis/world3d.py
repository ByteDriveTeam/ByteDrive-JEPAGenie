"""从 3D 回合的记录数组生成点云和同步相机预览。

模块: vis/world3d.py
依赖: numpy, data, vis.presentation
读取配置: 记录的工作区及相机尺寸，导出布局
对外接口: World3DDisplay
"""

from itertools import product

import numpy as np

from .presentation import modality_images


class World3DDisplay:
    """按固定任务框绘制点云，并为低频相机复用最近一次曝光。"""

    point_view='point_cloud/view'
    point_position='point_cloud/xyz'
    point_color='point_cloud/color'

    def __init__(self,reader,names,cameras,size,depth_display):
        self.reader,self.cameras=reader,cameras
        self.depth_display=depth_display
        self.size=size
        self.has_points=self.point_position in names
        self.has_colors=self.point_color in names
        self.camera_paths={}
        for camera in cameras:
            for suffix,label in (('rgb','rgb'),('depth','depth'),('seg_class','seg_semantic'),
                                 ('seg_instance','seg_instance')):
                path=f'{camera}/{suffix}'
                if path in names:
                    self.camera_paths[f'{camera}/{label}']=path
        self.camera_cache={}
        if self.has_points:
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
            value=self.reader.modality(sample,path)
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
        """返回固定布局的显示图和相机图像各自的源帧号。"""
        shown,samples={},{}
        if self.has_points:
            points=arrays.get(self.point_position)
            colors=arrays.get(self.point_color)
            shown[self.point_view]=self._point_image(points,colors)
        for name in self.camera_paths:
            source,shown[name]=self._camera_image(index,name,images)
            samples[name]=int(self.reader.source_indices[source]) if source>=0 else None
        return shown,samples
