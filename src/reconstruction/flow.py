"""由精确几何姿态与深度计算相邻记录帧之间的前向光流。

模块: src/reconstruction/flow.py
依赖: numpy, 标准库, FrameResolver 的公开 geometry 接口
读取配置: cameras（通过解析器提供的逐帧标定）
对外接口: FlowResolver, project_flow, geometry_flow
说明: 位移单位为像素/记录帧间隔；不运行图像运动估计，不改写源回合。
"""

from collections import OrderedDict
from copy import deepcopy

import numpy as np


def project_flow(current, following, camera, projection_cache=None):
    """返回 float32 H×W×2 位移、几何有效掩码和下一帧可见掩码。

    通道依次为向右 du、向下 dv。遮挡或出画的点仍可有有效几何位移，
    visible 则为 False；无表面、尺寸变化或下一帧不在相机前方为 NaN。
    深度一致性按一个像素的世界尺度容差判断，可见掩码为栅格近似。
    projection_cache 为可选的最近投影字典；精确匹配输入才复用，不近似运动。
    """
    arrays = current['arrays']
    depth = arrays[camera+'/depth']
    geom = arrays[camera+'/seg_geom']
    height, width = depth.shape
    flow = np.full((height,width,2), np.nan, np.float32)
    valid = np.zeros((height,width), bool)
    visible = valid.copy()
    if following is None:
        return flow,valid,visible
    first,second = current['calibration'][camera],following['calibration'][camera]
    K = np.asarray(first['K'])
    previous=projection_cache.get(camera) if projection_cache is not None else None
    if projection_cache is not None:
        work=previous['work'] if previous is not None and previous['depth'].shape == depth.shape else {
            'mask':np.empty(depth.shape,bool),'reuse':np.empty(depth.size,bool),
            'coordinates':np.empty((depth.size,3),np.float64),'stable':np.empty(depth.size,bool)}
        mask=work['mask'];np.isfinite(depth,out=mask)
    else:
        work=None;mask=np.isfinite(depth)
    mask &= geom >= 0
    mask &= arrays[camera+'/depth_valid']
    y,x = np.nonzero(mask)
    ids = geom[y,x]
    if not len(ids):
        return flow,valid,visible
    z = depth[y,x]
    # 精确匹配的静态像素复用 float64 像素投影与几何有效性，
    # 不把微小位移近似为零；下一帧遮挡和可见性仍逐帧重新计算。
    reuse=np.zeros(len(ids),bool) if work is None else work['reuse'][:len(ids)]
    reuse.fill(False)
    fixed=(np.all(current['positions'] == following['positions'],axis=1) &
           np.all(current['rotations'] == following['rotations'],axis=(1,2)) &
           np.all(current['sizes'] == following['sizes'],axis=1))
    if (previous is not None and previous['depth'].shape == depth.shape and
            previous['first'] == first and previous['second'] == second and
            previous['positions'].shape == current['positions'].shape):
        eligible=(fixed & previous['fixed'] &
                  np.all(previous['positions'] == current['positions'],axis=1) &
                  np.all(previous['rotations'] == current['rotations'],axis=(1,2)) &
                  np.all(previous['sizes'] == current['sizes'],axis=1))
        reuse[:]=eligible[ids] & previous['valid'][y,x] & (previous['geom'][y,x] == ids) & (previous['depth'][y,x] == z)
    coordinates=np.empty((len(ids),3),np.float64) if work is None else work['coordinates'][:len(ids)]
    stable=np.empty(len(ids),bool) if work is None else work['stable'][:len(ids)]
    if reuse.any():
        coordinates[reuse]=previous['coordinates'][y[reuse],x[reuse]]
        stable[reuse]=previous['stable'][y[reuse],x[reuse]]
    fresh=~reuse
    if fresh.any():
        xx,yy,zz,gids=x[fresh],y[fresh],z[fresh],ids[fresh]
        if work is not None:
            intrinsics=(K[0,2],K[1,2])
            if work.get('intrinsics') != intrinsics:
                work.update(intrinsics=intrinsics,columns=np.arange(width,dtype=np.float64)-K[0,2],
                            rows=np.arange(height,dtype=np.float64)-K[1,2])
            dx,dy=work['columns'][xx],work['rows'][yy]
        else:
            dx,dy=xx-K[0,2],yy-K[1,2]
        points = np.column_stack((dx*zz/K[0,0],dy*zz/K[1,1],zz))
        flip = np.diag([1.,-1.,-1.])
        world = points @ (np.asarray(first['camera_to_world_R']) @ flip).T + first['camera_to_world_t']
        local = np.einsum('ni,nij->nj', world-current['positions'][gids], current['rotations'][gids])
        moved = np.einsum('nij,nj->ni', following['rotations'][gids],local) + following['positions'][gids]
        projected = (moved-second['camera_to_world_t']) @ np.asarray(second['camera_to_world_R']) @ flip
        good=np.all(current['sizes'][gids] == following['sizes'][gids],axis=1)
        good &= np.isfinite(projected).all(axis=1) & (projected[:,2] >= second['near']) & (projected[:,2] < second['far'])
        K2=np.asarray(second['K'])
        denom=np.where(good,projected[:,2],1)
        coordinates[fresh,0]=projected[:,0]/denom*K2[0,0]+K2[0,2]
        coordinates[fresh,1]=projected[:,1]/denom*K2[1,1]+K2[1,2]
        coordinates[fresh,2]=projected[:,2]
        stable[fresh]=good
    if projection_cache is not None:
        image=(previous['coordinates'] if previous is not None and previous['depth'].shape == depth.shape
               else np.empty((*depth.shape,3),np.float64))
        stability=(previous['stable'] if previous is not None and previous['depth'].shape == depth.shape
                   else np.empty(depth.shape,bool))
        image[y,x]=coordinates;stability[y,x]=stable
        projection_cache[camera]={'work':work,'coordinates':image,'stable':stability,'geom':geom.copy(),'depth':depth.copy(),'valid':mask.copy(),
            'fixed':fixed,'positions':current['positions'].copy(),'rotations':current['rotations'].copy(),
            'sizes':current['sizes'].copy(),'first':deepcopy(first),'second':deepcopy(second)}
    u,v,projected_depth=coordinates.T
    K2 = np.asarray(second['K'])
    flow[y[stable],x[stable]] = np.column_stack((u-x,v-y))[stable]
    valid[y[stable],x[stable]] = True
    next_depth = following['arrays'][camera+'/depth']
    next_geom = following['arrays'][camera+'/seg_geom']
    inside = stable & (u >= 0) & (u <= next_depth.shape[1]-1) & (v >= 0) & (v <= next_depth.shape[0]-1)
    selected = np.flatnonzero(inside)
    px,py = np.rint(u[selected]).astype(int),np.rint(v[selected]).astype(int)
    tolerance = projected_depth[selected]/min(K2[0,0],K2[1,1]) + 1e-5
    same_surface = (next_geom[py,px] == ids[selected]) & following['arrays'][camera+'/depth_valid'][py,px]
    same_surface &= np.abs(next_depth[py,px]-projected_depth[selected]) <= tolerance
    visible[y[selected],x[selected]] = same_surface
    return flow,valid,visible


def geometry_flow(current,following,projection_cache=None):
    """在线/离线共用相邻原始帧配对、方向、单位和掩码生成。"""
    result={}
    for camera in current['calibration']:
        flow,valid,visible=project_flow(current,following,camera,projection_cache)
        result.update({camera+'/flow':flow,camera+'/flow_valid':valid,camera+'/flow_visible':visible})
    return result,{'from_index':current['index'],'to_index':following['index'] if following else None,
                   'dt_s':following['time']-current['time'] if following else None,
                   'calibration':current['calibration']}


class FlowResolver:
    """复用两个相邻几何快照；抽帧导出仍计算原始 i→i+1，而非跳帧位移。"""
    def __init__(self, resolver):
        self.resolver = resolver
        self.frames = OrderedDict()
        self.sources={}
        self.projections={}

    def _frame(self, index):
        if index not in self.frames:
            self.frames[index] = self.resolver.geometry(index)
        self.frames.move_to_end(index)
        while len(self.frames) > 2:
            self.frames.popitem(last=False)
        return self.frames[index]

    def resolve(self, index, frame=None):
        """返回逐相机 flow/flow_valid/flow_visible，以及帧配对、时间与标定。"""
        if index < 0:
            index += self.resolver.reader.length
        reader=self.resolver.reader
        lazy=self.resolver._lazy
        recorded={};names=[];pair=None;origins={};calibration=None
        for camera in self.resolver.cfg['cameras']:
            names.extend(camera+'/'+suffix for suffix in ('flow','flow_valid','flow_visible'))
        for name in names:
            value=reader.modality(index,name,lazy=lazy) if self.resolver.camera_compatible else None
            if value is None:
                cached=self.resolver.cache.read(index,name,lazy=lazy)
                if cached is None:
                    break
                value,metadata=cached
                pair=metadata.get('flow_pair') or pair
                calibration=metadata['calibration']
                origins[name]='cached'
            else:
                origins[name]='recorded'
            recorded[name]=value
        if len(recorded) == len(names):
            source=reader.source_indices[index]
            if reader.compact and self.resolver.camera_compatible:
                metadata=reader.archive.metadata(source)
                pair=metadata.get('flow_pair') or pair
                calibration=calibration or metadata['calibration']
            if pair:
                self.sources=origins
                return recorded,{**pair,'calibration':calibration or (frame if frame is not None else reader.frame(index,lazy=True))['calibration']}
        current = self._frame(index)
        following = self._frame(index+1) if index+1 < self.resolver.reader.length else None
        if following is not None and following['index'] != current['index']+1:
            following=None
        result,pair=geometry_flow(current,following,self.projections)
        self.sources={name:'geometry' for name in result}
        return result,pair
