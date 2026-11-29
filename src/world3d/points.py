"""从 MuJoCo 几何或同步 RGB-D 生成任务工作区内的彩色点云。

模块: src/world3d/points.py
依赖: mujoco, numpy
读取配置: 调用方传入 world3d 采样参数
对外接口: SurfaceCloud, DepthCloud
"""

import numpy as np
import mujoco

from .scene import flex_base_color


def _voxel_strides(lower,upper,spacing):
    extents=np.ceil((upper-lower)/spacing).astype(np.int64)+1
    return np.array((extents[1]*extents[2],extents[2],1),np.int64)


def _voxel_indices(keys,max_points,grid_size=0):
    # 小而密的工作区适合直接在体素表中取首个点，大或稀疏的区域沿用排序。
    if 0<grid_size<=min(8_000_000,8*len(keys)) and len(keys)<2**31:
        first=np.full(grid_size,len(keys),dtype=np.int32)
        np.minimum.at(first,keys,np.arange(len(keys),dtype=np.int32))
        indices=first[first<len(keys)]
    else:
        _,indices=np.unique(keys,return_index=True)
    indices.sort()
    if len(indices)>max_points:
        indices=indices[np.linspace(0,len(indices)-1,max_points,dtype=np.intp)]
    return indices


class DepthCloud:
    """按米制轴向深度反投影同一时刻的相机，合并到任务世界坐标。"""

    def __init__(self,workspace,spacing,max_points,names):
        self.lower,self.upper=np.asarray(workspace,dtype=np.float64)
        self.spacing=spacing
        self.max_points=max_points
        self.camera_names=tuple(names)
        self.voxel_strides=_voxel_strides(self.lower,self.upper,spacing)
        self.grid_size=int(self.voxel_strides[0])*(int(np.ceil((self.upper[0]-self.lower[0])/spacing))+1)
        self.pixel_axes={}

    def sample(self,images,calibration):
        """使用量化前的米制深度和配准 RGB，无有效像素时返回空数组。"""
        positions=[]
        pixels=[]
        key_parts=[]
        for name in self.camera_names:
            camera=calibration[name]
            intrinsics=camera['K']
            valid=images[f'{name}/depth_valid']
            height,width=valid.shape
            fx,_,cx=intrinsics[0]
            _,fy,cy=intrinsics[1]
            key=(width,height,fx,fy,cx,cy)
            if key not in self.pixel_axes:
                self.pixel_axes[key]=((np.arange(width)-cx)/fx,(cy-np.arange(height))/fy)
            u,v=self.pixel_axes[key]
            flat=np.flatnonzero(valid)
            y,x=np.divmod(flat,width)
            # 相机外参使用 OpenGL 坐标架，图像的 +Y 和深度的 +Z 与其相反。
            rays=np.empty((len(y),3),np.float64)
            rays[:,0]=u[x]
            rays[:,1]=v[y]
            rays[:,2]=-1
            rotation=np.asarray(camera['camera_to_world_R'])
            world=rays@rotation.T
            world*=images[f'{name}/depth'].ravel()[flat,None]
            world+=camera['camera_to_world_t']
            xyz=world.astype(np.float32)
            inside=np.ones(len(xyz),dtype=bool)
            for axis in range(3):
                component=xyz[:,axis].astype(np.float64)
                inside &= (component>=self.lower[axis]) & (component<=self.upper[axis])
            kept=np.flatnonzero(inside)
            positions.append(xyz[kept])
            pixels.append(flat[kept])
            voxel=np.floor((positions[-1]-self.lower)/self.spacing).astype(np.int64)
            key_parts.append(voxel@self.voxel_strides)
        ends=np.cumsum([len(points) for points in positions],dtype=np.intp)
        indices=_voxel_indices(np.concatenate(key_parts),self.max_points,self.grid_size)
        selected=np.split(indices,np.searchsorted(indices,ends[:-1]))
        points=[]
        colors=[]
        for name,xyz,flat,selection,offset in zip(self.camera_names,positions,pixels,selected,(0,*ends[:-1])):
            local=selection-offset
            points.append(xyz[local])
            y,x=np.divmod(flat[local],images[f'{name}/depth_valid'].shape[1])
            colors.append(images[f'{name}/rgb'][y,x])
        return np.concatenate(points),np.concatenate(colors)


def _grid(length, spacing):
    count=max(1,int(np.ceil(length/spacing)))
    return (np.arange(count)+0.5)/count


def _capsule(radius,half_length,spacing):
    angle=2*np.pi*_grid(2*np.pi*radius,spacing)
    ring=radius*np.column_stack((np.cos(angle),np.sin(angle)))
    z=half_length*(2*_grid(2*half_length,spacing)-1)
    barrel=np.column_stack((np.tile(ring,(len(z),1)),np.repeat(z,len(ring))))
    return barrel


def _sphere(radii,spacing):
    count=max(12,int(np.ceil(4*np.pi*np.max(radii)**2/spacing**2)))
    index=np.arange(count)
    z=1-2*(index+0.5)/count
    angle=index*np.pi*(3-np.sqrt(5))
    xy=np.sqrt(1-z*z)
    return np.column_stack((xy*np.cos(angle),xy*np.sin(angle),z))*radii


def _faces(triangles, spacing, rng):
    area=0.5*np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)
    total=area.sum()
    if total == 0:
        return np.empty(0,np.intp),np.empty((0,3))
    ids=rng.choice(len(area),max(1,int(np.ceil(total/spacing**2))),p=area/total)
    uv=rng.random((len(ids),2))
    uv[uv.sum(axis=1)>1]=1-uv[uv.sum(axis=1)>1]
    return ids,np.column_stack((1-uv.sum(axis=1),uv))


def _box_top(size,spacing):
    x,y=np.meshgrid((2*_grid(2*size[0],spacing)-1)*size[0],
                    (2*_grid(2*size[1],spacing)-1)*size[1])
    points=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,size[2])))
    return points,np.broadcast_to([0.,0.,1.],points.shape)


def _local_points(model,gid,spacing,rng):
    kind=model.geom_type[gid]
    size=model.geom_size[gid]
    geom=mujoco.mjtGeom
    if kind == geom.mjGEOM_BOX:
        faces=[]
        for axis in range(3):
            u,v=(axis+1)%3,(axis+2)%3
            a,b=np.meshgrid((2*_grid(2*size[u],spacing)-1)*size[u],
                            (2*_grid(2*size[v],spacing)-1)*size[v])
            face=np.zeros((a.size,3))
            face[:,u],face[:,v],face[:,axis]=a.ravel(),b.ravel(),size[axis]
            other=face.copy()
            other[:,axis]*=-1
            faces.extend((face,other))
        return np.concatenate(faces)
    if kind in (geom.mjGEOM_SPHERE,geom.mjGEOM_ELLIPSOID):
        radii=np.repeat(size[0],3) if kind == geom.mjGEOM_SPHERE else size
        return _sphere(radii,spacing)
    if kind in (geom.mjGEOM_CYLINDER,geom.mjGEOM_CAPSULE):
        radius,half_length=size[:2]
        barrel=_capsule(radius,half_length,spacing)
        if kind == geom.mjGEOM_CAPSULE:
            caps=_sphere(np.repeat(radius,3),spacing)
            caps[:,2]+=np.where(caps[:,2]>0,half_length,-half_length)
            return np.concatenate((barrel,caps))
        grid=(2*_grid(2*radius,spacing)-1)*radius
        x,y=np.meshgrid(grid,grid)
        inside=x*x+y*y<=radius*radius
        disk=np.column_stack((x[inside],y[inside],np.full(inside.sum(),half_length)))
        return np.concatenate((barrel,disk,disk*[1,1,-1]))
    if kind == geom.mjGEOM_MESH:
        mid=model.geom_dataid[gid]
        start=model.mesh_vertadr[mid]
        start_face=model.mesh_faceadr[mid]
        face=model.mesh_face[start_face:start_face+model.mesh_facenum[mid]]
        triangles=model.mesh_vert[start+face]
        indices,weights=_faces(triangles,spacing,rng)
        selected=triangles[indices]
        normal=_unit(np.cross(selected[:,1]-selected[:,0],selected[:,2]-selected[:,0]))
        return np.einsum('ni,nij->nj',weights,selected),normal
    raise ValueError(f'点云不支持几何类型 {kind}，geom={gid}')


def _unit(array):
    return array/np.maximum(np.linalg.norm(array,axis=-1,keepdims=True),1.e-12)


def _local_normals(model,gid,points):
    kind,size=model.geom_type[gid],model.geom_size[gid]
    geom=mujoco.mjtGeom
    if kind==geom.mjGEOM_BOX:
        axes=np.argmax(np.abs(points)/size,axis=1)
        normals=np.zeros_like(points)
        normals[np.arange(len(points)),axes]=np.sign(points[np.arange(len(points)),axes])
        return normals
    if kind==geom.mjGEOM_ELLIPSOID:
        return _unit(points/size**2)
    if kind==geom.mjGEOM_CAPSULE:
        normals=points.copy()
        normals[:,2]-=np.clip(normals[:,2],-size[1],size[1])
        return _unit(normals)
    if kind==geom.mjGEOM_CYLINDER:
        normals=points.copy()
        caps=np.isclose(np.abs(points[:,2]),size[1])
        normals[~caps,2]=0
        normals[caps,:2]=0
        return _unit(normals)
    return _unit(points)


class SurfaceCloud:
    """缓存刚体局部点及柔体拓扑，输出对齐的米制位置和表面颜色。"""

    def __init__(self,model,data,lower,upper,spacing,max_points,lighting=None,*,top_only=()):
        self.model=model
        self.lower=np.asarray(lower,np.float64)
        self.upper=np.asarray(upper,np.float64)
        self.spacing=spacing
        self.max_points=max_points
        self.lighting=lighting
        self.voxel_strides=_voxel_strides(self.lower,self.upper,self.spacing)
        rng=np.random.default_rng(0)
        static=[]
        self.dynamic=[]
        self.flex=[]
        top_ids={model.geom(name).id for name in top_only}
        if any(model.geom_type[gid]!=mujoco.mjtGeom.mjGEOM_BOX for gid in top_ids):
            raise ValueError('仅矩形箱体几何支持单独采样上表面')
        for gid in np.flatnonzero((model.geom_group<=2)&(model.geom_rgba[:,3]>0)):
            color=(model.mat_rgba[model.geom_matid[gid]] if model.geom_matid[gid]>=0 else model.geom_rgba[gid])[:3]
            shape=(_box_top(model.geom_size[gid],spacing) if gid in top_ids
                   else _local_points(model,gid,spacing,rng))
            points,normals=shape if isinstance(shape,tuple) else (shape,_local_normals(model,gid,shape))
            body=model.geom_bodyid[gid]
            if model.body_weldid[body]==0:
                static.append(self._rigid(data,gid,points,normals,color))
            else:
                self.dynamic.append((gid,points,normals,color,float(np.linalg.norm(points,axis=1).max(initial=0))))
        for fid,dim in enumerate(model.flex_dim):
            start=model.flex_vertadr[fid]
            offset=model.flex_elemdataadr[fid]
            count=model.flex_elemnum[fid]
            vertices=model.flex_elem[offset:offset+count*(dim+1)].reshape(-1,dim+1)+start
            color=flex_base_color(model,fid)[:3]
            if dim == 2:
                ids,weights=_faces(data.flexvert_xpos[vertices],spacing,rng)
                self.flex.append((dim,vertices[ids],weights,color))
            elif dim == 1:
                radius=model.flex_radius[fid]
                length=np.linalg.norm(np.diff(data.flexvert_xpos[vertices],axis=1)[:,0],axis=1)
                a=2*np.pi*_grid(2*np.pi*radius,spacing)
                rings=np.column_stack((radius*np.cos(a),radius*np.sin(a)))
                rows=[(pair,_grid(segment,spacing)) for pair,segment in zip(vertices,length)]
                self.flex.append((dim,rows,rings,color))
            else:
                raise ValueError(f'点云不支持 flex dim={dim}')
        self.static_points,self.static_colors=self._join(static)
        self.static_voxels=self._voxel_keys(self.static_points)

    def _rigid(self,data,gid,points,normals,color):
        rotation=data.geom_xmat[gid].reshape(3,3).T
        return self._crop(points@rotation+data.geom_xpos[gid],normals@rotation,color)

    def _crop(self,points,normals,color,two_sided=False):
        points=np.asarray(points,dtype=np.float32)
        valid=((points>=self.lower)&(points<=self.upper)).all(axis=1)
        points=points[valid]
        if self.lighting is None:
            colors=np.broadcast_to(color,points.shape)
        else:
            directions,intensity,fill=self.lighting
            cosine=normals[valid]@directions.T
            diffuse=np.abs(cosine) if two_sided else np.maximum(cosine,0)
            shading=fill+diffuse@intensity
            colors=color[None,:]*shading[:,None]
        return points,np.rint(np.clip(colors,0,1)*255).astype(np.uint8)

    @staticmethod
    def _join(chunks):
        if not chunks:
            return np.empty((0,3),np.float32),np.empty((0,3),np.uint8)
        return np.concatenate([part[0] for part in chunks]),np.concatenate([part[1] for part in chunks])

    def _voxel_keys(self,points):
        voxel=np.floor((points-self.lower)/self.spacing).astype(np.int64)
        return voxel@self.voxel_strides

    def sample(self,data):
        """使用同一时刻的刚体和柔体几何，优先保留动态表面。"""
        chunks=[self._rigid(data,gid,points,normals,color)
                for gid,points,normals,color,radius in self.dynamic
                if np.all(data.geom_xpos[gid]+radius>=self.lower) and np.all(data.geom_xpos[gid]-radius<=self.upper)]
        for dim,indices,weights,color in self.flex:
            if dim==2:
                triangles=data.flexvert_xpos[indices]
                points=np.einsum('ni,nij->nj',weights,triangles)
                normals=_unit(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]))
            else:
                segments=[]
                normals_by_segment=[]
                for pair,t in indices:
                    a,b=data.flexvert_xpos[pair]
                    delta=b-a
                    length=np.linalg.norm(delta)
                    if length<=np.finfo(float).eps:
                        continue
                    direction=delta/length
                    normal=np.cross(direction,np.eye(3)[np.argmin(np.abs(direction))])
                    normal/=np.linalg.norm(normal)
                    ring=weights@np.stack((normal,np.cross(direction,normal)))
                    segments.append((a+t[:,None,None]*delta+ring).reshape(-1,3))
                    normals_by_segment.append(np.tile(_unit(ring),(len(t),1)))
                points=np.concatenate(segments) if segments else np.empty((0,3))
                normals=np.concatenate(normals_by_segment) if segments else np.empty((0,3))
            chunks.append(self._crop(points,normals,color,two_sided=dim==2))
        points,colors=self._join(chunks)
        keys=np.concatenate((self._voxel_keys(points),self.static_voxels))
        indices=_voxel_indices(keys,self.max_points)
        dynamic=indices[indices<len(points)]
        static=indices[len(dynamic):]-len(points)
        return (np.concatenate((points[dynamic],self.static_points[static])),
                np.concatenate((colors[dynamic],self.static_colors[static])))
