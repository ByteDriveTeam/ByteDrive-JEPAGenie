"""按穿透权重生成稠密力图，复用内部工作区并跳过无接触面计算。

模块: src/sensors/force.py
依赖: numpy, mujoco, src.scene
读取配置: force
对外接口: ForceEstimator
说明: 输出 N/格；局部空间分布是估计，不是独立弹性体求解。
"""

from collections import defaultdict
import numpy as np
import mujoco
from src.scene.model import load_factory


FINGER_INNER_COSINE = 0.9


class ForceEstimator:
    """逐几何体对分配法向和切向合力；每个接触仅归属一个传感面。"""
    def __init__(self,model,surfaces,cfg,sampler_plugin=None):
        self.model,self.surfaces,self.cfg = model,surfaces,cfg
        self.custom_sampler = load_factory(sampler_plugin) if sampler_plugin else None
        self.grids = {}
        self.coordinates = {}
        self._world_grids = {}
        self._surface_geoms={surface.name:model.geom(surface.geom).id for surface in surfaces}
        self._contact_geoms={}
        for surface in surfaces:
            gid=self._surface_geoms[surface.name]
            names=(gid,)
            if surface.modality=='finger_contact' and not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
                body=model.geom_bodyid[gid]
                siblings=np.flatnonzero(model.geom_bodyid==body)
                names=tuple(siblings[(model.geom_contype[siblings]|model.geom_conaffinity[siblings])!=0])
            self._contact_geoms[surface.name]=names
        self._weight_buffers={surface.name:np.empty(surface.resolution,np.float64) for surface in surfaces}
        self._field_buffers={surface.name:np.empty((*surface.resolution,3),np.float64) for surface in surfaces}
        for surface in surfaces:
            h,w = surface.resolution
            u = ((np.arange(w)+.5)/w-.5)*surface.size[0]
            v = (.5-(np.arange(h)+.5)/h)*surface.size[1]
            uu,vv = np.meshgrid(u,v)
            self.grids[surface.name] = np.asarray(surface.center)+uu[...,None]*surface.u+vv[...,None]*surface.v
            self.coordinates[surface.name] = (u, v)
            axes = np.asarray([surface.u,surface.v,surface.normal],float)
            if not np.allclose(axes@axes.T,np.eye(3),atol=1e-8) or not np.allclose(np.cross(axes[0],axes[1]),axes[2]):
                raise ValueError(f'传感面 {surface.name}: U/V/normal 必须为右手正交单位轴')
        if len(self.grids) != len(surfaces):
            raise ValueError('传感面名称必须唯一')

    def _penetration_weights(self, surface, data, other, points, u, v):
        """用解析形状的保守投影包围盒裁剪距离采样，保留全图求和顺序。

        未知形状和无限平面仍使用完整网格。裁剪仅排除不可能穿透的点，
        归一化及合力叠加仍在原来的全尺寸数组进行，避免改变数值契约。
        """
        kind = self.model.geom_type[other]
        size = self.model.geom_size[other]
        local_axes = np.stack((u, v)) @ data.geom_xmat[other].reshape(3, 3)
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            extent = np.abs(local_axes) @ size
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            extent = np.full(2, size[0])
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            extent = size[0] + size[1] * np.abs(local_axes[:, 2])
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            extent = size[0] * np.linalg.norm(local_axes[:, :2], axis=1) + size[1] * np.abs(local_axes[:, 2])
        else:
            return np.maximum(-self.signed_distance(data, other, points), 0)

        gid = self._surface_geoms[surface.name]
        center = data.geom_xmat[gid].reshape(3, 3) @ surface.center + data.geom_xpos[gid]
        projected = np.stack((u, v)) @ (data.geom_xpos[other] - center)
        # 只为浮点包围盒计算留数值余量，不改变接触/穿透阈值。
        low, high = projected - extent - 1e-10, projected + extent + 1e-10
        columns, rows = self.coordinates[surface.name]
        columns = np.flatnonzero((columns >= low[0]) & (columns <= high[0]))
        rows = np.flatnonzero((rows >= low[1]) & (rows <= high[1]))
        weights = self._weight_buffers[surface.name]
        weights.fill(0)
        if len(rows) and len(columns):
            region = (slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1))
            weights[region] = np.maximum(-self.signed_distance(data, other, points[region]), 0)
        return weights

    def signed_distance(self,data,gid,points):
        """内置常用解析形状；复杂网格由外部插件给出世界点的有符号距离。"""
        local = (points-data.geom_xpos[gid])@data.geom_xmat[gid].reshape(3,3)
        size = self.model.geom_size[gid]
        kind = self.model.geom_type[gid]
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            q = np.abs(local)-size
            return np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(np.max(q,axis=-1),0)
        if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            return np.linalg.norm(local,axis=-1)-size[0]
        if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            q = local.copy(); q[...,2] -= np.clip(q[...,2],-size[1],size[1])
            return np.linalg.norm(q,axis=-1)-size[0]
        if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            q = np.stack((np.linalg.norm(local[...,:2],axis=-1)-size[0],np.abs(local[...,2])-size[1]),axis=-1)
            return np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(np.max(q,axis=-1),0)
        if kind == mujoco.mjtGeom.mjGEOM_PLANE:
            return local[...,2]
        if self.custom_sampler is None:
            raise ValueError(f'几何体 {gid} 类型 {kind} 的稠密力估计需要 sampler_plugin')
        distances = np.asarray(self.custom_sampler(self.model,data,gid,points),float)
        if distances.shape != points.shape[:-1] or not np.isfinite(distances).all():
            raise ValueError('距离采样器必须返回有限且与点网格对应的距离数组')
        return distances

    def _fallback_weights(self,surface,data,points,u,v,records):
        """只计算高斯截断范围；全图权重及其归约顺序保持原样。"""
        weights=self._weight_buffers[surface.name];weights.fill(0)
        pitch=np.asarray(surface.size)/np.asarray(surface.resolution[::-1])
        sigma=self.cfg['fallback_sigma_pixels'];cutoff=self.cfg['fallback_cutoff_sigma']
        gid=self._surface_geoms[surface.name]
        center=data.geom_xmat[gid].reshape(3,3)@surface.center+data.geom_xpos[gid]
        columns,rows=self.coordinates[surface.name]
        for position,force in records:
            projected=np.stack((u,v))@(position-center)
            if surface.modality=='finger_contact':
                # 求解接触点是两形状之间的代表点，边沿偏移投影到最邻近指腹格。
                clamped=np.clip(projected,[columns[0],rows[-1]],[columns[-1],rows[0]])
                position=position+(clamped-projected)@np.stack((u,v))
                projected=clamped
            margin=1e-8*(1+np.max(np.abs(position-center)))
            extent=sigma*cutoff*pitch+margin
            xs=np.flatnonzero(np.abs(columns-projected[0]) <= extent[0])
            ys=np.flatnonzero(np.abs(rows-projected[1]) <= extent[1])
            if not len(xs) or not len(ys):
                continue
            region=(slice(ys[0],ys[-1]+1),slice(xs[0],xs[-1]+1))
            delta=points[region]-position
            r2=(np.einsum('...i,i->...',delta,u)/pitch[0])**2+(np.einsum('...i,i->...',delta,v)/pitch[1])**2
            kernel=np.exp(-.5*r2/sigma**2)
            kernel[r2 > (sigma*cutoff)**2]=0
            weights[region]+=kernel*np.linalg.norm(force)
        return weights

    def estimate(self,data,contacts,modalities):
        """返回 force/name 数组、逐面合力/退化诊断；contacts 来自保存的原始记录。"""
        active = [s for s in self.surfaces if s.modality in modalities]
        groups = defaultdict(list)
        surfaces_by_geom = defaultdict(list)
        frames = {}
        for surface in active:
            gid = self._surface_geoms[surface.name]
            rotation = data.geom_xmat[gid].reshape(3,3)
            frames[surface.name] = (gid,rotation,rotation@surface.normal)
            for contact_geom in self._contact_geoms[surface.name]:
                surfaces_by_geom[contact_geom].append(surface)
        for contact in contacts:
            g1,g2 = int(contact[0]),int(contact[1])
            if g1 not in surfaces_by_geom and g2 not in surfaces_by_geom:
                continue
            contact_axes = contact[6:15].reshape(3,3)
            force_on_second = contact_axes.T@contact[15:18]
            if not np.any(force_on_second):
                continue
            for own,other,sign in ((g1,g2,-1),(g2,g1,1)):
                candidates = surfaces_by_geom.get(own)
                if not candidates:
                    continue
                # geom1 的外法线指向 geom2；相反方向用于 geom2。
                outward = contact_axes[0] * (-sign)
                surface = max(candidates,key=lambda s:float(frames[s.name][2]@outward))
                minimum_cosine = FINGER_INNER_COSINE if surface.modality=='finger_contact' else 0.5
                if float(frames[surface.name][2]@outward) < minimum_cosine:
                    continue  # 例如方块底面接触不应进入四侧力图。
                gid,rotation,_=frames[surface.name]
                if own!=gid:
                    local=rotation.T@(contact[3:6]-data.geom_xpos[gid])-surface.center
                    if abs(local@surface.u)>surface.size[0]/2 or abs(local@surface.v)>surface.size[1]/2:
                        continue
                if surface.modality=='finger_contact' and other>=0:
                    bodies=self.model.geom_bodyid[[own,other]]
                    if self.model.body_rootid[bodies[0]]==self.model.body_rootid[bodies[1]]:
                        continue
                groups[(surface.name,other)].append((contact[3:6],sign*force_on_second))
        by_surface=defaultdict(list)
        for (name,other),records in groups.items():
            by_surface[name].append((other,records))
        result,diagnostics = {},{}
        for surface in active:
            cell_area=float(np.prod(surface.size)/np.prod(surface.resolution))
            if not by_surface[surface.name]:
                result[f'force/{surface.name}']=np.zeros((*surface.resolution,3),np.float32)
                diagnostics[surface.name]={'target_nuv_N':[0.,0.,0.],'sum_nuv_N':[0.,0.,0.],
                                          'fallback_pairs':0,'cell_area_m2':cell_area}
                continue
            gid,rotation,normal = frames[surface.name]
            key=(data.geom_xpos[gid].tobytes(),rotation.tobytes())
            previous=self._world_grids.get(surface.name)
            if previous is None or previous[0] != key:
                points = self.grids[surface.name]@rotation.T+data.geom_xpos[gid]
                u,v = rotation@surface.u,rotation@surface.v
                self._world_grids[surface.name]=(key,points,u,v)
            else:
                _,points,u,v=previous
            basis = np.stack((-normal,u,v))  # 压缩为正的 Fn；切向采用 U/V。
            field = self._field_buffers[surface.name]
            field.fill(0)
            target = np.zeros(3); fallback_count = 0
            for other,records in by_surface[surface.name]:
                net = np.sum([force for _,force in records],axis=0)
                values = basis@net
                # 柔体没有刚体 geom ID，网格没有内置 SDF。指腹都沿用接触点核估计。
                raster_only=(surface.modality=='finger_contact' and
                             (other<0 or self.model.geom_type[other]==mujoco.mjtGeom.mjGEOM_MESH))
                if raster_only:
                    total=0.
                else:
                    weights=self._penetration_weights(surface,data,other,points,u,v)
                    total=float(weights.sum())
                if total <= self.cfg['penetration_epsilon']:
                    weights=self._fallback_weights(surface,data,points,u,v,records)
                    total=float(weights.sum())
                    if total == 0:
                        raise ValueError(f'{surface.name}: 接触点不在传感面覆盖区域')
                    fallback_count += 1
                weights /= total
                self._add_weighted(field,weights,values)
                target += values
            output = field.astype(np.float32)
            result[f'force/{surface.name}'] = output
            diagnostics[surface.name] = {'target_nuv_N':target.tolist(),
                                          'sum_nuv_N':output.sum(axis=(0,1),dtype=np.float64).tolist(),
                                          'fallback_pairs':fallback_count,
                                          'cell_area_m2':cell_area}
        return result,diagnostics

    @staticmethod
    def _add_weighted(field,weights,values):
        """仅叠加非零权重包围区域；归一化和每格加法顺序保持原样。"""
        rows=np.flatnonzero(weights.any(axis=1))
        columns=np.flatnonzero(weights.any(axis=0))
        if len(rows) and len(columns):
            region=(slice(rows[0],rows[-1]+1),slice(columns[0],columns[-1]+1))
            field[region] += weights[region][...,None]*values
