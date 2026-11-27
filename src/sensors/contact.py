"""将当帧求解的碰撞合力读出为四个夹爪指端的虚拟力传感器。

模块: src/sensors/contact.py
依赖: numpy, src.physics 快照的接触行
读取配置: —
对外接口: FingerContactSensor
"""

import numpy as np


class FingerContactSensor:
    """按 site 所属的手指 body 汇总外部碰撞，返回法向和世界坐标合力。"""

    def __init__(self,model,site_ids):
        self.sites=np.asarray(site_ids)
        geom_bodies=model.geom_bodyid
        self.geom_fingers=np.full(model.ngeom+1,-1,dtype=np.intp)
        self.geom_roots=np.append(model.body_rootid[geom_bodies],-1)
        for finger,site in enumerate(self.sites.flat):
            self.geom_fingers[np.flatnonzero(geom_bodies==model.site_bodyid[site])]=finger

    def sample(self,observation,contacts):
        """返回 N 制的 [法向载荷, Fx, Fy, Fz] 及米制指端 site 坐标。"""
        force=np.zeros((self.sites.size,4),dtype=np.float64)
        for row in contacts:
            if row[15]<=0:
                continue
            first,second=int(row[0]),int(row[1])
            finger1,finger2=self.geom_fingers[[first,second]]
            if (finger1<0 and finger2<0) or self.geom_roots[first]==self.geom_roots[second]:
                continue
            # 快照的接触坐标架按行存放，力作用在接触的第二侧。
            world_force=row[15:18]@row[6:15].reshape(3,3)
            if finger1>=0:
                force[finger1,0]+=row[15]
                force[finger1,1:]-=world_force
            if finger2>=0:
                force[finger2,0]+=row[15]
                force[finger2,1:]+=world_force
        return force.reshape(*self.sites.shape,4).astype(np.float32),observation.site_xpos[self.sites].astype(np.float32)
