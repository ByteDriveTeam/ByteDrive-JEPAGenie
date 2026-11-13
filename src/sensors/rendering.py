"""通过 MuJoCo 公开渲染接口共用一次 Depth/Seg 绘制和读回。

模块: src/sensors/rendering.py
依赖: mujoco, numpy
读取配置: 相机尺寸、模型裁剪面（调用方传入）
对外接口: CameraRenderer
说明: 使用经典 OpenGL；米制深度沿用 MuJoCo reverse-Z 与 float32 精度约定。
"""

import mujoco
import numpy as np


class CameraRenderer:
    """拥有独立离屏上下文；支持单模态和 Depth/Seg 联合读取。"""
    def __init__(self,model,height,width):
        self.context=None;self.graphics=None
        self.model=model;self.height=height;self.width=width
        self.depth=False;self.segmentation=False
        if width > model.vis.global_.offwidth or height > model.vis.global_.offheight:
            raise ValueError('相机尺寸超过模型离屏缓冲尺寸')
        try:
            self.scene=mujoco.MjvScene(model,maxgeom=10000)
            self.viewport=mujoco.MjrRect(0,0,width,height)
            self.graphics=mujoco.GLContext(width,height)
            self.graphics.make_current()
            self.context=mujoco.MjrContext(model,mujoco.mjtFontScale.mjFONTSCALE_150.value)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN,self.context)
            self.context.readDepthMap=mujoco.mjtDepthMap.mjDEPTH_ZEROFAR
        except BaseException:
            self.close();raise

    def update_scene(self,data,camera,scene_option=None):
        """更新同一物理时刻的渲染场景，支持固定或显式相机。"""
        if not isinstance(camera,mujoco.MjvCamera):
            cid=self.model.camera(camera).id if isinstance(camera,str) else int(camera)
            view=mujoco.MjvCamera();view.fixedcamid=cid
            if cid == -1:
                mujoco.mjv_defaultFreeCamera(self.model,view)
            else:
                view.type=mujoco.mjtCamera.mjCAMERA_FIXED
        else:
            view=camera
        mujoco.mjv_updateScene(self.model,data,scene_option or mujoco.MjvOption(),None,
                              view,mujoco.mjtCatBit.mjCAT_ALL,self.scene)

    def enable_depth_rendering(self):
        self.depth=True;self.segmentation=False

    def disable_depth_rendering(self):
        self.depth=False

    def enable_segmentation_rendering(self):
        self.segmentation=True;self.depth=False

    def disable_segmentation_rendering(self):
        self.segmentation=False

    def _metric_depth(self,buffer):
        """将 reverse-Z 缓冲转换为光轴米制深度，保留官方精度与运算顺序。"""
        near=np.float32(self.model.vis.map.znear*self.model.stat.extent)
        far=np.float32(self.model.vis.map.zfar*self.model.stat.extent)
        z=buffer.astype(np.float64)
        if self.scene.camera[0].orthographic:
            value=far-z*(far-near)
        else:
            c=-(far+near)/(far-near)
            d=-(np.float32(2)*far*near)/(far-near)
            c=np.float32(-.5)*c-np.float32(.5)
            d=np.float32(-.5)*d
            value=d/(z+c)
        return value.astype(np.float32)

    def _objects(self,rgb):
        """将 ID 色缓冲映射为原始 object ID/type；背景保留 (-1,-1)。"""
        channels=rgb.astype(np.uint32)
        ids=channels[:,:,0]+channels[:,:,1]*256+channels[:,:,2]*65536
        lookup=np.full((self.scene.ngeom+1,2),-1,np.int32)
        for geom in self.scene.geoms[:self.scene.ngeom]:
            if geom.segid >= 0:
                lookup[geom.segid+1]=(geom.objid,geom.objtype)
        return lookup[ids]

    def _draw(self,depth,segmentation):
        if self.context is None:
            raise RuntimeError('渲染器已关闭')
        self.graphics.make_current()
        flags=self.scene.flags.copy()
        try:
            if depth or segmentation:
                self.scene.flags[mujoco.mjtRndFlag.mjRND_SEGMENT]=True
                self.scene.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR]=True
            color=np.empty((self.height,self.width,3),np.uint8) if segmentation or not depth else None
            z=np.empty((self.height,self.width),np.float32) if depth else None
            mujoco.mjr_render(self.viewport,self.scene,self.context)
            mujoco.mjr_readPixels(color,z,self.viewport,self.context)
            image=self._objects(color) if segmentation else color
            distances=self._metric_depth(z) if depth else None
            return (np.flipud(distances).copy() if depth else None,
                    np.flipud(image).copy() if image is not None else None)
        finally:
            self.scene.flags[:]=flags

    def render(self):
        """读取当前单模态；调用方可以独立选择 RGB、Depth 或 Seg。"""
        depth,image=self._draw(self.depth,self.segmentation)
        return depth if self.depth else image

    def render_depth_segmentation(self):
        """一次绘制同时返回 float32 米制深度和 int32 object ID/type。"""
        return self._draw(True,True)

    def close(self):
        """在拥有该上下文的线程释放渲染资源，可重复调用。"""
        if self.context is not None:
            self.graphics.make_current();self.context.free();self.context=None
        if self.graphics is not None:
            self.graphics.free();self.graphics=None

    def __del__(self):
        self.close()
