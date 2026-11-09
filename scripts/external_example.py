"""演示外部 Python 定义场景、控制器和直接调用采集接口。

模块: scripts/external_example.py
依赖: config, src.scene, src.recording, numpy
读取配置: scene, controller, simulation
对外接口: scene_factory, controller_factory, main
"""

from config import load_config
from src.scene import build_push_t
from src.recording import collect


def scene_factory(cfg,rng):
    """外部代码可替换为自己的 MJCF、内存资产和 SurfaceSpec。"""
    spec=build_push_t(cfg,rng)
    spec.task['external_example']=True
    return spec


class SquareController:
    """外部状态式 WASD 策略，不依赖任何采集器私有接口。"""
    def __init__(self,frames_per_side):
        self.frames_per_side=frames_per_side
        self.index=0

    def choose(self,model,data,task):
        action=('W','D','S','A')[(self.index//self.frames_per_side)%4]
        self.index+=1
        return action


def controller_factory(cfg,rng):
    """工厂约定与内置策略一致；使用已配置频率定义一秒一边。"""
    return SquareController(cfg['simulation']['frame_hz'])


def main():
    cfg=load_config(overrides={'scene':{'provider':'scripts.external_example:scene_factory'},
                              'controller':{'mode':'plugin','plugin':'scripts.external_example:controller_factory'}})
    collect(cfg)


if __name__ == '__main__':
    main()
