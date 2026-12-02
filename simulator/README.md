# JEPA Genie Simulator

面向批量场景的独立 PyTorch 物理仿真项目。刚体、布料、绳索和四面体软体可以在同一场景内交互。并行环境共享资产和拓扑，分别维护状态、动作和时间。

## 安装与运行

使用 Python 3.12 或更新版本。按主机设备安装对应的 PyTorch 构建（CPU、Intel XPU 或 CUDA），再在目标 Python 环境运行 `python -m pip install ./simulator`。从 `simulator/` 目录执行开发测试时，安装项目的 `dev` 可选依赖或使用已有 pytest。

```powershell
jepagenie-sim demo --device xpu --step-dt-s 0.02 --substeps 4 --solver-iterations 6
jepagenie-sim benchmark --device xpu --cpu-threads 1
jepagenie-sim compare-substeps --device cpu --cpu-threads 1
python -m jepagenie_sim demo --device cpu
```

设备接受 `cpu`、`xpu[:N]`、`cuda[:N]`、`gpu` 和 `auto`。显式设备不可用时命令报错。`gpu` 先尝试 XPU，再尝试 CUDA。`auto` 在两个 GPU 后端均不可用时使用 CPU。

打包的 `src/jepagenie_sim/config/default.yaml` 是默认值的来源。`--config` 提供局部 YAML 覆盖，CLI 参数优先。配置和 OBJ 路径使用绝对路径，或者以 `--workdir` / `workdir` 指明绝对基准目录。默认单步推进 `1/60 s`，分 4 个子步，每个子步投影 6 次。调整 `step_dt_s`、`substeps` 或 `solver_iterations` 后创建新的仿真实例。

`benchmark` 默认只测 1 个环境，可通过 `--batch-sizes` 指定其他规模。`compare-substeps` 固定使用 `4×6`、`8×3`、`24×1` 三组子步与迭代数，便于在相同外层步长和约束预算下对照。

## Python 接口

```python
from jepagenie_sim import Collider, SceneBuilder, Simulator, load_config

scene = SceneBuilder()
scene.add_rigid('floor', Collider.plane(), mode='static')
scene.add_rigid('ball', Collider.sphere(0.03), mass_kg=0.2, position=(0, 0, 0.2))
sim = Simulator(scene.build(), batch_size=16, config=load_config(overrides={
    'simulation': {'device': 'xpu', 'step_dt_s': 0.02, 'substeps': 4},
}))
status = sim.step()
saved = sim.snapshot()
arrays = saved.to_numpy()
sim.reset([0, 3])
sim.restore(saved)
```

`Mesh` 支持线段、三角形和四面体拓扑，`load_obj` 读取三角 OBJ。凸网格可以直接碰撞，凹可视网格可以给 `visual_mesh` 并提供一个或多个凸 `Collider`。软体弹性参数、固定顶点和碰撞厚度可按实体配置。

刚体和软体状态、动力学量、接触坐标和接入边界见 [数据契约](Doc/数据契约.md)。算法来源、真实设备测试和性能见 [验收记录](Doc/验收记录.md)。全量文件见 [索引](Doc/Index.md)。

## 验证命令

在 `simulator/` 目录运行。

```powershell
python -m pytest -q
python tools/check_index.py
git diff --check
```
