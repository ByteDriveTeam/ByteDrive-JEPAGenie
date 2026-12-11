# 3DWS 渲染与重放验收

[验收记录索引](../验收记录.md)

各条记录沿用对应版本的配置、样本和验证环境。`output/` 路径指历史运行的本地产物。

## 2026-12-03 重放配置与归档写入整理

重建和导出共用一份生效配置及紧凑归档帧写入逻辑。光流回填直接合并归档中的帧元数据，Push T 与 3DWS 共用 MuJoCo 积分状态布局函数。HDF5 数据契约仍为 `schema_version=2` / `array_archive_version=3`。3DWS 派生缓存采用 `cache_version=2`，旧版派生文件仍可独立读取。

- 全量 pytest 327 项通过，涵盖 schema 1 的重建和导出转换。变更的 Python 文件编译、111 个文件的索引检查及 `git diff --check` 通过。
- 使用合成 3DWS 回合和替身工作进程覆盖 Godot 可执行路径、Blender 安装路径与图形后端覆盖，以及匹配缓存复用、设置变化失效和旧缓存拒绝。
- 使用真实布料回合从 CLI 读取 YAML。Godot 和 Blender 工作进程均报告显式指定的缺失路径，未发布派生输出。
- 使用已有真实布料回合验证一帧 MuJoCo OpenGL 重建与紧凑导出。重建的物理数组、标定和非颜色模态逐值相同，导出的 32 个数组载荷逐字节相同，源文件 SHA-256 保持一致。本次未启动真实 Godot 或 Blender 工作进程。

## 2026-12-01 Godot 帧传输与并行渲染

将布料纹理转为二进制上传，合并相机 RGB 缓冲，并在默认 Forward+／Vulkan 路径重叠 Godot RGB 和 MuJoCo 几何渲染。每个曝光沿用原相机标定、材质、阴影、4× MSAA 和 8 轮 TAA。CLI、配置、归档格式、已有缓存匹配规则兼容，无需迁移。

本机 Windows、Intel Arc、Godot 4.7.1／Vulkan。对布料、装配和绳索档案恢复同一组状态，五路 848×480，以三轮交替测量优化前后。表内为每轮统计量取中位数，稳态使用 ms/曝光。观测耗时包含 RGB、Depth、实例 Seg 及裁剪。

| 任务 | 首次 RGB（秒） | 稳态 RGB P50／P95 | 稳态观测 P50／P95 | 观测 P50 降幅 |
| --- | ---: | ---: | ---: | ---: |
| 布料 | 6.94 → 7.39 | 375／404 → 324／351 | 764／1065 → 470／519 | 38.5% |
| 装配 | 7.38 → 7.39 | 332／391 → 315／353 | 697／866 → 481／546 | 31.0% |
| 绳索 | 8.15 → 7.38 | 359／398 → 333／374 | 721／815 → 496／538 | 31.2% |

- 布料工作进程更新场景的中位数从 2.19 ms 降至 0.39 ms。在串行对照中启用 Vulkan 批量复制后，三任务的 Godot 读回加写缓冲中位数从 51.61／50.49／55.67 ms 降至 49.61／48.39／51.85 ms。原始基准分列场景准备、绘制等待、读回及 IPC，视频编码及 HDF5 写入另行验收。
- 优化前重复渲染的 RGB 或点云颜色数组，单数组最大平均绝对差为 0.481/255。优化后与首轮旧版对照为 0.441/255。实际预览的差异集中在物体边缘和阴影，冻结状态重放的 Depth、有效掩码、实例标签和点云 XYZ 逐值相同。短测还覆盖单相机、混合尺寸及相机子集切换。
- 直接用同一次 Vulkan 绘制的纹理做双读回，布料、装配和绳索共 45 张 RGB 逐字节一致。证据见 读回对照（`output/godot-optimization-20261201/readback-check.json`）。
- 六个真实短随机回合通过 Godot 采集、OpenGL 和 Godot 重建、Godot 数值与视频导出。逐值核对 180 份物理数组和 936 份非颜色模态数组，另检查 216 份颜色载荷和 126 段视频，验证原档哈希、时间、标定、曝光和资产包身份。Blender 单帧重建通过。
- Godot 与 3DWS 回归 78 项通过。扩大运行有 259 项通过。本机虚拟环境缺少有效的 PyTorch 安装，三个学习测试文件收集失败，另有五项学习测试在导入或使用 PyTorch 时失败。Python 源码编译、110 个文件的索引检查及 `git diff --check` 通过。
- Godot 的 OpenGL 兼容模式在本机布料和装配场景中，优化前后均在首帧渲染期间退出，日志有 GLES3 着色器初始化错误。MuJoCo OpenGL 的六任务重建已通过。证据见 Godot OpenGL 对照（`output/godot-optimization-20261201/opengl-check.json`）。
- 实现涉及 `src/world3d/godot.py`、`godot_worker.gd`、`rendering.py`、`rgb_worker.py` 和 `tests/test_godot.py`，同步更新本记录、渲染管线说明和功能索引。临时证据见 基准（`output/godot-optimization-20261201/benchmark.json`） 和 六任务报告（`output/godot-optimization-20261201/integration/report.json`）。收益以本机短测为准，长时间采集和跨设备吞吐待验证。

## 2026-11-29 Godot 正式 RGB 后端

- 新采集默认 Godot；保留 MuJoCo OpenGL 与 Blender。在线采集、reconstruct 与 export 共用正式源码中的几何、相机、裁剪和点云重着色逻辑；GD 脚本与着色器随 Python 包分发。`output` 仅含验证结果和一次性临时工具，不是运行依赖。
- 本机 Windows、Intel Arc、Godot 4.7.1 Forward+ / Vulkan 真实短随机回合覆盖 assembly、cloth、pusht、box、rope、marker。每任务 7 个物理记录帧，默认五路 848×480 相机，在源帧 0、5、6 采样 RGB、Depth、语义/实例分割和深度点云。布料使用动态顶点/法线/UV 纹理，绳索使用同步的球体和圆柱几何；已查看实际输出图像。
- 逐任务执行 Godot 采集 → OpenGL 重建 → Godot 重建 → Godot export。跨后端逐值核对 180 份物理数组、936 份非颜色模态数组，保持源帧号、时间、标定和资产包身份；216 份 RGB/点云颜色检查形状、类型和非空。六任务共 126 段导出视频均解码核对帧数，数值包与 NPY 同时导出。原始源文件哈希保持不变。
- Blender 另用装配任务的同一记录帧验证五路 RGB 与深度点云重着色，实际设备元信息正常。旧 MuJoCo 4.0.0 PushT 回合通过正式 CLI 在 4.0.1 中重建两个 Godot 曝光帧，核对原标定和点云坐标；原物理版本保留，独立记录渲染版本。
- 全套回归 303 项通过，耗时 148.96 s，只有已有 PyTorch 弃用警告。随后补充缓存元信息/质量失效、缺失 RGB 的前曝光持帧及独立 depth_valid 用例，相关五个测试文件共 81 项通过。Python 编译、109 文件索引和 `git diff --check` 通过。编辑器诊断接口在本会话不可用，语法与行为由编译和执行验证。
- 真实证据分别位于 柔体任务（`output/godot-integration-20261129/soft-tasks/report.json`）、刚体任务（`output/godot-integration-20261129/rigid-tasks/report.json`） 和 旧版重建（`output/godot-integration-20261129/legacy-pusht-godot.h5`）。复现入口为 [verify_godot.py](../../scripts/verify_godot.py)。本轮不代表完整专家成功率、长回合稳定性或严格跨后端速度基准；Godot 材质是原生 PBR 映射，不能视为与 Blender 逐像素等价。

---
