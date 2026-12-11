# 系统架构与物理时间轴

[架构与数据契约索引](../架构与数据契约.md)

项目维护两条 MuJoCo 采集管线。独立 Push T 使用 `collect` 和 `RecordSession`。3DWS 使用 `collect-3d`，按双臂任务组织回合。两者共享物理快照和紧凑归档，分别向 MeanFlow 与 3DWS 模型提供数据。

## 模块与数据流

统一配置 → 场景工厂/随机化 → MuJoCo → 控制器 → RecordSession → 同时刻隔离观测 → 相机/力估计 → EpisodeWriter。

读取路径为 EpisodeReader → FrameResolver → 已存数组或缺失模态生成 → 独立派生 HDF5/离线导出。

`collect` 的默认积分频率为 600 Hz，记录频率为 30 Hz。`collect-3d` 默认以 600 Hz 积分、50 Hz 记录状态和双臂命令，启用的默认相机与深度点云每 5 个记录帧采样。叠布预设单独覆盖这些参数。视频播放速率独立于物理与数据记录时间轴。

## 时间和物理语义

- 物理与输出频率以统一配置为准；记录 `0..N` 的状态，最后一帧为 `terminal`，不再推进。Push T 的末帧动作记为 `STOP`。
- 启动时先接触沉降，之后仿真时间归零。时间单位 s，时间戳为输出状态的 MuJoCo time。
- 控制器选择当前输出帧的动作并写入 ctrl，再记录当前时刻；该动作在下一个输出周期保持。
- `snapshot()` 拷贝完整 integration state，在隔离数据中调用一次 `mj_forward`，生成该状态和控制下的接触、qacc 和实体运动；不修改真实轨迹。
- 这是**输出时刻的隔离正向评估**，不是把 `mj_step` 后遗留的旧接触结果贴到新位姿上。`evaluation=isolated_forward` 的语义保存在回合属性中。
- `qacc_warmstart` 为输入状态中的求解初值；`qacc` 为隔离评估输出。它们不可互换。
- 世界坐标为右手系，Z 向上。独立 Push T 使用 W=+Y、S=-Y、A=-X、D=+X。
- `bodies` 的线/角运动在实体质心处、世界方向表达。线加速度是惯性系运动学加速度，已消除 RNE 引入的 -gravity 偏置；静止为 0、自由落体为 gravity，不是加速度计比力。
- 仅采样输出帧，不恢复两帧之间可能发生的短暂接触。

运行时约束位于对应 `checks/`；静态配置约束位于统一 schema。所有随机化实际参数同时存在于场景说明和编译模型中。模型资产包含原始 MJCF、显式内存资源、精确 MJB 和 JSON 描述，按内容 SHA256 寻址并校验。

## 依赖与来源

MuJoCo、NumPy、PyYAML、h5py、Pillow、imageio 和 imageio-ffmpeg 为运行依赖，pytest 为开发依赖。运行依赖见 [requirements.txt](../../requirements.txt)，锁定版本见 [requirements-lock.txt](../../requirements-lock.txt)。模型训练依赖单独维护在 [requirements-train.txt](../../requirements-train.txt)。

- [MuJoCo 官方状态与仿真](https://mujoco.readthedocs.io/en/stable/programming/simulation.html)
- [MuJoCo 官方触觉定义](https://mujoco.readthedocs.io/en/stable/XMLreference.html#sensor-tactile)
- [MuJoCo 官方渲染接口](https://mujoco.readthedocs.io/en/stable/programming/visualization.html)
- [RNE 重力偏置源码](https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_core_smooth.c)
- [h5py 压缩和校验](https://docs.h5py.org/en/stable/high/dataset.html)

未复制第三方实现，直接使用其公开 Python API；各依赖保留其原有许可证。
