# 3DWS 任务与双臂轨迹契约

[架构与数据契约索引](../架构与数据契约.md)

## 任务与工作区

`collect-3d` 分别执行装配、叠布、推 T、关盒盖、穿绳和插笔。MuJoCo 的关节执行器、碰撞、摩擦、铰链和柔体积分推进物理状态。新回合的场景标明 `task.grasp_model=contact`。持物要求两块相对指腹同时在同一目标上测到超过阈值的法向载荷。柔体接触还须落在所选顶点邻域。专家先张爪到位，再闭合并持续确认抓持，超时则张爪并根据当前场景重试。插笔交接时给出一段松开原夹爪的时间，待对侧夹持后用实测笔尖与笔轴对孔。任务坐标系沿 MuJoCo 世界 X、Y、Z，Z 向上，桌面 Z 为 0。末端交互中心和两指检查点逐物理子步受任务盒约束。历史回合保留采集时的模型及辅助抓持轨迹。

六项任务默认共用 `world3d.workspace` 的世界 XYZ 边界，X 为 ±0.29 m，Y 为 ±0.27 m，Z 为 −0.03 至 0.28 m。任务通过 `limits.<任务名>.lower/upper` 覆盖对应边界，回合场景描述保存实际使用的边界。OpenGL 渲染使用固定在世界坐标系的八方向环境灯近似全景光的漫反射积分。几何点云按表面法向和同一光分布估算颜色。 [论文与附录](https://jwang771.github.io/3dworldsimulator/paper.pdf) · [参考工作区定义](https://github.com/jwang771/3d-world-simulator/blob/main/tasks.py)

关节位置指令速度由 `max_joint_target_speed_rad_s` 限制。推 T 用沿臂座径向的偏航进入推动姿态，接近目标时降速，到达目标后抬起推动工具等待稳定。关盖沿实测铰链角度用两臂球头扶推，`metrics.lid_supports` 记录与盖子发生接触的球头数量。

## 策略配额与终止

原档使用 schema 2 和紧凑数组归档 v3。`pipeline=world3d` 表示双臂回合，`task` 和 `attempt_group` 给出任务及策略，`group` 为 `expert`、`expert_mixed`、`random`、`expert_random` 或 `failure`。四种策略均在满足成功条件时结束回合。纯专家成功回合计入专家配额，失败轨迹受 `failure_limit` 限制并归入 `failure`。其余三组按原策略分组保留回合，任务结果用 `outcome` 记录，回合级重试仅用于纯专家。

`status` 为 `success`、`timeout`、`invalid_workspace` 或 `invalid_physics`。达到时限时 `termination=time_limit`，其余情况使用同名终止原因。越界或仿真异常时，在最后一个有效输出时刻保存终止观测，补采该帧已启用的相机和点云，并设 `event.action_valid=false`。异常积分区间结束时的状态不写入档案。预沉降中止且没有有效输出帧时，运行报告只统计尝试和具体原因。每帧记录任务指标、控制阶段、故障事件及相机标定。

混合专家由回合种子从配置列表选择一个模板，回合属性 `failure_template` 保存该选择。任务专用指标确认故障后记录 `failure_frame`、`failure_type` 和故障指标，随后在 `failure_random` 阶段施加随机位姿扰动并从实时状态恢复。归档都计入混合专家配额，`failure_observed` 和 `recovered` 分别记录故障触发和触发后恢复成功。

纯随机组每 20 个输出帧选定一个有界的双臂目标、夹爪状态和候选动作分布。每个候选保持朝目标推进，并允许单臂横向微调。候选最大概率至多为最小概率的 1.30 倍，每帧按该段分布重新抽样。有效动作帧的 `event.random_action` 记录段首帧 `block_start`、概率 `probabilities` 和抽中的零基下标 `choice`。

`expert_random` 的随机帧使用同一采样器，以实际起始帧填充 `block_start`，并写入 `event.controller_stage=expert_random`。回到专家时从实时状态重新规划。只有有效随机动作帧带 `random_action`，回合统计中的 `random_frames` 记录其数量，也允许为零。末端姿态命令支持绕工具前向轴的横滚。每个随机段为双臂分别采样 ±0.35 rad 内的横滚目标，控制器按 `max_rotation_rad_s` 限制三轴合成角速度。动作数组仍以旋转矩阵前两列表示姿态，状态数组保留仿真实际姿态。

## 策略性失败模板

| 任务 | 模板及观测证据 |
| --- | --- |
| 装配 | `off_axis_insertion` 持插头偏离孔轴。 `shallow_seating` 对孔后停在不足深度。 |
| 叠布 | `missed_edge` 单臂夹住、另一臂漏抓。 `skewed_pull` 双手拉偏，布边转角相对进入阶段时超过 10°。 |
| 推 T | `off_center_push` 偏心推动。 `short_push` 提前收推。两者均要求物块已位移且目标覆盖不足。 |
| 关盖 | `partial_close_stop` 合到中段后沿盖面法向撤开。 `lost_lid_support` 向外侧滑出。两者均要求盖子已转动、仍敞开且支撑接触消失。 |
| 穿绳 | `missed_eye` 绳端越过孔平面但径向偏离。 `short_thread` 持绳对环，绳端停在孔前。 |
| 插笔 | `misaligned_insertion` 持笔偏离孔轴。 `shallow_insertion` 对孔后停在不足深度。 |

扩展模板用同一故障事件和回合配额。下表列出可显式选择的模板，默认抽样池以 `config/default.yaml` 为准。需比较过程的模板保存夹持、接触、位移或进入阶段时的指标，具体实测结果见 [验收记录](../validation/world3d-collection.md)。

| 任务 | 扩展模板 |
| --- | --- |
| 装配 | `plug_grasp_miss` 漏夹插头，`plug_dropped` 持插头后掉落，`tilted_plug` 孔口附近轴向倾斜，`socket_shifted` 插座实际移位。 |
| 叠布 | `both_edges_missed` 双侧漏夹，`edge_slipped` 已夹住的布边滑脱，`incomplete_unfold` 展开覆盖不足，`misregistered_fold` 展平后折边错位。 |
| 推 T | `missed_contact` 推具移动但推空，`wrong_direction_push` 背离目标推，`sideways_push` 横向推偏，`overshoot_target` 推过目标。 |
| 关盖 | `missed_lid_contact` 扶盖头接近但推空，`one_sided_support` 双侧支撑变成单侧，`stalled_hinge_under_load` 有接触时铰链停滞，`contact_wrong_surface` 只触到盒身。 |
| 穿绳 | `rope_end_grasp_miss` 漏夹穿孔端，`lost_anchor_hold` 锚端脱手，`withdraw_after_crossing` 穿过后退回，`rim_contact_stall` 接触环缘后停在孔口。 |
| 插笔 | `marker_handoff_miss` 接手侧漏接，`marker_dropped` 持笔后掉落，`tilted_marker` 孔口附近笔轴倾斜，`pulled_back_after_insertion` 插入后又拔回。 |

## 初态随机化与布料

新回合按场景种子采样共享的道具 XY 偏移和世界 Z 轴偏航，默认范围如下。A/B 表示 X/Y 的独立均匀采样半幅。装配的插头和插座、插笔的笔与夹具分别共享平移，关盖的偏航是盒身偏航，绳索相对固定的穿绳环变化。

| 任务 | X/Y 半幅 (cm) | 偏航半幅 (度) | 附加初态变化 |
| --- | --- | --- | --- |
| 装配 | 5 / 5 | 25 | 承接与插入零件同步转向，承接件外侧有实体抓持凸耳 |
| 叠布 | 5 / 5 | 20 | 随机褶皱相位与波幅。展开区与半折区均沿桌面 X/Y 轴 |
| 推 T | 5 / 5 | 25 | 目标随初始物块转向，再独立附加 ±5° |
| 关盖 | 1.8 / 1.2 | 4 | 盒盖从约 129° 的半开姿态起步，由被动铰链静摩擦支撑 |
| 穿绳 | 5 / 5 | 30 | 保留卷曲平面走向，绳段局部起拱 1.8–3.5 cm |
| 插笔 | 5 / 5 | 25 | 笔及夹具的初始朝向随采样变化 |

道具色相按回合均匀采样，同场颜色最多三种且错开色相，HSV 的饱和度为 0.58–0.80、明度为 0.70–0.92。软体起形在机械臂预沉降后、首个记录帧前设置，随后由连续物理积分演化。场景描述的 `randomization.initial_state` 保存已采样的平移、偏航、调色板和适用的柔体起形参数。推 T 的实际目标偏航在 `task.goal_yaw` 中记录。

布料平展时默认 24×17 cm，静止网格为 19×15 个顶点。通过 `world3d.cloth.size_m` 设置布面 X/Y 的完整边长，通过 `mesh_size` 设置每个方向的顶点数。初态偏航和位置扰动的最大平面范围必须落在叠布工作区内。边长记录为 `task.cloth_size_m`，抓持点、展开区和半折区按此尺寸计算。碰撞包含布面自接触，布料场景求解器最多迭代 180 次。初态以平面布的边长为基准，把一部分平面跨度转为褶皱高度。专家先试着抓住靠折边的皱褶，拉开并摆正布面，达到展开区覆盖率和边缘偏航判据后才折叠。折叠结果检查两端边缘是否叠合、目标覆盖和高度。

## 动作时刻与抓持事件

帧首记录 `t` 时刻的观测，动作作用于 `[t,t+1/fps)`。成功条件连续满足设定时长或达到回合时限后，最后一帧 `terminal=true`、`action_valid=false`。每台相机按自己的间隔记录图像数组，并在终止帧采图；标定始终保存。

`event.requested_grasps` 随有效动作记录两臂尝试抓取的目标。`event.contact_grasps` 记录最近一次物理子步中由双侧指腹接触确认的目标。

[3DWS 采集配置与四小时预设](../data/world3d.zh-CN.md) · [3DWS 模态与字段](world3d-modalities.md)
