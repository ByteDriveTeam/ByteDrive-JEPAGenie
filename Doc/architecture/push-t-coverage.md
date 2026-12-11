# Push T 场景与覆盖采集

[架构与数据契约索引](../架构与数据契约.md)

## 场景与控制

内置模板默认包含 6 个球体和 6 个方块杂物，球半径 0.025–0.040 m、方块边长 0.050–0.080 m。`scene.clutter` 配置数量、形状尺寸、质量、滑动摩擦、颜色和动态开关；动态物体均为 freejoint，自身状态、速度、加速度和接触均进入必存快照。固定模式下作为碰撞障碍。interactive 布局检查与 T 真实旋转矩形/推块的初始无重叠及桌边余量；物体之间使用保守包络。约 40% 的物体优先在初始 T→目标线段附近 ±0.12 m 采样，局部尝试拥挤时退回全桌面候选；全部尝试耗尽则明确失败，不减少数量。实际候选区域保存为 placement_region。clear 或旧配置恢复完整旋转包络与任务通道保护。杂物采样在基础任务采样之后执行，关闭杂物保留同种子基础初始条件。

scene.sampling.mode=table 根据 T 两个矩形旋转后的全部顶点给出质心边界：low=-table_half+margin-min(vertices)，high=table_half-margin-max(vertices)，在此范围均匀采样；默认 margin=0.015 m。目标独立在同朝向 T 可放、目标标识不越界的区域采样，离当前 T 至少 0.12 m。推块 70% 概率优先从 T 附近非重叠位置采样，否则全桌面采样，近处无法放入时也退回全桌面。T 朝向仍覆盖完整 360°，Z 初始为 0.031 m。mode=legacy 或缺少 sampling 的历史配置保持原来的 initial_jitter/initial_distance 和随机采样顺序；新的 table 模式不使用这两个旧字段。全桌面可放表示初始轮廓和边界合理，不保证运动通道畅通。

杂物与桌面、T、推动方块及挡板的显式接触对使用该杂物采样的滑动摩擦系数；杂物之间使用 MuJoCo 的几何体摩擦混合规则。实际采样值和模型一起存储。反馈 A* 用当前杂物质心和保守外包半径进行绕行。默认 push_mode=feedback 使用目标方向减去横向偏移/push_alignment_m 作为推动向量，选择投影最大的 WASD，不执行内部预演。可选 predictive 保留四候选评分，prediction_frames 控制预测输出帧数；每个候选从实时 MjData 完整复制，工作区可复用，不能携带前一候选的预演状态。

内置目标由 target body 上单个 cylinder 几何体 target_disk 表示，半径 scene.target_radius 默认 0.025 m，厚度 scene.target_height 默认 0.001 m，中心 Z 为厚度的一半。圆盘实心、不透明，保留目标颜色随机化，contype=conaffinity=0；语义 class_id 和实例 id 均为 3。改变标识几何不改变目标采样与任务判定；旧回合仍使用保存资产中的原标识。

## 世界模型覆盖采集

scene.hide_target 为数据生成参数，默认 false；true 时所有相机模态、几何光流和深度基准排除目标标识，保留目标坐标、事件、实体与模型元数据。内置模型保持 target 几何/拓扑和禁碰撞属性，仅使用隐藏渲染分组，所以实体/几何 ID、轨迹与物理记录不变。CameraSuite(model,cameras,entities,hide_target=None) 按注册实体的 class_name=target、role=target 或 body 名 target 识别目标，未注册子 body 继承父实体；显式传参时在构造 MjvScene 前切换目标分组并排除隐藏分组，随后恢复原模型数组。RGB/深度/Seg 使用同一个场景，不进行像素后处理掩盖目标；隐藏区域正常渲染其后表面。baseline_classes 即使包含 target，隐藏目标也不进入基准图。省略参数时可识别原模型的隐藏目标分组。

该开关保存于 config.scene，参与已存相机数组和派生缓存的兼容判定。显式切换时 RGB、Depth、两种 Seg 和光流按新策略重算，拒绝不匹配的显式缓存；源记录与物理数据保持只读。仅切换可见性不会应用相机姿态覆盖，运行时相机补丁仍按原帧恢复。reconstruct 与单回合/批量 export 的 --config 均接受 scene.hide_target，数值包、NPY/PNG、组合及独立视频使用同一解析结果，manifest.hide_target 保存实际取值。源回合保存的取值优先；旧记录缺字段等价于 false，不跟随当前默认值变化。输出格式版本仍为 schema_version=2 / array_archive_version=3。

RecordSession.record 会在 task 含 goal 且 event 未提供 goal 时，自动将其独立副本保存为 event.goal。已有显式目标事件不覆盖，目标位置还保留于必存实体运动和模型补丁，外部场景也可只记录目标元数据。

默认 simulation.end_on_success=false，录满配置时长，status=duration。目标确认到达仅记录事件；内置 table 场景每 controller.goal_resample_s 秒（默认 4）、确认到达或长期卡滞时换目标，末帧不再换目标。仅移动禁碰撞目标标识和任务目标，不重置 T/推块/杂物；同时刷新几何位置后再计算本帧指标及采集，避免状态、指标和标识不同步。外部场景工厂不自动使用内置目标切换。end_on_success=true 恢复原单目标 success/timeout 终止方式。

feedback 默认按动作段以 controller.exploration_probability=0.25 的概率混入随机 WASD，动作段由 action_hold_s=[0.2,0.6] 秒采样，纯随机模式也按该持续时间执行；[0,0] 恢复每帧随机动作。概率针对整段选择，反馈段内仍逐帧更新几何反馈或显式选择的预测；探索结束和换目标时清除旧反馈路径。exploration_probability=0 恢复纯反馈，plugin 控制器不套用探索包装。场景、动作及后续目标分别使用 SeedSequence.spawn(3) 的三个子流，模态开关不影响轨迹；前两个子流与历史 spawn(2) 的对应子流一致。新默认几何反馈会改变采集轨迹；历史记录缺少 push_mode 时保持 predictive 身份，不把新采集策略用于旧状态重建。

逐帧 metadata.event 保留原 metrics/stalled/controller_stage，并新增 goal（本帧生效目标）、goal_index（从 0 开始）、goal_changed、goal_reached；发生切换时保存 previous_goal、previous_goal_metrics 和 goal_change_reason=reached/periodic/stalled。换目标帧的 metrics 对应新目标，goal_reached 与 previous_goal_metrics 描述前一目标完成情况。目标标识同步进入 metadata.patch.body_pos，所以重建不依赖重新执行调度器或随机采样。目标切换属于显式外部场景事件，可在世界模型训练中与目标一起作为条件上下文。旧 schema 1 对应 frames/event 和 frames/patch。

回合 metrics 新增 goals_reached、goal_changes 和 clutter_contact_frames；后者为 T/推块与 role=clutter 实体间法向力超过 1e-6 N 的记录帧数量，不统计未采样的物理子步。仅最后一个输出帧 terminal=true，动作 STOP。scripts.benchmark 单独评估初始单目标，关闭探索混合，不执行覆盖采集的持续换目标，结果不作为世界模型覆盖率指标。

[采集示例与 YAML 覆盖](../data/push-t.zh-CN.md)
