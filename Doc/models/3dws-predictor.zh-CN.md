# 3DWS 动作条件预测器

[文档索引](../../README.zh-CN.md) · [English](3dws-predictor.md)

## 输入与预测

预测器读取连续八帧 latent，以及用相邻双臂命令构造的一组 `[B,2,7]` 动作条件，在冻结 Encoder 的网格上预测下一帧 latent。每臂输入六维归一化位姿差和当前积分区间的夹爪二值目标。准备数据要求连续等间隔的点云帧和同一源时间轴上的有效动作。深度点云应设 `world3d.point_cloud.depth_every: 1`，也可使用 `geometry`，两者都需保留 `robot/` 数组。

v10 预测器使用 π、4π、16π 三档 Fourier 频带编码位姿差，并在偶数层使用两级时序记忆。两级门控各有输入 LayerNorm，每个记忆 FiLM 分别归一化两路输入。预测头投影后做逐体素 RMSNorm，默认输出 64 通道。`forward_step` 返回预测和可传给下一步的记忆，独立轨迹起始时传入 `None`。已知历史的多个窗口可用 `forward_windows` 处理。

[帧时间与动作对齐](../architecture/world3d-latents.md#动作与观测时间轴)

## 缓存与四阶段训练

v10 预测器从第 1 阶段开始训练，可直接使用已有 v4 latent manifest，也可用原始回合与 v9 自编码器检查点运行 `prepare-3dws-world-model` 生成。第 1、2 阶段用教师强制，第 2 阶段加入输入噪声。第 3、4 阶段执行自回归。四阶段使用同一个 manifest，阶段间用 `--init-from` 继承上阶段权重，同阶段用 `--resume latest` 续训。

将缓存准备命令返回的 manifest 路径传给 `train-3dws-world-model --stage 1`。第 1–3 阶段默认为 8 步，第 4 阶段默认为 16 步，可通过 `world3d_world_model.stage4_rollout_steps` 调整第 4 阶段。[`world3d_world_model`](../../config/default.yaml)

以下示例读取四小时叠布预设产出的回合。使用其他采集结果时，将 `$data` 改为相应的原始回合目录。

```powershell
$data = 'datasets_output/world3d-cloth-4h'
$encoder = 'path/to/encoder-v9.pt'  # 改为自编码器检查点路径
$manifest = (.\.venv\Scripts\python.exe -B -m src.cli prepare-3dws-world-model --data $data --encoder-checkpoint $encoder | ConvertFrom-Json).manifest
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-world-model --stage 1 --manifest $manifest --output output/training/3dws/stage1
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-world-model --stage 2 --manifest $manifest --init-from output/training/3dws/stage1/last.pt --output output/training/3dws/stage2
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-world-model --stage 3 --manifest $manifest --init-from output/training/3dws/stage2/last.pt --output output/training/3dws/stage3
.\.venv\Scripts\python.exe -B -m src.cli train-3dws-world-model --stage 4 --manifest $manifest --init-from output/training/3dws/stage3/last.pt --output output/training/3dws/stage4
```

[训练细节与记忆接口](3dws-predictor-reference.md) · [训练自编码器](3dws-autoencoder.zh-CN.md) · [CPU 验收记录](../validation/3dws-predictor.md#v10-fourier-动作编码)
