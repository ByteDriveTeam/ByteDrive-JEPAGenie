# 功能文件索引

- `.gitattributes` — 统一文本文件的 LF 换行。
- `config/__init__.py` — 合并默认配置和覆盖并解析数据、权重与输出路径。
- `config/default.yaml` — 声明数据、模型、训练和监督的默认配置。
- `config/schema.py` — 校验配置字段并定义固定的 GS 布局。
- `requirements.txt` — 声明 CPU 数据与模型所需依赖。
- `requirements-cuda.txt` — 声明正式 CUDA 训练和验证所需的光栅化依赖。
- `robotic_vision/__init__.py` — 显式注册子项目配置包。
- `robotic_vision/__main__.py` — 提供数据检查、训练和验证命令。
- `robotic_vision/archives.py` — 复用共享归档索引与单次读取路径，提供原图和渲染监督。
- `robotic_vision/attention.py` — 执行相机标定投影及多视角可变形注意力。
- `robotic_vision/batches.py` — 按原始分辨率组批，管理持久 worker 和恢复顺序。
- `robotic_vision/checks/__init__.py` — 校验视觉张量和 CUDA 运行环境。
- `robotic_vision/collector.py` — 在私有命名空间中加载指定的主项目源码树。
- `robotic_vision/feature_cache.py` — 按 RGB 内容、权重与计算精度缓存冻结 DINO 特征。
- `robotic_vision/model.py` — 实现 DINO 特征提取、体素 Encoder/Decoder、Occ 和稀疏 GS。
- `robotic_vision/rendering.py` — 批量 CUDA 光栅化并连接 3DWS 重建损失。
- `robotic_vision/training.py` — 执行 3DWS 监督、梯度累积、验证及步级续训。
- `tests/test_vision.py` — 覆盖导入隔离、配置、模型、归档、CPU 反传与续训。
