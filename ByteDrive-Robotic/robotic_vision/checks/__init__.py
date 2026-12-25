"""校验视觉模型的张量接口及运行设备。"""


def validate_inputs(rgb, K, world_to_camera, near_far, bounds):
    """检查公开图像编码接口的批次、相机轴和设备。"""
    import torch

    if not isinstance(rgb, (tuple, list)) or len(rgb) != 3 or any(
            not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[1] != 3
            or min(image.shape) < 1 or not image.is_floating_point() for image in rgb):
        raise ValueError("RGB 应为三个 [B,3,H,W] 浮点张量，视角顺序是左腕、右腕、顶视")
    batch = rgb[0].shape[0]
    device = rgb[0].device
    if any(image.shape[0] != batch or image.device != device for image in rgb):
        raise ValueError("三路 RGB 须使用相同的批次大小和设备")
    fields = ((K, (batch, 3, 3, 3)), (world_to_camera, (batch, 3, 4, 4)),
              (near_far, (batch, 3, 2)), (bounds, (batch, 2, 3)))
    if any(item.shape != shape or item.device != device or not item.is_floating_point()
           for item, shape in fields):
        raise ValueError("标定和工作区须使用与 RGB 匹配的批次、形状、设备以及浮点类型")


def require_cuda(precision):
    """为正式训练检查 CUDA、指定精度和 gsplat。"""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("正式训练与验证需要安装 CUDA 版 PyTorch 的 NVIDIA 训练机")
    if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("当前 CUDA 设备不支持 BF16，请在配置选择 fp32")
    try:
        import gsplat  # noqa: F401
    except ImportError as error:
        raise RuntimeError("正式训练与验证需要安装 requirements-cuda.txt 中的 gsplat") from error


def require_cuda_bf16(device):
    """确认指定 CUDA 设备支持 BF16 权重常驻。"""
    import torch

    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("当前 CUDA 设备不支持 BF16 冻结权重，请选择 model.dino_weight_dtype: fp32")
