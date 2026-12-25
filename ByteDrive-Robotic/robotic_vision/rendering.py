"""跨场景批量光栅化，并复用上游 3DWS 重建损失。

模块: robotic_vision/rendering.py
依赖: packaging, gsplat 1.5.3（可选 CUDA 后端）, ByteDrive-JEPAGenie, 标准库
读取配置: supervision
对外接口: cuda_reconstruction_terms, require_batched_renderer
"""

from importlib.metadata import PackageNotFoundError, version

from packaging.version import Version


def require_batched_renderer():
    """在进入训练前检查支持批量投影的 gsplat 版本。"""
    try:
        installed = Version(version("gsplat"))
    except PackageNotFoundError:
        installed = Version("0")
    if not Version("1.5.3") <= installed < Version("1.6"):
        raise RuntimeError("CUDA 批量 3DGS 渲染需要 gsplat>=1.5.3,<1.6")


def _render_group(renderer, fields, views, height, width, settings, *, prepared=None):
    feature_backend = settings.get("gaussian_feature_backend", "torch")
    options = {} if feature_backend == "torch" else {"feature_backend": feature_backend}
    covariance_backend = settings.get("gaussian_covariance_backend", "torch")
    if covariance_backend != "torch":
        options["covariance_backend"] = covariance_backend
    if prepared is not None:
        options["prepared"] = prepared
    return renderer.render_gaussian_group(
        fields, views, height, width, sh_degree=settings["sh_degree"],
        near_plane=settings["depth_near_m"], far_plane=settings["depth_far_m"],
        **options,
    )


def cuda_reconstruction_terms(collector, losses, decoded, targets, settings, *, training):
    """使用主项目的批量渲染器和重建损失。"""
    renderer = collector.load("src.model.world3d.encoder_decoder.renderer")
    if not isinstance(decoded.gaussians, tuple) or not hasattr(renderer, "render_gaussian_group"):
        return losses.reconstruction_terms(decoded, targets, settings, training=training, backend="gsplat")
    groups = {}
    rendered = []
    for index, (field, target) in enumerate(zip(decoded.gaussians, targets, strict=True)):
        views = target.view_groups
        rendered.append([None] * len(views))
        for group_index, view in enumerate(views):
            groups.setdefault(view["rgb"].shape[1:3], []).append(((index, group_index), field, view))
    prepared_fields = None
    if len(groups) > 1 and hasattr(renderer, "prepare_gsplat_field"):
        covariance_backend = settings.get("gaussian_covariance_backend", "torch")
        prepared_fields = [renderer.prepare_gsplat_field(field, covariance_backend=covariance_backend)
                           for field in decoded.gaussians]
    for (height, width), items in groups.items():
        indices, fields, views = zip(*items, strict=True)
        extra = ({"prepared": [prepared_fields[index] for index, _ in indices]}
                 if prepared_fields is not None else {})
        images = _render_group(renderer, fields, views, height, width, settings, **extra)
        for (index, group_index), output in zip(indices, images, strict=True):
            rendered[index][group_index] = output

    return losses.reconstruction_terms(decoded, targets, settings, training=training, backend="gsplat",
                                       rendered_views=rendered)
