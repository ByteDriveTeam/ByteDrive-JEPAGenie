"""跨场景批量光栅化，并复用上游 3DWS 重建损失。

模块: robotic_vision/rendering.py
依赖: torch, gsplat 1.5.3, ByteDrive-JEPAGenie
读取配置: supervision
对外接口: cuda_reconstruction_terms, require_batched_renderer
"""

from importlib.metadata import PackageNotFoundError, version
from math import ceil
from types import FunctionType

from packaging.version import Version
import torch
from torch.nn.utils.rnn import pad_sequence


def require_batched_renderer():
    """在进入训练前检查支持批量投影的 gsplat 版本。"""
    try:
        installed = Version(version("gsplat"))
    except PackageNotFoundError:
        installed = Version("0")
    if not Version("1.5.3") <= installed < Version("1.6"):
        raise RuntimeError("CUDA 批量 3DGS 渲染需要 gsplat>=1.5.3,<1.6")


def _empty_frame(renderer, field, views, height, width):
    stretch = getattr(field, "world_stretch", None)
    geometry = () if stretch is None else (stretch,)
    return renderer._empty_views((len(views["viewmat"]), height, width), field.semantic.shape[-1],
                                 field.center, field.scale, field.rotation, field.opacity,
                                 field.color, field.semantic, *geometry)


def _render_group(renderer, geometry, fields, views, height, width, settings):
    active = [index for index, field in enumerate(fields) if field.opacity.numel()]
    rendered = {}
    if active:
        results = _render_nonempty_group(renderer, geometry, [fields[index] for index in active],
                                         [views[index] for index in active], height, width, settings)
        rendered = dict(zip(active, results, strict=True))
    # 空帧直接沿用单帧渲染的零梯度路径。
    return [rendered[index] if index in rendered else _empty_frame(renderer, field, view, height, width)
            for index, (field, view) in enumerate(zip(fields, views, strict=True))]


def _render_nonempty_group(renderer, geometry, fields, views, height, width, settings):
    from gsplat import fully_fused_projection, isect_offset_encode, isect_tiles, rasterize_to_pixels

    with torch.autocast(fields[0].center.device.type, enabled=False):
        centers = [field.center.flatten(0, 1).float() for field in fields]
        lengths = [len(center) for center in centers]
        cameras = [len(view["viewmat"]) for view in views]
        means = pad_sequence(centers, batch_first=True)
        scales = [field.scale.flatten(0, 1).float() for field in fields]
        rotations = [geometry.rotation_matrix(field.rotation.flatten(0, 1).float(),
                                              orthonormal=field.rotation_orthonormal) for field in fields]
        valid = torch.arange(means.shape[1], device=means.device) < means.new_tensor(lengths, dtype=torch.long)[:, None]
        stretches = [getattr(field, "world_stretch", None) for field in fields]
        if any(stretch is not None for stretch in stretches):
            covars = []
            for field, scale, rotation, stretch in zip(fields, scales, rotations, stretches, strict=True):
                if stretch is not None:
                    stretch = stretch.expand_as(field.scale).flatten(0, 1).float()
                covars.append(renderer.pack_covariance(renderer.world_covariance(scale, rotation, stretch)))
            covars = pad_sequence(covars, batch_first=True)
            covars = torch.where(valid[..., None], covars, means.new_tensor((1, 0, 0, 1, 0, 1)))
            quats = scales = None
        else:
            covars = None
            scales = pad_sequence(scales, batch_first=True, padding_value=1)
            quats = pad_sequence([renderer.matrix_to_quaternion(matrix) for matrix in rotations], batch_first=True)
            quats = torch.where(valid[..., None], quats, means.new_tensor((1, 0, 0, 0)))
        opacity = pad_sequence([field.opacity.flatten().float() for field in fields], batch_first=True)
        semantic = pad_sequence([field.semantic.flatten(0, 1).float() for field in fields], batch_first=True)
        sh = pad_sequence([field.color.flatten(0, 1).float() for field in fields], batch_first=True)

        # 重复一个有效相机补齐输入维度，稍后仅返回实际相机的渲染。
        camera_count = max(cameras)
        viewmats, intrinsics = (torch.stack([
            torch.cat((view[key], view[key][:1].expand(camera_count - length, *view[key].shape[1:])))
            for view, length in zip(views, cameras, strict=True)
        ]).float() for key in ("viewmat", "K"))
        batch, slots = means.shape[:2]
        image_count = batch * camera_count
        batch_ids, camera_ids, gaussian_ids, radii, means2d, depth, conics, _ = fully_fused_projection(
            means, covars, quats, scales, viewmats, intrinsics, width, height, eps2d=renderer._EPS2D,
            near_plane=settings["depth_near_m"], far_plane=settings["depth_far_m"], packed=True,
            opacities=opacity,
        )
        if not gaussian_ids.numel():
            return [_empty_frame(renderer, field, view, height, width)
                    for field, view in zip(fields, views, strict=True)]

        image_ids = batch_ids * camera_count + camera_ids
        sources = batch_ids * slots + gaussian_ids
        real_camera = camera_ids < image_ids.new_tensor(cameras)[batch_ids]
        active = valid[batch_ids, gaussian_ids] & real_camera
        radii = torch.where(active[:, None], radii, 0)
        tile_size = 16
        tile_width, tile_height = ceil(width / tile_size), ceil(height / tile_size)
        _, intersections, flatten_ids = isect_tiles(
            means2d, radii, depth, tile_size, tile_width, tile_height, packed=True, n_images=image_count,
            image_ids=image_ids, gaussian_ids=gaussian_ids,
        )
        offsets = isect_offset_encode(intersections, image_count, tile_width, tile_height)
        rgb = renderer._visible_colors(sh.flatten(0, 1), means.flatten(0, 1), viewmats.flatten(0, 1),
                                      image_ids, sources, settings["sh_degree"], sources)
        values = torch.cat((rgb, semantic[batch_ids, gaussian_ids], depth[:, None]), dim=-1)
        pixels, alpha = rasterize_to_pixels(
            means2d, conics, values, opacity[batch_ids, gaussian_ids], width, height, tile_size, offsets,
            flatten_ids, packed=True,
        )
        pixels = pixels.unflatten(0, (batch, camera_count))
        alpha = alpha.unflatten(0, (batch, camera_count))[..., 0]
        expected_depth = renderer._expected_depth(pixels[..., -1], alpha)
        return [renderer.RenderedViews(rgb=pixels[item, :count, ..., :3], depth=expected_depth[item, :count],
                                       semantic=pixels[item, :count, ..., 3:-1], alpha=alpha[item, :count])
                for item, count in enumerate(cameras)]


def cuda_reconstruction_terms(collector, losses, decoded, targets, settings, *, training):
    """批渲染后为本次上游损失调用提供已渲染的结果。"""
    package = "src.model.world3d.encoder_decoder"
    renderer = collector.load(package + ".renderer")
    geometry = collector.load(package + ".model")
    groups = {}
    for field, target in zip(decoded.gaussians, targets, strict=True):
        groups.setdefault(target.views["rgb"].shape[1:3], []).append((field, target.views))

    rendered = {}
    for (height, width), items in groups.items():
        fields, views = zip(*items, strict=True)
        images = _render_group(renderer, geometry, fields, views, height, width, settings)
        rendered.update((id(field.center), output) for field, output in zip(fields, images, strict=True))

    def lookup(center, *args, **kwargs):
        return rendered.pop(id(center))

    # 上游损失的单帧渲染调用仍负责关联对应监督，替换仅作用于本次调用。
    reference = losses.reconstruction_terms
    namespace = {**reference.__globals__, "render_gaussians": lookup}
    reconstruction = FunctionType(reference.__code__, namespace, reference.__name__, reference.__defaults__,
                                  reference.__closure__)
    reconstruction.__kwdefaults__ = reference.__kwdefaults__
    result = reconstruction(decoded, targets, settings, training=training, backend="gsplat")
    if rendered:
        raise RuntimeError("3DWS 损失未消耗全部批渲染结果")
    return result
