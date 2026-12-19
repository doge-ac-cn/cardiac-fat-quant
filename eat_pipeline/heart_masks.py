"""心脏 mask 加载与几何运算 (膨胀/环带/脂肪区域).

与旧版逐层循环膨胀的算法逐体素一致, 但改为单个 3D 结构元的向量化调用:
- 旧版: 对每个 z 层用平面椭圆结构元做 binary_dilation (仅面内膨胀, 不跨层)
- 本版: 结构元形状 (1, 2*ry+1, 2*rx+1), 单次 ndimage.binary_dilation 调用
tests/test_dilation_equivalence.py 验证两者结果完全相同.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)


def load_original(case_dir: Path) -> Tuple[np.ndarray, Tuple[float, float, float], nib.Nifti1Image]:
    """加载 original.nii(.gz), 返回 (体数据[原生dtype], spacing, img)."""
    for name in ("original.nii.gz", "original.nii.nii.gz", "original.nii"):
        p = case_dir / name
        if p.exists():
            img = nib.load(p)
            data = np.asanyarray(img.dataobj)
            spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
            return data, spacing, img
    raise FileNotFoundError(f"{case_dir} 中未找到 original.nii(.gz)")


def load_mask(case_dir: Path, name: str, expected_shape: Tuple[int, ...]) -> Optional[np.ndarray]:
    p = case_dir / f"{name}.nii.gz"
    if not p.exists():
        return None
    data = np.asanyarray(nib.load(p).dataobj)
    mask = data > 0
    if mask.shape != expected_shape:
        logger.warning("%s 形状 %s 与原图 %s 不匹配, 跳过", name, mask.shape, expected_shape)
        return None
    return mask


def load_heart_components(case_dir: Path, expected_shape: Tuple[int, ...]) -> Dict[str, np.ndarray]:
    comps = {}
    for name in (
        "heart_atrium_left", "heart_atrium_right",
        "heart_ventricle_left", "heart_ventricle_right",
        "heart_myocardium",
    ):
        m = load_mask(case_dir, name, expected_shape)
        if m is None:
            logger.warning("缺少心脏组件 %s", name)
        else:
            comps[name] = m
    return comps


def ellipse_structure(spacing_xy: Tuple[float, float], distance_mm: float) -> np.ndarray:
    """构造面内椭圆结构元, 形状 (2*ry+1, 2*rx+1, 1), 与旧版 ogrid 椭圆完全一致.

    体积布局为 (rows, cols, slices), 因此"不跨层"的尺寸 1 必须在最后一个轴.
    """
    radius_x = int(math.ceil(distance_mm / spacing_xy[0]))
    radius_y = int(math.ceil(distance_mm / spacing_xy[1]))
    y, x = np.ogrid[-radius_y:radius_y + 1, -radius_x:radius_x + 1]
    ellipse = (x ** 2 / radius_x ** 2 + y ** 2 / radius_y ** 2) <= 1
    return ellipse.astype(np.uint8)[:, :, np.newaxis]  # (H, W, 1): 不跨层


def dilate_inplane(mask: np.ndarray, spacing_xy: Tuple[float, float], distance_mm: float) -> np.ndarray:
    """面内椭圆膨胀, 逐体素等价于旧版逐层 scipy 膨胀 (见 tests/).

    快速实现: 逐层 2D 精确各向异性 EDT.
    旧版 footprint 条件 (Δc/rx)² + (Δr/ry)² ≤ 1 (rx=ceil(d/sx), ry=ceil(d/sy))
    ⇔ (Δr·rx)² + (Δc·ry)² ≤ rx²ry²
    ⇔ distance_transform_edt(~层, sampling=(rx, ry)) ≤ rx·ry   (均为整数运算, 精确)
    复杂度 O(体素数) 且与膨胀半径无关; 大半径 (10mm) 比逐体素 footprint 快约两个数量级.
    """
    import math

    radius_x = int(math.ceil(distance_mm / spacing_xy[0]))
    radius_y = int(math.ceil(distance_mm / spacing_xy[1]))
    if radius_x == 0 and radius_y == 0:
        return mask.copy()

    out = np.zeros_like(mask, dtype=bool)
    threshold = float(radius_x * radius_y)
    sampling = (float(radius_x), float(radius_y))
    for z in range(mask.shape[2]):
        layer = mask[:, :, z]
        if layer.any():
            dist = ndimage.distance_transform_edt(~layer, sampling=sampling)
            out[:, :, z] = dist <= threshold
    return out


def surrounding_region(mask: np.ndarray, dilated: np.ndarray) -> np.ndarray:
    return dilated & (~mask)


def fat_in(region: np.ndarray, volume: np.ndarray, fat_low: float, fat_high: float) -> np.ndarray:
    return region & (volume >= fat_low) & (volume <= fat_high)


def hu_stats(volume: np.ndarray, mask: np.ndarray) -> dict:
    """mask 内 HU 统计. 与旧版相同: 空集全部记 0."""
    values = volume[mask]
    if values.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "median": 0.0}
    values = values.astype(np.float64, copy=False)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "median": float(np.median(values)),
    }


def save_mask_nifti(mask: np.ndarray, affine, path: Path) -> None:
    img = nib.Nifti1Image(mask.astype(np.uint8), affine)
    nib.save(img, str(path))
