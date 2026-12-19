"""膨胀等价性测试: 向量化单次调用 vs 旧版逐层循环, 结果必须逐体素一致.

运行: python -I -m pytest tests/ -q   (或 python -I tests/test_dilation_equivalence.py)
"""
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eat_pipeline.heart_masks import dilate_inplane, ellipse_structure  # noqa: E402


def old_loop_dilation(mask: np.ndarray, spacing_xy, distance_mm: float) -> np.ndarray:
    """旧版 analysis_左室.py 的逐层膨胀实现 (原样保留用于对照)."""
    import math

    radius_x = int(math.ceil(distance_mm / spacing_xy[0]))
    radius_y = int(math.ceil(distance_mm / spacing_xy[1]))
    y, x = np.ogrid[-radius_y:radius_y + 1, -radius_x:radius_x + 1]
    ellipse = (x ** 2 / radius_x ** 2 + y ** 2 / radius_y ** 2) <= 1
    structure = ellipse.astype(np.uint8)

    dilated = np.zeros_like(mask, dtype=bool)
    for z in range(mask.shape[2]):
        layer = mask[:, :, z]
        if np.any(layer):
            dilated[:, :, z] = ndimage.binary_dilation(layer, structure=structure)
    return dilated


def test_structure_shapes():
    s = ellipse_structure((0.5, 0.5), 1.0)
    assert s.shape[2] == 1  # 不跨层 (体积布局 rows, cols, slices → 非扩张维在最后)
    assert s.shape[0] % 2 == 1 and s.shape[1] % 2 == 1


def test_dilation_equivalence():
    rng = np.random.default_rng(42)
    shape = (48, 48, 12)
    mask = np.zeros(shape, dtype=bool)
    mask[16:32, 14:34, 2:10] = True
    mask |= rng.random(shape) > 0.97
    # 椭圆腔, 模拟心腔 (仅中间若干层)
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    ellipse = ((yy - 30) / 9.0) ** 2 + ((xx - 24) / 7.0) ** 2 <= 1
    mask[:, :, 3:9] |= ellipse[:, :, np.newaxis]
    mask[:, 0] = False
    mask &= rng.random(shape) > 0.1

    spacing = (0.44, 0.45)
    for dist in (1.0, 3.0, 10.0):
        new = dilate_inplane(mask, spacing, dist)
        old = old_loop_dilation(mask, spacing, dist)
        assert np.array_equal(new, old), f"d={dist}: 向量化与逐层结果不一致"
    print("test_dilation_equivalence passed")


def test_fat_threshold_semantics():
    vol = np.array([-200, -190, -189, -31, -30, -29, 0, 100], dtype=np.int16)
    lo, hi = -190.0, -30.0
    in_range = (vol >= lo) & (vol <= hi)
    assert np.array_equal(in_range, [False, True, True, True, True, False, False, False])
    print("test_fat_threshold_semantics passed")


if __name__ == "__main__":
    test_structure_shapes()
    test_dilation_equivalence()
    test_fat_threshold_semantics()
    print("ALL TESTS PASSED")
