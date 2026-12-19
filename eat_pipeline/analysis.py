"""单例分析: LA / LV 周围脂肪 1-10mm + 全心 EAT + 最大横断面可视化.

输出列名与顺序与旧版 analysis_左室.py 保持一致 (便于与 la_results.csv 拼接),
仅去掉了 mask 文件计数等簿记列.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .config import AnalysisConfig
from .heart_masks import (
    dilate_inplane,
    fat_in,
    hu_stats,
    load_heart_components,
    load_original,
    save_mask_nifti,
    surrounding_region,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------- 可视化

def _save_slice_pair(
    out_dir: Path,
    patient_id: str,
    z: int,
    orig_slice: np.ndarray,
    fat_slice: np.ndarray,
    vmin: float,
    vmax: float,
    prefix: str,
    cfg: AnalysisConfig,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r, g, b = cfg.overlay_rgb

    fig, ax = plt.subplots(figsize=cfg.vis_figsize)
    ax.imshow(orig_slice, cmap="gray", vmin=vmin, vmax=vmax, origin="lower")
    ax.axis("off")
    fig.savefig(out_dir / f"{patient_id}_{prefix}original_slice{z}.png",
                bbox_inches="tight", pad_inches=0, dpi=cfg.vis_dpi)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=cfg.vis_figsize)
    ax.imshow(orig_slice, cmap="gray", vmin=vmin, vmax=vmax, origin="lower")
    h, w = fat_slice.shape
    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    overlay[fat_slice, 0] = r
    overlay[fat_slice, 1] = g
    overlay[fat_slice, 2] = b
    overlay[fat_slice, 3] = cfg.overlay_alpha
    ax.imshow(overlay, origin="lower")
    ax.axis("off")
    fig.savefig(out_dir / f"{patient_id}_{prefix}fat_overlay_slice{z}.png",
                bbox_inches="tight", pad_inches=0, dpi=cfg.vis_dpi)
    plt.close(fig)


def visualize_max_slice(
    case_dir: Path,
    patient_id: str,
    volume: np.ndarray,
    fat_mask: np.ndarray,
    slice_area_mm2: float,
    key_prefix: str,
    file_prefix: str,
    cfg: AnalysisConfig,
) -> Dict:
    """最大脂肪横断面 ±N 层可视化. 返回 {切片索引, 面积} (无脂肪时索引=-1).

    key_prefix: 指标列名前缀 (EAT / LV脂肪)
    file_prefix: 输出图片文件名前缀 (EAT→"", LV→"lv_", 与旧版文件名一致)
    """
    vmin = cfg.window_center - cfg.window_width / 2
    vmax = cfg.window_center + cfg.window_width / 2

    slice_areas = fat_mask.sum(axis=(0, 1))
    max_voxels = int(slice_areas.max())
    if max_voxels <= 0:
        return {f"{key_prefix}最大横断面切片索引": -1, f"{key_prefix}最大横断面面积(mm²)": 0.0}

    max_slice = int(np.argmax(slice_areas))
    out: Dict = {
        f"{key_prefix}最大横断面切片索引": max_slice,
        f"{key_prefix}最大横断面面积(mm²)": max_voxels * slice_area_mm2,
    }
    if not cfg.save_visualizations:
        return out

    vis_dir = case_dir / ("visualizations" if key_prefix == "EAT" else "visualizations_lv")
    vis_dir.mkdir(exist_ok=True)
    n_slices = volume.shape[2]
    for z in sorted(set(
        i for i in range(max_slice - cfg.vis_context_slices,
                         max_slice + cfg.vis_context_slices)
        if 0 <= i < n_slices
    )):
        _save_slice_pair(
            vis_dir, patient_id, z,
            volume[:, :, z].T, fat_mask[:, :, z].T,
            vmin, vmax, file_prefix, cfg,
        )
    return out


# ---------------------------------------------------------------- 主分析

def analyze_case(case_dir: Path, cfg: AnalysisConfig, overwrite: bool = False) -> Dict:
    """分析单个病例目录 (含 original + 5 个心脏腔室 mask). 返回一行指标字典."""
    t0 = time.time()
    case_dir = Path(case_dir)
    patient_id = case_dir.name

    done_marker = case_dir / "case_done.json"
    if done_marker.exists() and not overwrite:
        import json
        old = json.loads(done_marker.read_text(encoding="utf-8"))
        if old.get("config_version") == "2.0.0":
            return old["metrics"]

    volume, spacing, img = load_original(case_dir)
    sx, sy, sz = spacing
    voxel_vol = sx * sy * sz
    slice_area_mm2 = sx * sy
    shape = volume.shape

    comps = load_heart_components(case_dir, shape)
    if "heart_atrium_left" not in comps:
        raise FileNotFoundError("缺少 heart_atrium_left.nii.gz")
    la_mask = comps["heart_atrium_left"]
    lv_mask = comps.get("heart_ventricle_left")

    fat_low, fat_high = cfg.fat_low, cfg.fat_high
    spacing_xy = (sx, sy)

    # ---------- 左心房基础指标 ----------
    la_voxels = int(la_mask.sum())
    la_volume = la_voxels * voxel_vol / 1000.0
    s = hu_stats(volume, la_mask)
    metrics: Dict = {
        "病例ID": patient_id,
        "体素间距X(mm)": sx,
        "体素间距Y(mm)": sy,
        "体素间距Z(mm)": sz,
        "体素体积(mm³)": voxel_vol,
        "LA体积(ml)": la_volume,
        "LA体素数": la_voxels,
        "LA平均密度(HU)": s["mean"],
        "LA密度标准差(HU)": s["std"],
        "LA最小密度(HU)": s["min"],
        "LA最大密度(HU)": s["max"],
        "LA中位密度(HU)": s["median"],
    }

    # ---------- LA / LV 周围环带 1-10 mm ----------
    la_masks_dir = case_dir / "LA_masks"
    lv_masks_dir = case_dir / "LV_masks"
    if cfg.save_masks:
        la_masks_dir.mkdir(exist_ok=True)
        save_mask_nifti(la_mask, img.affine, la_masks_dir / "LA_original.nii.gz")
        if lv_mask is not None:
            lv_masks_dir.mkdir(exist_ok=True)
            save_mask_nifti(lv_mask, img.affine, lv_masks_dir / "LV_original.nii.gz")

    for chamber, mask, label, masks_dir in (
        ("LA", la_mask, "LA", la_masks_dir),
        ("LV", lv_mask, "LV", lv_masks_dir),
    ):
        if mask is None:
            continue
        if label == "LV":
            # 与旧版 analysis_左室.py 一致: LV 基础体积指标 (列顺序在 LV 环带之前)
            lv_voxels = int(lv_mask.sum())
            metrics["LV体积(ml)"] = lv_voxels * voxel_vol / 1000.0
            metrics["LV体素数"] = lv_voxels
        for d in cfg.ring_distances_int():
            dilated = dilate_inplane(mask, spacing_xy, float(d))
            surr = surrounding_region(mask, dilated)
            surr_voxels = int(surr.sum())
            surr_volume = surr_voxels * voxel_vol / 1000.0

            fat = fat_in(surr, volume, fat_low, fat_high)
            fat_voxels = int(fat.sum())
            fat_volume = fat_voxels * voxel_vol / 1000.0
            fat_percent = fat_volume / surr_volume * 100 if surr_volume > 0 else 0.0
            s = hu_stats(volume, fat)

            metrics[f"{label}周围{d}mm区域体积(ml)"] = surr_volume
            metrics[f"{label}周围{d}mm区域体素数"] = surr_voxels
            metrics[f"{label}脂肪{d}mm体积(ml)"] = fat_volume
            metrics[f"{label}脂肪{d}mm体素数"] = fat_voxels
            metrics[f"{label}脂肪{d}mm占比(%)"] = fat_percent
            metrics[f"{label}脂肪{d}mm平均密度(HU)"] = s["mean"]
            metrics[f"{label}脂肪{d}mm密度标准差(HU)"] = s["std"]
            metrics[f"{label}脂肪{d}mm中位密度(HU)"] = s["median"]
            metrics[f"{label}脂肪{d}mm最小密度(HU)"] = s["min"]
            metrics[f"{label}脂肪{d}mm最大密度(HU)"] = s["max"]

            if cfg.save_masks and masks_dir is not None:
                save_mask_nifti(dilated, img.affine, masks_dir / f"{label}_dilated_{d}mm.nii.gz")
                save_mask_nifti(surr, img.affine, masks_dir / f"{label}_surrounding_{d}mm.nii.gz")
                save_mask_nifti(fat, img.affine, masks_dir / f"{label}_fat_{d}mm.nii.gz")
            del dilated, surr, fat

    # ---------- LV 周围脂肪可视化 (基于 eat_distance) ----------
    if lv_mask is not None:
        lv_fat_vis = fat_in(
            surrounding_region(lv_mask, dilate_inplane(lv_mask, spacing_xy, cfg.eat_distance_mm)),
            volume, fat_low, fat_high,
        )
        metrics.update(visualize_max_slice(
            case_dir, patient_id, volume, lv_fat_vis, slice_area_mm2, "LV脂肪", "lv_", cfg,
        ))
        if cfg.save_masks and lv_masks_dir is not None:
            save_mask_nifti(lv_fat_vis, img.affine,
                            lv_masks_dir / f"LV_fat_{cfg.eat_distance_mm}mm.nii.gz")
        del lv_fat_vis

    # ---------- 全心 EAT ----------
    whole_heart = np.zeros(shape, dtype=bool)
    for m in comps.values():
        whole_heart |= m
    heart_voxels = int(whole_heart.sum())
    heart_volume = heart_voxels * voxel_vol / 1000.0

    dilated_heart = dilate_inplane(whole_heart, spacing_xy, cfg.eat_distance_mm)
    surr_heart = surrounding_region(whole_heart, dilated_heart)
    eat_mask = fat_in(surr_heart, volume, fat_low, fat_high)
    eat_voxels = int(eat_mask.sum())
    eat_volume = eat_voxels * voxel_vol / 1000.0
    eat_ratio = eat_volume / heart_volume * 100 if heart_volume > 0 else 0.0
    s = hu_stats(volume, eat_mask)

    metrics["心脏结构体积(ml)"] = heart_volume
    metrics["心脏结构体素数"] = heart_voxels
    metrics["EAT膨胀距离(mm)"] = float(cfg.eat_distance_mm)
    metrics["EAT体积(ml)"] = eat_volume
    metrics["EAT体素数"] = eat_voxels
    metrics["EAT体积占比(%)"] = eat_ratio
    metrics["EAT平均密度(HU)"] = s["mean"]
    metrics["EAT密度标准差(HU)"] = s["std"]
    metrics["EAT中位密度(HU)"] = s["median"]
    metrics["EAT最小密度(HU)"] = s["min"]
    metrics["EAT最大密度(HU)"] = s["max"]

    if cfg.save_masks:
        eat_dir = case_dir / "EAT_masks"
        eat_dir.mkdir(exist_ok=True)
        save_mask_nifti(whole_heart, img.affine, eat_dir / "heart_whole.nii.gz")
        save_mask_nifti(dilated_heart, img.affine, eat_dir / f"heart_dilated_{cfg.eat_distance_mm}mm.nii.gz")
        save_mask_nifti(surr_heart, img.affine, eat_dir / f"heart_surrounding_{cfg.eat_distance_mm}mm.nii.gz")
        save_mask_nifti(eat_mask, img.affine, eat_dir / f"EAT_{cfg.eat_distance_mm}mm.nii.gz")
    del whole_heart, dilated_heart, surr_heart

    # ---------- EAT 最大横断面可视化 ----------
    metrics.update(visualize_max_slice(
        case_dir, patient_id, volume, eat_mask, slice_area_mm2, "EAT", "", cfg,
    ))

    metrics["分析耗时(s)"] = round(time.time() - t0, 1)

    import json
    done_marker.write_text(
        json.dumps(
            {
                "patient_id": patient_id,
                "config_version": "2.0.0",
                "config": {
                    "fat_range": [fat_low, fat_high],
                    "ring_distances_mm": list(cfg.ring_distances_mm),
                    "eat_distance_mm": cfg.eat_distance_mm,
                },
                "metrics": metrics,
                "seconds": metrics["分析耗时(s)"],
            },
            ensure_ascii=False, indent=1,
        ),
        encoding="utf-8",
    )
    return metrics


# 结果 CSV 列顺序 (与旧版一致; bookkeeping 列已删除, 新增所属分组/分析耗时)
def ordered_columns(rows: list[Dict]) -> list[str]:
    cols: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in cols:
                cols.append(k)
    return cols
