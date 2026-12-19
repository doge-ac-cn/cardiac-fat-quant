"""TotalSegmentator 心脏腔室分割封装: GPU 优先, 失败回退 CPU, 输出校验."""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

from .config import REQUIRED_HEART_MASKS, SegmentationConfig

logger = logging.getLogger(__name__)


def find_totalsegmentator_exe() -> Optional[str]:
    exe = shutil.which("TotalSegmentator")
    if exe:
        return exe
    name = "TotalSegmentator.exe" if os.name == "nt" else "TotalSegmentator"
    cand = Path(sys.executable).parent / "Scripts" / name
    if cand.exists():
        return str(cand)
    return None


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def _missing_outputs(out_dir: Path) -> list[str]:
    return [m for m in REQUIRED_HEART_MASKS if not (out_dir / f"{m}.nii.gz").exists()]


def run_segmentation(
    image_path: Path,
    out_dir: Path,
    cfg: SegmentationConfig,
) -> dict:
    """对单个 NIfTI 运行 TotalSegmentator. 返回元数据 (含 device/耗时/校验结果)."""
    import time

    exe = find_totalsegmentator_exe()
    if exe is None:
        raise FileNotFoundError("未找到 TotalSegmentator 可执行文件")

    use_gpu = cfg.device == "gpu" or (cfg.device == "auto" and cuda_available())
    out_dir.mkdir(parents=True, exist_ok=True)

    attempts = ["gpu", "cpu"] if use_gpu else ["cpu"]
    last_err = None
    for i, device in enumerate(attempts):
        start = time.time()
        cmd = [
            exe, "-i", str(image_path), "-o", str(out_dir),
            "-ta", cfg.task, "--device", device,
        ]
        cmd.extend(cfg.extra_args)
        logger.info("分割 (%s): %s", device, " ".join(cmd))
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=cfg.timeout_s,
                encoding="utf-8", errors="replace",
            )
        except subprocess.TimeoutExpired as e:
            last_err = f"超时 ({cfg.timeout_s}s)"
            logger.warning("分割超时: %s", last_err)
            continue
        except OSError as e:
            last_err = str(e)
            continue

        missing = _missing_outputs(out_dir)
        if proc.returncode == 0 and not missing:
            meta = {
                "task": cfg.task,
                "device": device,
                "seconds": round(time.time() - start, 1),
                "validated": True,
            }
            if i > 0:
                meta["gpu_fallback"] = True
            return meta

        last_err = (
            f"returncode={proc.returncode}, 缺少输出: {missing}, "
            f"stderr={(proc.stderr or proc.stdout)[-800:]}"
        )
        logger.warning("分割 (%s) 失败: %s", device, last_err)
        # GPU 失败后清理可能的不完整输出, 避免半成品被当作成功
        for m in REQUIRED_HEART_MASKS:
            (out_dir / f"{m}.nii.gz").unlink(missing_ok=True)

    raise RuntimeError(f"TotalSegmentator 全部尝试失败: {last_err}")
