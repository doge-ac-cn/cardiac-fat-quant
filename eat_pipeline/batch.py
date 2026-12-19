"""批量驱动: 发现病例 → 转换 → 分割 → 分析(进程池) → 增量写 CSV → 失败记录.

断点续跑: 
- 转换产物 original.nii.gz 存在且 convert_meta.json 校验通过 → 跳过转换
- 5 个腔室 mask 存在 → 跳过分割
- case_done.json 存在且 config 匹配 → 跳过分析
"""
from __future__ import annotations

import csv
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from .analysis import analyze_case, ordered_columns
from .config import BatchConfig, REQUIRED_HEART_MASKS
from .dicom_io import convert_case, iter_case_dirs
from .segmentation import run_segmentation

logger = logging.getLogger(__name__)


def _has_segmentation(case_out: Path) -> bool:
    return all((case_out / f"{m}.nii.gz").exists() for m in REQUIRED_HEART_MASKS)


def _analysis_worker(case_dir_str: str, cfg_dict: dict, overwrite: bool):
    """进程池 worker: 重建配置对象后执行分析. 全部参数可 pickle."""
    from dataclasses import fields

    from .config import AnalysisConfig

    kwargs = {}
    for f in fields(AnalysisConfig):
        v = cfg_dict.get(f.name)
        if v is not None:
            kwargs[f.name] = tuple(v) if isinstance(v, list) else v
    cfg = AnalysisConfig(**kwargs)
    return analyze_case(Path(case_dir_str), cfg, overwrite=overwrite)


def _wait_for_ram(min_avail_gb: float, logger) -> None:
    """可用内存不足时等待(分割与分析并行时的内存护栏)."""
    import psutil
    import time as _t

    while psutil.virtual_memory().available / 2**30 < min_avail_gb:
        logger.warning("可用内存 < %.1f GB, 等待分析进程释放...", min_avail_gb)
        _t.sleep(15)


def run_batch(cfg: BatchConfig) -> dict:
    import psutil

    work_dir: Path = cfg.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    results_csv = work_dir / "results.csv"
    failures_csv = work_dir / "failures.csv"
    skipped_csv = work_dir / "skipped.csv"

    cases = iter_case_dirs(cfg.input_root)
    logger.info("发现 %d 个候选病例目录 (根: %s)", len(cases), cfg.input_root)
    if not cases:
        return {"processed": 0, "failed": 0, "skipped": 0}

    rows: List[Dict] = []
    failures: List[Dict] = []
    skipped: List[Dict] = []
    seg_seconds_total = 0.0

    input_root = Path(cfg.input_root)

    def flush() -> None:
        if rows:
            cols = ordered_columns(rows)
            with open(results_csv, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
        if failures:
            cols = ["病例ID", "分组", "阶段", "错误"]
            with open(failures_csv, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(failures)
        if skipped:
            cols = ["病例ID", "分组", "原因"]
            with open(skipped_csv, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(skipped)

    # 先恢复已完成病例的结果, 保证重跑时 CSV 完整
    pending = []
    for case in cases:
        case_out = work_dir / case.name
        done = case_out / "case_done.json"
        rel = case.relative_to(input_root)
        group = str(rel.parent)
        if done.exists() and not cfg.overwrite:
            try:
                record = json.loads(done.read_text(encoding="utf-8"))
                if record.get("config_version") == "2.0.0":
                    m = record["metrics"]
                    m.setdefault("所属分组", group)
                    rows.append(m)
                    continue
            except Exception:  # noqa: BLE001
                pass
        pending.append((case, group))
    logger.info("已完成 %d 例 (自动恢复), 待处理 %d 例", len(rows), len(pending))

    t_all = time.time()
    n_ok = n_fail = 0

    def seg_stage(case: Path, group: str) -> None:
        """转换 + 分割 (串行, 在主进程执行; GPU 单卡无法并行)."""
        nonlocal seg_seconds_total
        case_out = work_dir / case.name
        case_out.mkdir(parents=True, exist_ok=True)
        patient_id = case.name

        # --- 转换 (失败自动重试一次, 排除瞬时环境因素) ---
        img_path = case_out / "original.nii.gz"
        if not img_path.exists():
            ok, meta = convert_case(case, case_out)
            if not ok and not (meta.get("error") and "非 CT" in meta.get("error", "")):
                logger.warning("[转换重试] %s: 30s 后重试一次", patient_id)
                time.sleep(30)
                ok, meta = convert_case(case, case_out)
            if not ok:
                reason = meta.get("error", "转换失败")
                if "非 CT" in reason and cfg.skip_mr:
                    skipped.append({"病例ID": patient_id, "分组": group, "原因": reason})
                    logger.warning("[跳过] %s: %s", patient_id, reason)
                else:
                    failures.append({"病例ID": patient_id, "分组": group,
                                     "阶段": "转换", "错误": reason})
                    logger.error("[转换失败] %s: %s", patient_id, reason)
                raise _StageSkip(reason)
            logger.info("[转换] %s 方法=%s 形状=%s 间距=%s",
                        patient_id, meta["convert_method"],
                        meta["validation"]["shape"],
                        tuple(round(z, 3) for z in meta["validation"]["zooms"]))

        # --- 分割 ---
        if not _has_segmentation(case_out):
            _wait_for_ram(5.0, logger)   # 分割峰值内存 ~4-5GB, 不足则等分析worker释放
            seg_meta = run_segmentation(img_path, case_out, cfg.seg_cfg)
            seg_seconds_total += seg_meta["seconds"]
            (case_out / "seg_meta.json").write_text(
                json.dumps(seg_meta, ensure_ascii=False, indent=1), encoding="utf-8")
            logger.info("[分割] %s device=%s 用时=%.0fs", patient_id,
                        seg_meta["device"], seg_meta["seconds"])

    # 转换+分割串行; 分析并行
    from dataclasses import asdict

    analysis_cfg_dict = asdict(cfg.analysis_cfg)
    max_workers = max(1, min(cfg.analysis_workers, max(1, psutil.cpu_count(logical=False) or 2)))
    logger.info("分析并行进程数: %d", max_workers)
    executor = ProcessPoolExecutor(max_workers=max_workers)
    futures = {}
    n_queued = 0

    try:
        for idx, (case, group) in enumerate(pending, 1):
            patient_id = case.name
            logger.info("(%d/%d) %s [%s]", idx, len(pending), patient_id, group)
            t_case = time.time()
            try:
                seg_stage(case, group)
            except _StageSkip as e:
                if str(e) and "非 CT" in str(e):
                    n_fail += 0  # skipped 已记录
                else:
                    n_fail += 1
                continue
            except Exception as e:  # noqa: BLE001
                # 兜底: 单例的任何意外异常不得中断整个批处理
                import traceback as _tb
                msg = f"{type(e).__name__}: {e}"
                logger.error("[意外错误] %s: %s", patient_id, msg)
                failures.append({"病例ID": patient_id, "分组": group,
                                 "阶段": "转换/分割", "错误": msg[:400] + " | " + _tb.format_exc()[-400:]})
                flush()
                continue

            # 分析任务入池; 内存护栏: 可用内存不足时先等已提交任务释放
            _wait_for_ram(4.5, logger)
            fut = executor.submit(_analysis_worker, str(work_dir / patient_id),
                                  analysis_cfg_dict, cfg.overwrite)
            futures[fut] = (patient_id, group)
            n_queued += 1
            if n_queued >= max_workers * 2:
                _drain(executor, futures, rows, failures, flush)
                n_queued = len(futures)
        _drain(executor, futures, rows, failures, flush, wait_all=True)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    flush()
    n_ok = len(rows)
    elapsed = time.time() - t_all
    logger.info(
        "批量完成: 成功 %d, 失败 %d, 跳过 %d, 总用时 %.1f 分钟 (其中分割 %.1f 分钟)",
        n_ok, len(failures), len(skipped), elapsed / 60, seg_seconds_total / 60,
    )
    return {
        "processed": n_ok,
        "failed": len(failures),
        "skipped": len(skipped),
        "elapsed_s": elapsed,
        "results_csv": str(results_csv),
        "failures_csv": str(failures_csv) if failures else None,
        "skipped_csv": str(skipped_csv) if skipped else None,
    }


class _StageSkip(Exception):
    """转换或分割阶段失败/跳过, 该病例不进入分析."""


def _drain(executor, futures, rows, failures, flush, wait_all=False):
    done_futures = []
    for fut in as_completed(list(futures.keys())):
        patient_id, group = futures[fut]
        try:
            m = fut.result()
            m.setdefault("所属分组", group)
            rows.append(m)
            logger.info("[分析完成] %s 耗时=%ss EAT=%.2fml", patient_id,
                        m.get("分析耗时(s)"), m.get("EAT体积(ml)", 0))
        except Exception as e:  # noqa: BLE001
            import traceback
            failures.append({"病例ID": patient_id, "分组": group, "阶段": "分析",
                             "错误": f"{e}"[:500] + " | " + traceback.format_exc()[-500:]})
            logger.error("[分析失败] %s: %s", patient_id, e)
        done_futures.append(fut)
        if not wait_all and len(done_futures) >= max(1, len(futures) // 2):
            break
    for fut in done_futures:
        futures.pop(fut, None)
    flush()
