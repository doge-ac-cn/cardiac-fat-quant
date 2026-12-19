"""CLI 入口: doctor 环境自检 / run 批量 / analyze 单例 / summarize 汇总."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def _setup_logging(verbose: bool, log_file: Path | None = None) -> None:
    fmt = "%(asctime)s %(levelname)s %(message)s"
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format=fmt, handlers=handlers)
    for noisy in ("PIL", "matplotlib", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass


def cmd_doctor(args) -> int:
    import shutil

    from .dicom_io import find_dcm2niix
    from .segmentation import cuda_available, find_totalsegmentator_exe

    ok = True

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        mark = "✓" if cond else "✗"
        print(f"[{mark}] {name} {detail}")
        if not cond:
            ok = False

    check("Python", sys.version_info >= (3, 9), sys.version.split()[0])
    try:
        import numpy, scipy, nibabel, pandas, pydicom, SimpleITK, matplotlib, psutil  # noqa
        check("核心依赖包", True, f"numpy {numpy.__version__} / scipy {scipy.__version__} / nibabel {nibabel.__version__}")
    except ImportError as e:
        check("核心依赖包", False, str(e))
    check("dcm2niix", find_dcm2niix() is not None, find_dcm2niix() or "未找到")
    ts = find_totalsegmentator_exe()
    check("TotalSegmentator", ts is not None, ts or "未找到")
    gpu = cuda_available()
    check("PyTorch CUDA", gpu, "GPU 可用" if gpu else "将使用 CPU 分割 (较慢)")
    if gpu:
        try:
            import torch
            free, total = torch.cuda.mem_get_info()
            check("显存", free / 2**30 > 4, f"可用 {free/2**30:.1f} / {total/2**30:.1f} GB")
        except Exception as e:  # noqa: BLE001
            check("显存查询", False, str(e))
    import psutil
    vm = psutil.virtual_memory()
    print(f"[i] 内存: 总 {vm.total/2**30:.1f} GB / 可用 {vm.available/2**30:.1f} GB, "
          f"CPU {psutil.cpu_count(logical=False)} 核")
    return 0 if ok else 1


def cmd_run(args) -> int:
    from .batch import run_batch
    from .config import AnalysisConfig, BatchConfig, SegmentationConfig

    acfg = AnalysisConfig(
        fat_low=args.fat_low, fat_high=args.fat_high,
        eat_distance_mm=args.eat_distance,
        ring_distances_mm=tuple(float(d) for d in range(args.ring_min, args.ring_max + 1)),
        save_masks=not args.no_masks,
        save_visualizations=not args.no_vis,
    )
    scfg = SegmentationConfig(task=args.task, device=args.device, timeout_s=args.seg_timeout * 60)
    bcfg = BatchConfig(
        input_root=Path(args.input), work_dir=Path(args.output),
        analysis_workers=args.processes, overwrite=args.overwrite,
        analysis_cfg=acfg, seg_cfg=scfg,
    )
    result = run_batch(bcfg)
    print("\n=== 批量结果 ===")
    for k, v in result.items():
        print(f"  {k}: {v}")
    if result.get("results_csv") and Path(result["results_csv"]).exists():
        from .summarize import summarize
        text = summarize(Path(result["results_csv"]), Path(args.output))
        print(text)
    elif result.get("processed", 0) == 0 and result.get("failed", 0) == 0 and result.get("skipped", 0) == 0:
        print("无任何病例被处理/失败/跳过, 请检查输入目录结构")
    return 0


def cmd_analyze(args) -> int:
    from .analysis import analyze_case
    from .config import AnalysisConfig

    cfg = AnalysisConfig(eat_distance_mm=args.eat_distance,
                         save_masks=not args.no_masks,
                         save_visualizations=not args.no_vis)
    metrics = analyze_case(Path(args.case_dir), cfg, overwrite=args.overwrite)
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    return 0


def cmd_summarize(args) -> int:
    from .summarize import summarize
    text = summarize(Path(args.results_csv), Path(args.output_dir or Path(args.results_csv).parent))
    print(text)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="eat-pipeline",
        description="心外膜/心周脂肪 CT 批量分析: 转换→分割→LA/LV/EAT 脂肪定量",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("doctor", help="环境自检")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("run", help="批量: 转换+分割+分析")
    p.add_argument("input", help="输入根目录 (递归寻找病例文件夹)")
    p.add_argument("-o", "--output", required=True, help="工作/输出目录")
    p.add_argument("--task", default="heartchambers_highres")
    p.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu"])
    p.add_argument("--processes", type=int, default=2, help="分析进程数 (16GB内存机器建议 2)")
    p.add_argument("--eat-distance", type=float, default=10.0)
    p.add_argument("--ring-min", type=int, default=1)
    p.add_argument("--ring-max", type=int, default=10)
    p.add_argument("--fat-low", type=float, default=-190.0)
    p.add_argument("--fat-high", type=float, default=-30.0)
    p.add_argument("--seg-timeout", type=int, default=30, help="单例分割超时(分钟)")
    p.add_argument("--no-masks", action="store_true", help="不保存 mask 文件")
    p.add_argument("--no-vis", action="store_true", help="不保存可视化 PNG")
    p.add_argument("--overwrite", action="store_true", help="重算已完成病例")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("analyze", help="仅分析单个病例目录 (须已含 original + 腔室 mask)")
    p.add_argument("case_dir")
    p.add_argument("--eat-distance", type=float, default=10.0)
    p.add_argument("--no-masks", action="store_true")
    p.add_argument("--no-vis", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("summarize", help="汇总 results.csv")
    p.add_argument("results_csv")
    p.add_argument("--output-dir", default="")
    p.set_defaults(func=cmd_summarize)

    args = parser.parse_args(argv)
    log_file = None
    if hasattr(args, "output") and args.output:
        log_file = Path(args.output) / "pipeline.log"
    _setup_logging(args.verbose, log_file)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
