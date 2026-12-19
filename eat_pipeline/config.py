"""流水线配置与常量."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


# TotalSegmentator 心脏腔室任务输出中, 分析必需的 5 个 mask
REQUIRED_HEART_MASKS = (
    "heart_atrium_left",
    "heart_atrium_right",
    "heart_ventricle_left",
    "heart_ventricle_right",
    "heart_myocardium",
)

# 全心 EAT = LA + RA + LV + RV + 心肌 (排除主动脉、肺动脉, 与旧版一致)
HEART_COMPONENTS = REQUIRED_HEART_MASKS


@dataclass
class AnalysisConfig:
    """分析参数. 默认值与旧版 analysis_左室.py + GUI (eat_distance=10.0) 完全一致."""

    # 脂肪 CT 值阈值 (HU), 含端点
    fat_low: float = -190.0
    fat_high: float = -30.0
    # 左房 / 左室周围环带分析距离 (mm)
    ring_distances_mm: Tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
    # EAT / LV 可视化用的全心膨胀距离 (mm)
    eat_distance_mm: float = 10.0
    # 可视化纵隔窗
    window_width: float = 350.0
    window_center: float = 50.0
    # 最大脂肪横断面上下各取多少层做可视化
    vis_context_slices: int = 20
    # 可视化图参数 (与旧版一致)
    vis_figsize: Tuple[float, float] = (6.0, 6.0)
    vis_dpi: int = 150
    # overlay 颜色 RGBA
    overlay_rgb: Tuple[int, int, int] = (50, 205, 50)
    overlay_alpha: int = 220

    # 输出开关
    save_masks: bool = True
    save_visualizations: bool = True

    def ring_distances_int(self) -> Tuple[int, ...]:
        """旧版按整数 1–10 mm 循环, 保持一致."""
        return tuple(int(d) for d in self.ring_distances_mm)


@dataclass
class SegmentationConfig:
    task: str = "heartchambers_highres"
    device: str = "auto"          # auto | gpu | cpu
    timeout_s: int = 30 * 60      # 单例分割超时
    # 单线程重采样/保存: 降低内存尖峰 (本机 16GB, 曾在保存阶段 MemoryError)
    extra_args: Tuple[str, ...] = ("--nr_thr_resamp", "1", "--nr_thr_saving", "1")


@dataclass
class BatchConfig:
    """批量驱动配置."""

    input_root: Path = Path()
    work_dir: Path = Path()
    analysis_workers: int = 3     # 分析进程数 (受内存限制, 16GB 机器建议 2-4)
    overwrite: bool = False       # True 则重算已完成的分析
    skip_mr: bool = True          # MR 序列无法做 HU 脂肪分析, 自动跳过并记录
    analysis_cfg: AnalysisConfig = field(default_factory=AnalysisConfig)
    seg_cfg: SegmentationConfig = field(default_factory=SegmentationConfig)
