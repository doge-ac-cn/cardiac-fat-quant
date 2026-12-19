"""结果汇总: 均值±标准差摘要 (打印 + summary.txt)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import pandas as pd

logger = logging.getLogger(__name__)

KEY_METRICS = [
    "LA体积(ml)",
    "LV体积(ml)",
    "心脏结构体积(ml)",
    "EAT体积(ml)",
    "EAT体积占比(%)",
    "EAT平均密度(HU)",
    "LA脂肪10mm体积(ml)",
    "LV脂肪10mm体积(ml)",
    "EAT最大横断面面积(mm²)",
    "LV脂肪最大横断面面积(mm²)",
]


def summarize(results_csv: Path, out_dir: Path) -> str:
    df = pd.read_csv(results_csv, encoding="utf-8-sig")
    lines: List[str] = []
    lines.append(f"病例数: {len(df)}")
    if "所属分组" in df.columns:
        lines.append("")
        lines.append("分组统计:")
        g = df.groupby("所属分组")[KEY_METRICS].agg(["mean", "std"]).round(3)
        lines.append(g.to_string())
    lines.append("")
    lines.append("总体统计 (mean ± std):")
    for col in KEY_METRICS:
        if col in df.columns:
            lines.append(f"  {col}: {df[col].mean():.3f} ± {df[col].std():.3f}")
    text = "\n".join(lines)
    out_path = Path(out_dir) / "summary.txt"
    out_path.write_text(text, encoding="utf-8")
    logger.info("汇总已保存: %s", out_path)
    return text
