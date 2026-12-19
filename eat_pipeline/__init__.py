"""eat-pipeline: 心外膜/心周脂肪 CT 批量分析流水线.

功能:
- DICOM → NIfTI 转换 (dcm2niix, 失败自动回退 SimpleITK / pydicom)
- TotalSegmentator heartchambers_highres 心脏腔室分割 (GPU 优先, 失败回退 CPU)
- 左房(LA)/左室(LV) 周围脂肪 1–10 mm 分析 + 全心 EAT 分析 + 最大脂肪横断面可视化
- 断点续跑、逐例增量写 CSV、失败隔离
"""

__version__ = "2.0.0"
