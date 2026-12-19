# cardiac-fat-quant · 心脏周围脂肪 CT 批量定量流水线

**English version below / 英文版本见文末 [English](#english)**

自动化流水线:CT DICOM → 心脏腔室自动分割 → 左房/左室周围脂肪、心外膜脂肪(EAT)定量与质控可视化。

## 流程

```
DICOM 病例目录
   │  dcm2niix(自动回退 SimpleITK → pydicom)
   ▼
original.nii.gz
   │  TotalSegmentator -ta heartchambers_highres (GPU 优先,失败回退 CPU)
   ▼
5 个腔室 mask (LA/RA/LV/RV/心肌)
   │  面内膨胀环带(逐层精确 EDT,与逐层循环膨胀逐体素一致)
   ▼
results.csv + LA_masks/ LV_masks/ EAT_masks/ visualizations*/ + summary.txt
```

## 分析内容

- **LA 左房周围脂肪**:1–10 mm 环带体积/脂肪体积/占比/HU 统计
- **LV 左室周围脂肪**:同上(1–10 mm)+ 可视化
- **EAT 心外膜脂肪**:全心(LA+RA+LV+RV+心肌,不含主动脉/肺动脉)膨胀 10 mm 内脂肪
- **脂肪阈值**:−190 ~ −30 HU(含端点,可调)
- **可视化**:脂肪面积最大横断面 ±20 层,纵隔窗 WW350/WL50,绿色叠加

## 本项目输出的全部数据(论文取材清单)

| 输出 | 内容 | 对应论文常用指标 |
|---|---|---|
| `results.csv`(每例一行) | 见下方列族明细 | 任意组合均可作为论文指标 |
| ├ LA 基础 | LA 体积、体素数、平均/标准差/中位/最小/最大 HU | 左房容积(CLA) |
| ├ LA 周围 1–10 mm | 每个距离的环带体积、脂肪体积、脂肪占比、HU 统计 | 左房周围脂肪(PAT/PAV) |
| ├ LV 基础与周围 1–10 mm | 同 LA 格式 | 左室周围脂肪 |
| ├ EAT | 膨胀距离、EAT 体积、体素数、EAT/全心体积比、HU 统计 | 心外膜脂肪体积(EATV) |
| └ 最大横断面 | EAT 与 LV 脂肪的最大轴位脂肪面积(mm²)与切片索引 | 单层最大脂肪面积 |
| `<病例>/LA_masks/, LV_masks/` | 环带/脂肪/膨胀 mask(NIfTI) | 分割效果展示、组图 |
| `<病例>/EAT_masks/` | 全心、膨胀体、环带、EAT mask | 同上 |
| `<病例>/visualizations/, visualizations_lv/` | 最大断面 ±20 层原图+叠加 PNG | 论文图、质控 |
| `summary.txt` | 分组 mean±std | 描述性统计初稿 |
| `case_done.json` | 每例参数快照与全部指标 | 方法学可复现性证据 |
| `convert_meta.json` / `seg_meta.json` | 序列选择审计、分割设备与耗时 | 方法学描述细节 |

> 只需要其中一部分指标完全没问题——CSV 是宽表,按列取用即可;`--no-masks --no-vis` 可精简输出。

---

## 分割方法详解(方法学,供论文引用)

### 1. 图像预处理

1. **序列选择**:读取病例目录下全部 DICOM 头,按 `SeriesInstanceUID` 分组,选取**层片数最多**的 CT 序列(平局时取 `SeriesNumber` 较小者);多期扫描自动落在目标期相,选择过程完整记录于 `convert_meta.json` 的 `series_audit` 字段以供溯源。
2. **格式转换**:dcm2niix(v1.0.20250505)转换为压缩 NIfTI(`-z y`);转换失败自动依次回退 SimpleITK、pydicom(几何排序堆叠)。转换产物经两级校验——层片数与序列文件数偏差 ≤5%、层间距与 DICOM 头几何(层法向投影中位差)偏差 ≤20%——不通过则降级下一转换器。
3. **HU 归一化**:像素值应用 RescaleSlope/Intercept 后为整数 HU,统一以 int16 存储(与原始 HU 逐值一致)。

### 2. 心脏腔室分割(TotalSegmentator · heartchambers_highres)

- **模型与框架**:TotalSegmentator v2.14.0,`heartchambers_highres` 任务,底层为 nnU-Net v2 自配置 U-Net。
- **二阶段推理**:先由低分辨率模型(3 mm)粗定位心脏区域并裁剪 ROI,再以**亚毫米分辨率模型**(0.727×0.723×1.0 mm)在 ROI 内精细分割,最后回采样至原始体素网格并做后处理(移除心脏 +10 mm 以外的离群分割)。
- **输出结构(7 个)**:心肌、左心房、右心房、左心室、右心室、主动脉、肺动脉。脂肪分析使用前 5 个(全心 = 四腔室 + 心肌,**不含**主动脉与肺动脉)。
- **训练数据**:1559 例 CT(1502 训练 / 57 验证),由**同期配对**的增强与非增强扫描构成——增强图上标注后经非线性配准传递到非增强图,训练时双模态同喂。因此模型对**增强(CCTA)与非增强(平扫)CT 均适用**。
- **官方精度**:
  - `heartchambers_highres` 官方验证集**全类别平均 Dice = 0.950**([官方模型详情](https://github.com/wasserth/TotalSegmentator/blob/master/resources/heartchambers_highres_details.md));
  - 主论文逐结构结果(v1 `total` 任务):心肌 0.937、左房 0.941、左室 0.955、右房 0.939、右室 0.949、肺动脉 0.927,对应归一化表面距离(NSD)0.969–0.976([官方逐结构结果](https://github.com/wasserth/TotalSegmentator/blob/master/resources/results_all_classes_v1.json));
  - 训练集覆盖不同扫描仪、机构与扫描协议(多中心),对外部验证集(LCTSC)保持稳健。
- **本流水线运行配置**:`--device gpu`(NVIDIA RTX 3060 Laptop 6 GB,单例约 2–2.5 分钟;无 GPU 自动回退 CPU),`--nr_thr_resamp 1 --nr_thr_saving 1`(限制线程降低内存峰值)。每例分割后强制校验 5 个腔室 mask 齐全方可进入分析;并保存逐层叠加质控图供人工抽验。
- **授权说明**:`heartchambers_highres` 为授权任务,学术用途可[免费申请许可](https://backend.totalsegmentator.com/license-academic/)后经 `totalseg_set_license` 激活。

### 3. 脂肪定量

- **阈值**:脂肪 = CT 值 **−190 ~ −30 HU**(含端点),心脏脂肪 CT 定量文献最常用区间;`--fat-low/--fat-high` 可调。
- **心房/心室周围脂肪(逐层环带法)**:以左房(左室)mask 为种子,面内椭圆结构元逐层膨胀(半径 rx=⌈d/spacingₓ⌉、ry=⌈d/spacing_y⌉,不跨层)得 d=1…10 mm 膨胀体;环带 = 膨胀体 ∖ 原 mask;环带内脂肪体素即"周围 d mm 脂肪"。
- **EAT**:全心 mask(四腔室+心肌)膨胀 10 mm,环带内脂肪即 EAT;同时输出 EAT/全心体积比。
- **体积与密度**:体积 = 体素数 × 体素体积;每区域输出平均/标准差/中位/最小/最大 HU。
- **最大脂肪横断面**:逐轴位层统计脂肪面积取最大层,报告面积(mm²)与切片索引,输出 ±20 层质控图。
- **可复现性**:全部参数记录于每例 `case_done.json`;关键版本固定(TotalSegmentator 2.14.0 / nnunetv2 2.6.0 / torch 2.5.1 / dcm2niix 1.0.20250505);膨胀算法与逐层 `scipy.ndimage.binary_dilation` 椭圆 footprint 逐体素一致(仓库含等价性单元测试)。

### 4. 论文方法学段落模板(通用版,可直接改写)

> **中文**:采用基于 nnU-Net v2 的 TotalSegmentator(v2.14.0)`heartchambers_highres` 任务自动分割左心房、右心房、左心室、右心室及心肌。该模型在 1559 例同期配对增强/非增强 CT 上训练,以亚毫米分辨率(0.73×0.72×1.0 mm)推理,官方验证集全类别平均 Dice 系数为 0.950,心脏各结构 Dice 0.927–0.955。在 DICOM 原始 CT 值图像上,以 −190~−30 HU 定义脂肪;将左心房(左心室)mask 沿轴位面内以椭圆结构元逐层膨胀 1–10 mm,膨胀环带内的脂肪体素定义为心房(心室)周围脂肪;将全心(四腔室+心肌)mask 膨胀 10 mm,环带内脂肪定义为心外膜脂肪(不含主动脉及肺动脉周围脂肪)。体积由体素数乘以体素体积计算,并统计各区域 CT 值。全部自动分割结果经逐层叠加图人工质控。
>
> **English**: Cardiac chambers (left/right atria, left/right ventricles, and myocardium) were automatically segmented using the `heartchambers_highres` task of TotalSegmentator v2.14.0, built on nnU-Net v2. The model was trained on 1559 paired contrast-enhanced and non-contrast CT scans acquired in the same session and infers at sub-millimeter resolution (0.73 × 0.72 × 1.0 mm); the reported mean Dice score across all classes on the official validation set was 0.950, with per-structure Dice scores of 0.927–0.955 for cardiac structures. Adipose tissue was defined as voxels between −190 and −30 HU on the original CT-value images. Peri-atrial and peri-ventricular fat were quantified by dilating the left atrial (left ventricular) mask with an in-plane elliptical structuring element slice-by-slice at 1–10 mm intervals matched to voxel spacing. Epicardial adipose tissue (EAT) was defined as fat voxels within a 10-mm dilation of the whole-heart mask (four chambers plus myocardium), excluding the aorta and pulmonary artery. Volumes were computed as voxel counts multiplied by voxel volume, and HU statistics were derived for each region. All automated segmentations were visually quality-controlled via slice-wise overlay images.

---

## 与大模型协作撰写方法部分:提问模板与回答示例

论文往往**只用到本流水线输出的一部分**(比如只用 EAT 体积和 5 mm 左房周围脂肪)。下面给一个通用提问模板——把方括号里的内容换成你论文实际使用的数据,直接发给任意大模型,即可得到贴合你论文的方法段草稿、需报告参数清单与参考文献。

### 提问模板(复制后填空)

```text
我在写一篇临床研究论文的"方法"部分,心脏 CT 脂肪定量按如下流水线完成,
请帮我撰写方法学段落(中文,可另给英文),并列出必须在文中报告的参数清单和参考文献。

【流水线】
1. 分割:TotalSegmentator v2.14.0,任务 heartchambers_highres(nnU-Net v2 框架),
   亚毫米分辨率推理(0.73×0.72×1.0 mm),官方验证集全类别平均 Dice 0.950,
   心脏各结构 Dice 0.927–0.955;训练数据为 1559 例同期配对增强/非增强 CT。
2. 脂肪定义:CT 值 −190 ~ −30 HU。
3. 几何定义(只用我勾选的部分):
   [ ] EAT:全心(四腔室+心肌)mask 膨胀 [10] mm 内的脂肪
   [ ] 左房周围脂肪:左房 mask 面内逐层椭圆膨胀 [1–10] mm 环带内脂肪
   [ ] 左室周围脂肪:同上(左室)
   [ ] 最大脂肪横断面:逐层脂肪面积最大层及其面积(mm²)
   [ ] 其他:____
4. 体积计算:体素数 × 体素体积;HU 统计(平均/标准差等)。
5. 质控:逐层脂肪叠加图人工核查;形状异常/缺失病例剔除。

【我的论文实际用到的数据】(从 results.csv 中取用)
[例:EAT体积(ml)、LA脂肪5mm体积(ml)、LA脂肪5mm占比(%);未使用 LV 与最大横断面数据]

【补充要求】
[例:按 Radiology: Artificial Intelligence 格式;给中文段落+英文段落;
    说明我需要写明哪些版本号;帮我列出引用文献的完整格式]
```

### 回答示例(假设论文只用了 EAT 体积 + LA 5 mm 周围脂肪)

**方法段草稿(中文):**

> 心脏腔室分割采用基于 nnU-Net v2 的全自动分割工具 TotalSegmentator(v2.14.0)的 `heartchambers_highres` 任务完成,该任务以亚毫米分辨率(0.73×0.72×1.0 mm)自动勾画左心房、右心房、左心室、右心室、心肌、主动脉与肺动脉;官方验证集上全类别平均 Dice 系数为 0.950,心脏各结构 Dice 为 0.927–0.955[1,2]。心外膜脂肪(EAT)定义为全心(四个心腔与心肌,不含主动脉及肺动脉)表面 10 mm 范围内、CT 值介于 −190~−30 HU 的脂肪体素[3];左心房周围脂肪(PAT)定义为左心房 mask 面内逐层椭圆膨胀 5 mm 形成的环带内同阈值脂肪体素。脂肪体积由体素数乘以体素体积得出,并计算 EAT 与全心体积之比。所有自动分割结果经逐层脂肪叠加图人工质控,形状明显异常者(比例 <[x]%)被剔除。

**必须报告的参数清单(审稿人常问):**

| 项目 | 本流水线的值 |
|---|---|
| 分割工具与版本 | TotalSegmentator 2.14.0,task = heartchambers_highres |
| 分割框架 | nnU-Net v2(引用 Isensee 2021) |
| 分割精度依据 | 官方验证集平均 Dice 0.950;心脏结构 0.927–0.955 |
| 使用的腔室 | 全心 = LA+RA+LV+RV+心肌(如只用 EAT 也要写全,因为 EAT 由全心定义) |
| 脂肪阈值 | −190 ~ −30 HU |
| 环带距离 | EAT 10 mm;LA 5 mm(按你实际选择) |
| 膨胀方式 | 轴位面内椭圆结构元,逐层(不跨层),半径按体素间距换算 |
| 体积算法 | 体素数 × 体素体积(mm³→mL) |
| 质控 | 逐层叠加图人工核查;剔除标准 |
| 输入数据 | 增强/非增强 CT(注明本研究的扫描类型) |

**注意(大模型回答里容易被忽略、但审稿人会挑的点):**

1. EAT 的定义依赖"全心 mask",即使论文不用右心数据,方法里也要写明全心由四腔室+心肌构成、不含主动脉与肺动脉——否则 EAT 口径无法复现。
2. "周围脂肪"务必写明是**面内逐层膨胀**(不是三维膨胀),以及距离是基于物理 mm(按体素间距换算),不同层厚/FOV 的数据才可比。
3. 写明工具版本号与是否用 GPU 推理(不影响结果,但影响可复现性描述)。
4. 如果同时报告了最大脂肪横断面面积,需说明该值依赖扫描覆盖范围(不同覆盖范围的最大层面积不可直接比较)。
5. 引用清单见下方[参考文献](#参考文献)。

---

## 参考文献

1. Wasserthal J, Breit H-C, Meyer MT, et al. **TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images.** *Radiology: Artificial Intelligence.* 2023;5(6):e230024. doi:[10.1148/ryai.230024](https://doi.org/10.1148/ryai.230024)(预印本:[arXiv:2208.05868](https://arxiv.org/abs/2208.05868))
2. Wasserthal J, et al. **heartchambers_highres 模型详情**. TotalSegmentator 官方仓库. [resources/heartchambers_highres_details.md](https://github.com/wasserth/TotalSegmentator/blob/master/resources/heartchambers_highres_details.md)
3. Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. **nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.** *Nature Methods.* 2021;18:203–211. doi:[10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z)
4. Li X, Morgan PS, Ashburner J, Smith J, Rorden C. **The first step for neuroimaging data analysis: DICOM to NIfTI conversion.** *J Neurosci Methods.* 2016;264:47–56.
5. 独立第三方评估示例(以 `heartchambers_highres` 为基线):arXiv:[2510.06090](https://arxiv.org/abs/2510.06090)

> 注:引用时请以官方论文与仓库页面为准;TotalSegmentator 声明其非医疗器械、不用于临床诊断用途(研究用途需自行完成质控)。

## 安装

```powershell
pip install -r requirements.txt
pip install -e .   # 可编辑安装, 提供 eat-pipeline 命令
# GPU 加速分割(推荐,RTX 显卡):
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
# heartchambers_highres 需学术许可(免费): totalseg_set_license -l aca_xxx
```

## 使用

```powershell
# 环境自检
eat-pipeline doctor

# 全量批处理(断点续跑,中断后重跑同一条命令即可)
eat-pipeline run "F:\EAT待分析" -o "D:\EAT结果" --processes 2
# 或直接: .\run_full_batch.ps1

# 仅分析单个已分割病例
eat-pipeline analyze "D:\EAT结果\<病例>"
```

---

<a id="english"></a>
# cardiac-fat-quant · CT Batch Quantification of Peri-cardiac Adipose Tissue (English)

An automated pipeline: CT DICOM → automatic cardiac chamber segmentation → quantification and QC visualization of peri-atrial, peri-ventricular and epicardial adipose tissue (EAT).

## Pipeline

```
DICOM case folders
   │  dcm2niix (auto-fallback: SimpleITK → pydicom)
   ▼
original.nii.gz
   │  TotalSegmentator -ta heartchambers_highres (GPU first, CPU fallback)
   ▼
5 chamber masks (LA / RA / LV / RV / myocardium)
   │  in-plane elliptical dilation rings (exact per-slice EDT)
   ▼
results.csv + LA_masks/ LV_masks/ EAT_masks/ visualizations*/ + summary.txt
```

## Outputs (menu for your paper)

| Output | Content | Typical paper metric |
|---|---|---|
| `results.csv` (one row per case) | see column families below | any combination |
| ├ LA base | LA volume, voxel count, HU stats | LA volume |
| ├ LA rings 1–10 mm | ring volume, fat volume, fat %, HU stats per distance | peri-atrial fat volume (PAT) |
| ├ LV base & rings 1–10 mm | same format as LA | peri-ventricular fat |
| ├ EAT | dilation distance, EAT volume, EAT/heart volume ratio, HU stats | EAT volume (EATV) |
| └ max cross-section | largest axial fat area (mm²) & slice index (EAT and LV) | single-slice max fat area |
| `<case>/LA_masks/, LV_masks/, EAT_masks/` | NIfTI masks | figures, QC |
| `<case>/visualizations*/, visualizations_lv/` | ±20 slices around max-fat slice, original + green overlay PNGs | figures, QC |
| `summary.txt` | grouped mean ± std | descriptive stats draft |
| `case_done.json`, `convert_meta.json`, `seg_meta.json` | per-case parameter snapshot, series-selection audit, device/timing | reproducibility evidence |

Using only a subset is fine — the CSV is a wide table; `--no-masks --no-vis` trims output.

## Segmentation methodology (for manuscript)

### 1. Preprocessing

1. **Series selection**: all DICOM headers are read, grouped by `SeriesInstanceUID`; the **series with the most slices** is selected (ties → smaller `SeriesNumber`). The full audit trail is stored in `convert_meta.json`.
2. **Conversion**: dcm2niix (v1.0.20250505) → compressed NIfTI; on failure falls back to SimpleITK, then pydicom (geometry-sorted stacking). Outputs are validated (slice count within 5% of series file count; slice spacing within 20% of DICOM header geometry) before acceptance.
3. **HU normalization**: RescaleSlope/Intercept applied; volumes stored as int16 with values identical to original HU.

### 2. Cardiac chamber segmentation (TotalSegmentator · heartchambers_highres)

- **Model**: TotalSegmentator v2.14.0, `heartchambers_highres` task, built on nnU-Net v2.
- **Two-stage inference**: a low-resolution (3 mm) model localizes the heart and crops the ROI; a **sub-millimeter model (0.727 × 0.723 × 1.0 mm)** segments within the ROI; results are resampled back and post-processed (segments outside heart +10 mm removed).
- **Outputs (7 structures)**: myocardium, left/right atria, left/right ventricles, aorta, pulmonary artery. The fat analysis uses the first five (whole heart = 4 chambers + myocardium, **excluding** aorta and pulmonary artery).
- **Training data**: 1559 CTs (1502 train / 57 validation) as **same-session paired contrast + non-contrast scans**; annotations made on contrast images and transferred via non-linear registration. The model therefore works on both contrast-enhanced (CCTA) and non-contrast CT.
- **Official accuracy**:
  - `heartchambers_highres` official validation: **mean Dice across all classes = 0.950** ([official model details](https://github.com/wasserth/TotalSegmentator/blob/master/resources/heartchambers_highres_details.md));
  - main-paper per-structure results (v1 `total` task): myocardium 0.937, LA 0.941, LV 0.955, RA 0.939, RV 0.949, pulmonary artery 0.927; NSD 0.969–0.976 ([official per-structure results](https://github.com/wasserth/TotalSegmentator/blob/master/resources/results_all_classes_v1.json));
  - training data span multiple scanners, institutions and protocols; robust on the external LCTSC validation set.
- **Run configuration**: `--device gpu` (RTX 3060 Laptop 6 GB, ≈2–2.5 min/case; automatic CPU fallback), `--nr_thr_resamp 1 --nr_thr_saving 1`. A case enters analysis only if all 5 chamber masks pass presence checks; slice-wise overlay images are saved for visual QC.
- **License**: `heartchambers_highres` is a licensed task — free academic licenses are available ([apply here](https://backend.totalsegmentator.com/license-academic/)); activate with `totalseg_set_license`.

### 3. Fat quantification

- **Threshold**: fat = CT value **−190 to −30 HU** (inclusive), the most widely used range in cardiac fat CT literature; adjustable via `--fat-low/--fat-high`.
- **Peri-atrial / peri-ventricular fat (slice-wise ring method)**: the left-atrial (left-ventricular) mask is dilated in-plane with an elliptical structuring element per slice (radii rx = ⌈d/spacingₓ⌉, ry = ⌈d/spacing_y⌉; no cross-slice spreading) to d = 1…10 mm; the ring = dilated ∖ original mask; fat voxels within the ring are the "peri-chamber fat at d mm".
- **EAT**: fat within a 10-mm in-plane dilation of the whole-heart mask (4 chambers + myocardium); EAT/whole-heart volume ratio is also reported.
- **Volume & density**: volume = voxel count × voxel volume; mean/SD/median/min/max HU per region.
- **Max-fat cross-section**: largest axial fat area (mm²) and its slice index; ±20 slices of original + overlay PNGs are saved.
- **Reproducibility**: all parameters are recorded per case in `case_done.json`; key versions pinned (TotalSegmentator 2.14.0 / nnunetv2 2.6.0 / torch 2.5.1 / dcm2niix 1.0.20250505); the dilation is voxel-for-voxel identical to per-slice `scipy.ndimage.binary_dilation` with an elliptical footprint (unit-tested).

### 4. Manuscript paragraph template (generic)

> Cardiac chambers (left/right atria, left/right ventricles, and myocardium) were automatically segmented using the `heartchambers_highres` task of TotalSegmentator v2.14.0, built on nnU-Net v2. The model was trained on 1559 paired contrast-enhanced and non-contrast CT scans acquired in the same session and infers at sub-millimeter resolution (0.73 × 0.72 × 1.0 mm); the reported mean Dice score across all classes on the official validation set was 0.950, with per-structure Dice scores of 0.927–0.955 for cardiac structures [1,2]. Adipose tissue was defined as voxels between −190 and −30 HU on the original CT-value images [3]. EAT was defined as fat voxels within a 10-mm dilation of the whole-heart mask (four chambers plus myocardium), excluding the aorta and pulmonary artery; peri-atrial fat was defined as fat voxels within a 5-mm in-plane dilation ring of the left atrial mask. Volumes were computed as voxel counts multiplied by voxel volume, and EAT-to-whole-heart-volume ratios were derived. All automated segmentations were visually quality-controlled via slice-wise overlay images.

### 5. Prompting an LLM to draft YOUR methods section

Papers typically use **only part** of the pipeline outputs. Copy this template, fill the brackets with what your paper actually used, and send it to any LLM:

```text
I am writing the Methods section of a clinical paper. Cardiac CT fat quantification
was performed with the following pipeline. Please draft the Methods paragraph
(English, and Chinese if possible), list the parameters that must be reported,
and provide references.

[Pipeline]
1. Segmentation: TotalSegmentator v2.14.0, task heartchambers_highres (nnU-Net v2),
   sub-millimeter inference (0.73×0.72×1.0 mm), official validation mean Dice 0.950,
   cardiac structures Dice 0.927–0.955; trained on 1559 paired contrast/non-contrast CTs.
2. Fat definition: CT value −190 to −30 HU.
3. Geometry (tick only what my paper uses):
   [ ] EAT: fat within [10] mm dilation of whole-heart mask (4 chambers + myocardium)
   [ ] Peri-LA fat: fat within in-plane elliptical dilation rings of LA mask at [1–10] mm
   [ ] Peri-LV fat: same for LV
   [ ] Max-fat axial cross-section area (mm²)
4. Volumes = voxel count × voxel volume; HU statistics per region.
5. QC: manual review of slice-wise fat overlays; exclusions documented.

[Data my paper actually uses from results.csv]
[e.g., EAT volume (ml), LA fat 5 mm volume (ml), LA fat 5 mm ratio (%); no LV data]

[Extra requirements]
[e.g., Radiology:AI style; English + Chinese; which version numbers to state; full citations]
```

The model will return a methods draft, a must-report parameter table (tool/version, task, Dice evidence, chambers used, HU threshold, ring distances, dilation method, volume algorithm, QC) and citations. Key points an LLM may forget but reviewers check:

1. EAT depends on the **whole-heart** mask — state its composition (4 chambers + myocardium, excluding aorta/pulmonary artery) even if you never use right-heart data.
2. State that rings are **in-plane, slice-by-slice** dilations with physical distances (spacing-aware) — otherwise cross-dataset comparability is unclear.
3. State tool version and device (GPU/CPU) for reproducibility.
4. Max-fat cross-section area depends on scan coverage — avoid cross-cohort comparison without care.

## References

1. Wasserthal J, et al. **TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images.** *Radiology: Artificial Intelligence.* 2023;5(6):e230024. doi:[10.1148/ryai.230024](https://doi.org/10.1148/ryai.230024) (preprint: [arXiv:2208.05868](https://arxiv.org/abs/2208.05868))
2. Wasserthal J, et al. **heartchambers_highres model details.** TotalSegmentator repository. [link](https://github.com/wasserth/TotalSegmentator/blob/master/resources/heartchambers_highres_details.md)
3. Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. **nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.** *Nature Methods.* 2021;18:203–211. doi:[10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z)
4. Li X, Morgan PS, Ashburner J, Smith J, Rorden C. **The first step for neuroimaging data analysis: DICOM to NIfTI conversion.** *J Neurosci Methods.* 2016;264:47–56.
5. Independent third-party evaluation example: arXiv:[2510.06090](https://arxiv.org/abs/2510.06090)

> Note: TotalSegmentator is not a medical device and is not intended for clinical diagnostic use; for research use, perform your own QC.

## Installation / Usage

```powershell
pip install -r requirements.txt
pip install -e .
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124  # GPU

eat-pipeline doctor                                            # environment check
eat-pipeline run "F:\EAT待分析" -o "D:\EAT结果" --processes 2   # full batch (resumable)
eat-pipeline analyze "D:\EAT结果\<case>"                        # single case
```
