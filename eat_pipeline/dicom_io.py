"""DICOM 发现、序列选择与 DICOM→NIfTI 转换.

转换策略 (与旧版 predict.py 相同的优先级, 但更健壮):
1. dcm2niix  (通过 @文件列表 精确转换所选序列)
2. SimpleITK ImageSeriesReader
3. pydicom 手工堆叠 (几何正确 LPS→RAS 仿射)
每一步输出都做有效性校验, 失败自动降级.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DICOM_SUFFIXES = {".dcm", ".dicom", ""}


def looks_like_dicom(path: Path) -> bool:
    """DICOM 检测: .dcm/.dicom 扩展名快速通道, 标准 DICM 魔数, 或无前导字节的裸 DICOM."""
    suffix = path.suffix.lower()
    if suffix in (".dcm", ".dicom"):
        try:
            return path.stat().st_size >= 132
        except OSError:
            return False
    try:
        if path.stat().st_size < 132:
            return False
        with open(path, "rb") as f:
            head = f.read(132)
        if head[128:132] == b"DICM":
            return True
        if head[:4] in (b"\x08\x00\x05\x00", b"\x08\x00\x08\x00", b"\x02\x00\x02\x00",
                        b"\x00\x08\x00\x00", b"\x00\x02\x00\x00"):
            return True  # 无 preamble, 直接从数据元素开始 (本批数据即此格式)
        return False
    except OSError:
        return False


# ---------------------------------------------------------------- 病例发现

def iter_dicom_files(directory: Path) -> List[Path]:
    out = []
    for p in directory.iterdir():
        if p.is_file() and p.suffix.lower() in DICOM_SUFFIXES and looks_like_dicom(p):
            out.append(p)
    return out


def iter_case_dirs(input_root: Path, exclude_marker: str = "_done") -> List[Path]:
    """在输入树中寻找"病例目录", 返回去重排序后的列表.

    规则 (适配三种布局):
    1. 平铺: 病例目录直接含 DICOM → 病例 = 该目录
    2. 序列子目录: 父目录无直接 DICOM, 且所有含 DICOM 的子目录都形如 S2/S3/S6
       → 病例 = 父目录 (多序列病例, 转换时再选最大序列)
    3. 混合: 父目录本身也直接含 DICOM → 病例 = 该含 DICOM 的目录 (其子目录序列并入选择)
    批次目录 (子目录名是病例名而非 S\\d+) 不会被误合并, 因为不满足规则 2 的全 S\\d+ 条件.
    """
    input_root = Path(input_root)
    series_dirs: List[Path] = []

    def walk(d: Path, depth: int) -> None:
        if depth > 6:
            return
        for child in sorted(d.iterdir()):
            if not child.is_dir():
                continue
            if exclude_marker in child.name:
                continue
            if iter_dicom_files(child):
                series_dirs.append(child)
            else:
                walk(child, depth + 1)

    walk(input_root, 0)
    series_dirs = sorted(set(series_dirs))
    series_set = set(series_dirs)

    import re

    def children_series_pattern_ok(parent: Path) -> bool:
        """父目录的所有含 DICOM 子目录是否都形如 S\\d+ (序列命名), 且至少 2 个."""
        subs = [c for c in series_dirs if c.parent == parent]
        if len(subs) < 2:
            return False
        return all(re.fullmatch(r"S\s*\d+", c.name.strip(), re.IGNORECASE) for c in subs)

    cases: List[Path] = []
    for sd in series_dirs:
        parent = sd.parent
        if parent in series_set:
            # 混合布局: 父目录直接含 DICOM 且本身也是序列目录 → 只保留父目录作为病例
            cases.append(parent)
        elif iter_dicom_files(parent):
            cases.append(parent)
        elif children_series_pattern_ok(parent):
            cases.append(parent)
        else:
            cases.append(sd)
    return sorted(set(cases))


# ---------------------------------------------------------------- 序列选择

@dataclass
class SeriesInfo:
    series_uid: str
    modality: str
    n_files: int
    series_number: str
    series_description: str
    slice_spacing: float
    files: List[str]

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("files")
        return d


def _read_headers(files: Sequence[Path]) -> List:
    import pydicom

    headers = []
    for f in files:
        try:
            headers.append((f, pydicom.dcmread(f, stop_before_pixels=True, force=True)))
        except Exception as e:  # noqa: BLE001
            logger.debug("跳过无法读取的文件 %s: %s", f, e)
    return headers


def _series_spacing(items) -> float:
    """由 ImagePositionPatient 在层法向上的投影差求层间距 (不可用时退回 SliceThickness)."""
    import numpy as np

    ds0 = items[0][1]
    try:
        iop = np.asarray(ds0.ImageOrientationPatient, dtype=float)
        normal = np.cross(iop[:3], iop[3:])
        proj = sorted(float(np.dot(np.asarray(ds.ImagePositionPatient, dtype=float), normal))
                      for _, ds in items)
        if len(proj) > 1:
            diffs = np.diff(proj)
            diffs = diffs[np.abs(diffs) > 1e-6]
            if len(diffs):
                return float(np.median(np.abs(diffs)))
    except Exception:  # noqa: BLE001
        pass
    st = ds0.get("SliceThickness", 1.0)
    try:
        return float(st)
    except (TypeError, ValueError):
        return 1.0   # 标签存在但值为空等情形


def choose_series(case_dir: Path) -> Tuple[Optional[SeriesInfo], List[dict]]:
    """读取目录下所有 DICOM 头, 按 SeriesInstanceUID 分组, 选择文件数最多的序列.

    平局时先比 SeriesNumber (小者优先, 即较早采集的常为平扫/首期), 再比 UID 字符串保证确定性.
    """
    files = []
    for p in sorted(case_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in DICOM_SUFFIXES and looks_like_dicom(p):
            files.append(p)
    if not files:
        return None, []

    headers = _read_headers(files)
    groups: Dict[str, List] = {}
    for f, ds in headers:
        uid = str(ds.get("SeriesInstanceUID", "unknown"))
        groups.setdefault(uid, []).append((f, ds))

    all_series = []
    for uid, items in groups.items():
        ds0 = items[0][1]
        all_series.append(
            SeriesInfo(
                series_uid=uid,
                modality=str(ds0.get("Modality", "?")),
                n_files=len(items),
                series_number=str(ds0.get("SeriesNumber", "")),
                series_description=str(ds0.get("SeriesDescription", "") or ds0.get("ProtocolName", "")),
                slice_spacing=_series_spacing(items),
                files=[str(f) for f, _ in items],
            )
        )

    best = max(
        all_series,
        key=lambda s: (s.n_files, -int(s.series_number) if s.series_number.isdigit() else 0, s.series_uid),
    )
    audit = [
        {
            "uid": s.series_uid[:16] + "...",
            "modality": s.modality,
            "n": s.n_files,
            "series_number": s.series_number,
            "description": s.series_description,
            "spacing": round(s.slice_spacing, 3),
            "chosen": s is best,
        }
        for s in sorted(all_series, key=lambda s: -s.n_files)
    ]
    return best, audit


# ---------------------------------------------------------------- 转换

def find_dcm2niix() -> Optional[str]:
    exe = shutil.which("dcm2niix")
    if exe:
        return exe
    cand = Path(sys.executable).parent / "Scripts" / ("dcm2niix.exe" if os.name == "nt" else "dcm2niix")
    if cand.exists():
        return str(cand)
    return None


def _validate_nifti(path: Path) -> dict:
    import nibabel as nib

    img = nib.load(path)
    shape = tuple(int(s) for s in img.shape)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    data_min = data_max = None
    if len(shape) == 3 and shape[2] > 1 and all(z > 0 for z in zooms):
        # 抽样校验 HU 范围, 避免整卷读取
        arr = np.asanyarray(img.dataobj)
        data_min, data_max = float(arr.min()), float(arr.max())
        return {"ok": True, "shape": shape, "zooms": zooms, "hu_min": data_min, "hu_max": data_max,
                "dtype": str(arr.dtype)}
    return {"ok": False, "shape": shape, "zooms": zooms}


def _convert_dcm2niix_dir(exe: str, dicom_dir: Path, out_path: Path, tmp: Path) -> bool:
    """平铺单序列目录: 让 dcm2niix 直接处理整个目录."""
    out_dir = tmp / "dcm2niix_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [exe, "-z", "y", "-f", "original", "-o", str(out_dir), str(dicom_dir)]
    return _run_dcm2niix(cmd, out_dir, out_path, tmp)


def _convert_dcm2niix_singlefile(exe: str, ref_file: Path, out_path: Path, tmp: Path) -> bool:
    """多序列目录: 传入所选序列的一个文件, dcm2niix 会转换其所在整个序列."""
    out_dir = tmp / "dcm2niix_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [exe, "-z", "y", "-f", "original", "-o", str(out_dir), str(ref_file)]
    return _run_dcm2niix(cmd, out_dir, out_path, tmp)


def _run_dcm2niix(cmd: List[str], out_dir: Path, out_path: Path, tmp: Path) -> bool:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                              encoding="utf-8", errors="replace")
    except (subprocess.TimeoutExpired, OSError) as e:
        logger.warning("dcm2niix 执行失败: %s", e)
        return False
    if proc.returncode != 0:
        logger.warning("dcm2niix 返回 %s: %s", proc.returncode, (proc.stderr or proc.stdout)[-500:])
        return False

    produced = sorted(out_dir.glob("original*.nii*"))
    produced = [p for p in produced if p.suffix in (".gz", ".nii")]
    if not produced:
        logger.warning("dcm2niix 无输出")
        return False
    # 可能有 ROI/二级卷等附加产物, 取体积最大者为主卷
    main = max(produced, key=lambda p: p.stat().st_size)
    shutil.move(str(main), str(out_path))
    return True


def _convert_simpleitk(files: List[Path], out_path: Path) -> bool:
    import SimpleITK as sitk

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames([str(f) for f in files])
    image = reader.Execute()
    if image.GetDimension() != 3 or image.GetSize()[2] <= 1:
        return False
    sitk.WriteImage(image, str(out_path))
    return True


def _convert_pydicom(files: List[Path], out_path: Path) -> bool:
    """手工堆叠: 按几何位置排序, 应用 Rescale, 构造正确的 LPS→RAS 仿射."""
    import nibabel as nib
    import pydicom

    datasets = []
    for f in files:
        ds = pydicom.dcmread(f, force=True)   # 本批数据无 DICM 前导, 必须 force
        datasets.append(ds)

    ds0 = datasets[0]
    iop = np.asarray(ds0.ImageOrientationPatient, dtype=float)
    row_dir = iop[:3]   # 沿列索引 c 增大的方向
    col_dir = iop[3:]   # 沿行索引 r 增大的方向
    normal = np.cross(row_dir, col_dir)

    try:
        row_spacing, col_spacing = float(ds0.PixelSpacing[0]), float(ds0.PixelSpacing[1])
    except Exception:
        row_spacing = col_spacing = 1.0

    def pos(ds):
        return np.asarray(ds.ImagePositionPatient, dtype=float)

    def key(ds):
        return float(np.dot(pos(ds), normal))

    datasets.sort(key=key)
    positions = np.array([pos(ds) for ds in datasets])
    if len(positions) > 1:
        diffs = np.diff(np.dot(positions, normal))
        slice_spacing = float(np.median(diffs)) or float(ds0.get("SliceThickness", 1.0))
    else:
        slice_spacing = float(ds0.get("SliceThickness", 1.0))

    pixels = []
    for ds in datasets:
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        inter = float(getattr(ds, "RescaleIntercept", 0.0))
        pixels.append(arr * slope + inter)
    volume = np.stack(pixels, axis=-1).astype(np.int16)  # (rows, cols, slices)

    affine = np.eye(4)
    affine[:3, 0] = col_dir * row_spacing
    affine[:3, 1] = row_dir * col_spacing
    affine[:3, 2] = normal * slice_spacing
    affine[:3, 3] = positions[0]
    # LPS → RAS
    affine[[0, 1], :] *= -1

    img = nib.Nifti1Image(volume, affine)
    img.header.set_xyzt_units("mm")
    nib.save(img, out_path)
    return True


def convert_case(case_dir: Path, out_dir: Path) -> Tuple[bool, dict]:
    """选择序列并转换为 out_dir/original.nii.gz. 返回 (成功, 元数据).

    转换策略:
    1. 平铺单序列目录 → dcm2niix 目录模式 (最快, 几何最可靠)
    2. 多序列 → dcm2niix 单文件模式 (转换该文件所在整个序列)
    3. SimpleITK (对本批无 preamble 数据解析不可靠, 仅作兜底)
    4. pydicom 手工堆叠 (按 ImagePositionPatient 几何排序, 最可靠但较慢)
    产物校验: 层片数与所选序列文件数偏差 >5% 视为失败, 降级下一方法.
    """
    info, audit = choose_series(case_dir)
    meta = {
        "case_dir": str(case_dir),
        "series_audit": audit,
        "chosen": info.to_dict() if info else None,
    }
    if info is None:
        meta["error"] = "未找到 DICOM 文件"
        return False, meta
    if info.modality != "CT":
        meta["error"] = f"模态为 {info.modality}, 非 CT, 跳过 (HU 脂肪分析仅适用于 CT)"
        return False, meta

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "original.nii.gz"
    files = [Path(f) for f in info.files]
    n_expected = len(files)
    all_files_in_case = sorted(case_dir.rglob("*"))
    single_series = len(audit) == 1

    attempts: List[Tuple[str, object]] = []
    if single_series:
        attempts.append(("dcm2niix-dir", "dir"))
    else:
        mid = files[len(files) // 2]
        attempts.append(("dcm2niix-singlefile", mid))
    attempts.append(("simpleitk", files))
    attempts.append(("pydicom", files))

    with tempfile.TemporaryDirectory(prefix="eat_conv_") as tmp_name:
        tmp = Path(tmp_name)
        exe = find_dcm2niix()
        for method, payload in attempts:
            t0 = time.time()
            try:
                if method == "dcm2niix-dir":
                    ok = exe is not None and _convert_dcm2niix_dir(exe, case_dir, out_path, tmp)
                elif method == "dcm2niix-singlefile":
                    ok = exe is not None and _convert_dcm2niix_singlefile(exe, payload, out_path, tmp)
                elif method == "simpleitk":
                    ok = _convert_simpleitk(payload, out_path)
                else:
                    ok = _convert_pydicom(payload, out_path)
                logger.info("%s: %s -> %s (%.1fs)", case_dir.name, method,
                            "ok" if ok else "failed", time.time() - t0)
            except Exception as e:  # noqa: BLE001
                ok = False
                logger.warning("%s: %s 异常: %s: %s", case_dir.name, method,
                               type(e).__name__, str(e)[:200])
                out_path.unlink(missing_ok=True)

            if not ok:
                meta[f"attempt_{method}"] = "failed"
                out_path.unlink(missing_ok=True)
                continue

            validation = _validate_nifti(out_path)
            meta[f"attempt_{method}"] = validation
            if not validation.get("ok"):
                out_path.unlink(missing_ok=True)
                continue
            n_slices = validation["shape"][2]
            if abs(n_slices - n_expected) > max(2, 0.05 * n_expected):
                logger.warning("%s: %s 输出 %d 层, 期望约 %d 层, 降级下一方法",
                               case_dir.name, method, n_slices, n_expected)
                out_path.unlink(missing_ok=True)
                continue
            got_z = validation["zooms"][2]
            if got_z <= 0 or abs(got_z - info.slice_spacing) / info.slice_spacing > 0.2:
                logger.warning("%s: %s 输出层间距 %.3fmm, 期望 %.3fmm, 几何异常, 降级下一方法",
                               case_dir.name, method, got_z, info.slice_spacing)
                out_path.unlink(missing_ok=True)
                continue
            meta["convert_method"] = method
            meta["validation"] = validation
            break
        else:
            # 所有方法都未通过校验
            meta["error"] = "dcm2niix / SimpleITK / pydicom 转换或校验均失败"
            return False, meta

        # HU 值均为整数, 统一转 int16 存储: 内存减半, 后续 TotalSegmentator/分析更省
        import nibabel as nib

        img = nib.load(out_path)
        arr = np.asanyarray(img.dataobj)
        if np.issubdtype(arr.dtype, np.floating):
            if np.all(np.isfinite(arr)) and np.all(arr == np.round(arr)) \
                    and arr.min() >= -32768 and arr.max() <= 32767:
                vol16 = arr.astype(np.int16)
                out_img = nib.Nifti1Image(vol16, img.affine, dtype=np.int16)
                out_img.header.set_xyzt_units("mm")
                nib.save(out_img, out_path)
                meta["validation"]["dtype"] = "int16"
                meta["int16_normalized"] = True

    (out_dir / "convert_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return True, meta
