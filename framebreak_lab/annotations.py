"""Import lossless external alpha sequences and track their provenance."""
import json
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .artifacts import RENDER_OUTPUTS, job_lock, publish
from .core import load_job, sha256
from .products import REGION_KINDS

MATTE_OUTPUTS = ("mattes", "first-mask.png", "matting-report.json", *RENDER_OUTPUTS)


def read_mask(path, *, native=False):
    import cv2

    gray = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if gray is None or gray.ndim != 2 or gray.dtype.name not in ("uint8", "uint16"):
        raise ValueError(f"{Path(path).name} 须为单通道 8 或 16 位灰度 PNG")
    return gray if native or gray.dtype.name == "uint8" else ((gray.astype("uint32") + 128) // 257).astype("uint8")


def import_masks(job_dir, directory, origin, overwrite=False, *, rights=None):
    import cv2

    job = Path(job_dir)
    with job_lock(job), TemporaryDirectory(dir=job, prefix=".framebreak-import-") as tmp:
        spec, source = load_job(job)
        if spec.get("use") == "commercial" and not (rights or "").strip():
            raise ValueError("商业任务导入外部蒙版时，请用 --rights 记录其使用授权来源")
        if (job / "mattes").exists() and not overwrite:
            raise FileExistsError("已存在蒙版，重新导入需指定 --overwrite-mattes")
        paths = sorted(Path(directory).glob("*.png"))
        if not origin.strip() or not paths or any(p.name != f"{i:05d}.png" for i,p in enumerate(paths)):
            raise ValueError("请填写来源，并提供从 00000.png 开始连续编号的一组灰度 PNG")
        stage = Path(tmp)
        (stage / "mattes").mkdir()
        capture = cv2.VideoCapture(str(source))
        shape = None
        digest = hashlib.sha256()
        try:
            for path in paths:
                if not capture.grab():
                    raise ValueError("蒙版比源片帧数多")
                dest = stage / "mattes" / path.name
                shutil.copyfile(path, dest)
                mask = read_mask(dest)
                h, w = mask.shape
                info = spec["source_probe"]
                if shape is None:
                    shape = mask.shape
                if mask.shape != shape or abs(w / h - info["width"] / info["height"]) > .03:
                    raise ValueError(f"{path.name} 与序列尺寸或原片构图不符")
                digest.update(bytes.fromhex(sha256(dest)))
            if capture.grab():
                raise ValueError("蒙版比源片帧数少")
        finally:
            capture.release()
        shutil.copyfile(stage / "mattes" / "00000.png", stage / "first-mask.png")
        report = {"frames": len(paths), "source_sha256": spec["source_sha256"],
                  "model": "external-alpha", "origin": origin.strip(), "rights": (rights or "").strip(), "proxy": [w,h],
                  "first_mask": "first-mask.png", "mask_sequence_sha256": digest.hexdigest()}
        (stage / "matting-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
        publish(job, stage, MATTE_OUTPUTS)
        return report


def import_regions(job_dir, kind, source_path, overwrite=False):
    """Register a static region or one mask per source frame in input coordinates."""
    import cv2

    source_path, job = Path(source_path), Path(job_dir)
    if kind not in REGION_KINDS:
        raise ValueError("未知区域类型")
    name = f"region-{kind}"
    with job_lock(job), TemporaryDirectory(dir=job, prefix=".framebreak-region-") as tmp:
        spec, video = load_job(job)
        if (job / name).exists() and not overwrite:
            raise FileExistsError("同类区域已存在，重导请使用 --overwrite")
        static = source_path.is_file()
        paths = [source_path] if static else sorted(source_path.glob("*.png"))
        if (not paths or (static and source_path.suffix.lower() != ".png")
                or (not static and any(path.name != f"{i:05d}.png" for i, path in enumerate(paths)))):
            raise ValueError("请提供单张 PNG，或从 00000.png 开始连续编号的逐帧区域蒙版")
        stage = Path(tmp)
        folder = stage / name
        folder.mkdir()
        cap = None if static else cv2.VideoCapture(str(video))
        dig = hashlib.sha256()
        shape = None
        try:
            for i, path in enumerate(paths):
                if cap is not None and not cap.grab():
                    raise ValueError("区域蒙版比原片帧数多")
                output = folder / ("static.png" if static else path.name)
                shutil.copyfile(path, output)
                mask = read_mask(output)
                h, w = mask.shape
                info = spec["source_probe"]
                if shape is None:
                    shape = mask.shape
                if mask.shape != shape or abs(w / h - info["width"] / info["height"]) > .03:
                    raise ValueError(f"{path.name} 与序列尺寸或原片构图不符")
                dig.update(bytes.fromhex(sha256(output)))
            if cap is not None and cap.grab():
                raise ValueError("区域蒙版比原片帧数少")
        finally:
            if cap is not None:
                cap.release()
        report = {"kind": kind, "static": static, "frames": len(paths), "size": [w, h],
                  "source_sha256": spec["source_sha256"], "sequence_sha256": dig.hexdigest()}
        (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        publish(job, stage, (name, *RENDER_OUTPUTS))
        return report
