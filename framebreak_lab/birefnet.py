"""Pinned MIT BiRefNet video path with explicit subject selection and optical flow."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from .annotations import MATTE_OUTPUTS, read_mask
from .artifacts import job_lock, publish
from .core import load_job, sha256
from .matting import proxy_size
from .products import BIREFNET_REPO, BIREFNET_REVISION


def predictor(device):
    import cv2
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageSegmentation

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前环境没有可用的 CUDA GPU")
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForImageSegmentation.from_pretrained(
        BIREFNET_REPO, revision=BIREFNET_REVISION, trust_remote_code=True, use_safetensors=True
    ).to(device=device, dtype=dtype).eval()
    weights = Path(snapshot_download(BIREFNET_REPO, revision=BIREFNET_REVISION, local_files_only=True))
    weight_files = sorted(weights.rglob("*.safetensors"))
    if not weight_files:
        raise RuntimeError("锁版模型已加载，但本地找不到可核验的 safetensors 权重")
    predict_metadata = {"weight_sha256": {str(path.relative_to(weights)): sha256(path) for path in weight_files},
                        "runtime": {"torch": torch.__version__, "cuda": torch.version.cuda,
                                    "device_name": torch.cuda.get_device_name() if device == "cuda" else "CPU"}}
    mean = np.array([.485, .456, .406], dtype=np.float32)
    std = np.array([.229, .224, .225], dtype=np.float32)

    def predict(image):
        height, width = image.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(image, (1024, 1024)), cv2.COLOR_BGR2RGB)
        sample = ((rgb.astype("float32") / 255 - mean) / std).transpose(2, 0, 1).copy()
        with torch.inference_mode():
            out = model(torch.from_numpy(sample)[None].to(device=device, dtype=dtype))[-1].sigmoid()
            alpha = out[0, 0].float().cpu().numpy()
        return cv2.resize(alpha, (width, height), interpolation=cv2.INTER_LINEAR)

    predict.metadata = predict_metadata
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        predict.peak_memory = torch.cuda.max_memory_allocated
    return predict, device


def infer_birefnet(job_dir, first_mask=None, max_side=1280, device="auto", overwrite=False):
    job = Path(job_dir)
    with job_lock(job), TemporaryDirectory(dir=job, prefix=".framebreak-birefnet-") as tmp:
        spec, source = load_job(job)
        if (job / "mattes").exists() and not overwrite:
            raise FileExistsError("已存在蒙版；重跑请显式使用 --overwrite-mattes")
        predict, actual_device = predictor(device)
        stage = Path(tmp)
        report = create_sequence(stage, spec, source, predict, first_mask, max_side)
        report.update(model=BIREFNET_REPO, revision=BIREFNET_REVISION, license="MIT", device=actual_device)
        report.update(getattr(predict, "metadata", {}))
        if hasattr(predict, "peak_memory"):
            report["peak_gpu_memory_bytes"] = predict.peak_memory()
        (stage / "matting-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        publish(job, stage, MATTE_OUTPUTS)
        return report


def create_sequence(stage, spec, source, predict, first_mask=None, max_side=1280):
    import cv2
    import numpy as np

    from .subjects import TemporalMatte, select_subject

    info = spec["source_probe"]
    size = proxy_size(info["width"], info["height"], max_side)
    shot = spec.get("shot", {})
    box, point = shot.get("subject_box"), shot.get("subject_point")
    tracking = first_mask is not None or box is not None or point is not None
    seed = None
    if first_mask is not None:
        mask = read_mask(first_mask)
        if abs(mask.shape[1] / mask.shape[0] - size[0] / size[1]) > .03:
            raise ValueError("首帧蒙版与源片构图不符")
        seed = cv2.resize(mask, size).astype(np.float32) / 255
    out = stage / "mattes"
    out.mkdir()
    cap = cv2.VideoCapture(str(source))
    temporal = TemporalMatte()
    first, prior, count, missing = None, None, 0, []
    start = monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            alpha = seed.copy() if count == 0 and seed is not None else predict(frame)
            if alpha.shape != frame.shape[:2] or not np.isfinite(alpha).all():
                raise RuntimeError("BiRefNet 输出尺寸异常或含无效值")
            alpha = np.clip(alpha, 0, 1).astype(np.float32)
            gray, prev, reliable = temporal.align(frame)
            if count == 0 and seed is None:
                alpha = select_subject(alpha, box, point)
            elif count and tracking:
                ref = prev if np.any(prev >= .5) else prior
                alpha = select_subject(alpha, reference=ref)
            has_subject = np.count_nonzero(alpha >= .5) >= max(4, alpha.size * .0005)
            if count == 0 and (not has_subject or np.mean(alpha >= .5) > .99):
                raise ValueError("首帧没有可靠主体，请指定首帧蒙版或调整主体框")
            if not has_subject:
                missing.append(count)
            elif tracking:
                prior = alpha.copy()
            alpha = temporal.commit(gray, alpha, prev, reliable)
            mask = np.rint(alpha * 255).astype("uint8")
            if first is None:
                first = mask
            if not cv2.imwrite(str(out / f"{count:05d}.png"), mask):
                raise OSError("写入逐帧蒙版失败")
            count += 1
    finally:
        cap.release()
    if count == 0 or (info["frames_reported"] is not None and info["frames_reported"] != count):
        raise RuntimeError("蒙版帧数与源片不一致")
    if not cv2.imwrite(str(stage / "first-mask.png"), first):
        raise OSError("写入首帧蒙版失败")
    return {"frames": count, "source_sha256": spec["source_sha256"], "proxy": list(size),
            "first_mask": "first-mask.png", "subject_missing_frames": missing,
            "elapsed_seconds": round(monotonic() - start, 3)}
