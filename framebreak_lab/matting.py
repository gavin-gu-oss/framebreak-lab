"""GPU stage: one first-frame subject mask and continuous MatAnyone2 alpha PNGs."""

import gc
import json
from tempfile import TemporaryDirectory
from .artifacts import job_lock, publish
from .annotations import MATTE_OUTPUTS, read_mask
from pathlib import Path

from .core import load_job, probe_video
from .products import BIREFNET_REPO, BIREFNET_REVISION, require_research


def proxy_size(width, height, max_side=1280):
    ratio = min(1.0, max_side / max(width, height))
    return (max(2, int(round(width * ratio / 2)) * 2),
            max(2, int(round(height * ratio / 2)) * 2))


def first_mask_birefnet(first_bgr, size, shot=None):
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation
    from .subjects import select_subject

    if not torch.cuda.is_available():
        raise RuntimeError("自动首帧蒙版需要 CUDA GPU；也可以提供人工标注的 --first-mask")
    prep = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(),
                               transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    model = AutoModelForImageSegmentation.from_pretrained(
        BIREFNET_REPO, revision=BIREFNET_REVISION, trust_remote_code=True, use_safetensors=True
    ).to("cuda").eval().half()
    with torch.inference_mode():
        rgb = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB)
        sample = prep(Image.fromarray(rgb)).unsqueeze(0).half().to("cuda")
        pred = model(sample)[-1].sigmoid().float()
        pred = F.interpolate(pred, size=(size[1], size[0]), mode="bilinear", align_corners=False)
        shot = shot or {}
        alpha = select_subject(pred[0, 0].cpu().numpy(), shot.get("subject_box"), shot.get("subject_point"))
        mask = (alpha > 0.5).astype(np.uint8) * 255
    del model, sample, pred
    gc.collect()
    torch.cuda.empty_cache()
    return mask


def create_mattes(job_dir, first_mask=None, max_side=1280, overwrite=False):
    job = Path(job_dir)
    with job_lock(job), TemporaryDirectory(dir=job, prefix=".framebreak-matte-") as tmp:
        return _compute(job, Path(tmp), first_mask, max_side, overwrite)


def _compute(job_dir, stage, first_mask, max_side, overwrite):
    """Write 00000.png... with O(1) host frame storage; only works on installed CUDA MatAnyone2."""
    spec, source = load_job(job_dir)
    require_research(spec, "MatAnyone2")
    import cv2
    import numpy as np
    import torch
    from matanyone2 import InferenceCore, MatAnyone2
    from matanyone2.utils.inference_utils import gen_dilate, gen_erosion
    from matanyone2.utils.device import safe_autocast

    if not torch.cuda.is_available():
        raise RuntimeError("MatAnyone2 推理需要 CUDA GPU")
    job_dir = Path(job_dir)
    target = job_dir / "mattes"
    if target.exists():
        if not overwrite:
            raise FileExistsError("已存在蒙版；重跑请显式使用 --overwrite-mattes")

    info = probe_video(source)
    size = proxy_size(info["width"], info["height"], max_side=max_side)
    temp = stage / "mattes"
    temp.mkdir()
    cap = cv2.VideoCapture(str(source))
    try:
        success, first = cap.read()
        if not success:
            raise RuntimeError("原片首帧解码失败")
        first = cv2.resize(first, size, interpolation=cv2.INTER_AREA)
        if first_mask:
            raw = read_mask(first_mask)
            if abs(raw.shape[1] / raw.shape[0] - size[0] / size[1]) > .03:
                raise ValueError("首帧蒙版与原片构图不符")
            mask = cv2.resize(raw, size, interpolation=cv2.INTER_NEAREST)
            mask = ((mask > 127) * 255).astype(np.uint8)
        else:
            mask = first_mask_birefnet(first, size, spec.get("shot"))
        if not 0.005 < float((mask > 127).mean()) < 0.92:
            raise ValueError("首帧主体面积异常，请用 --first-mask 提供准确蒙版")
        if not cv2.imwrite(str(stage / "first-mask.png"), mask):
            raise OSError("首帧蒙版写入失败")
        init_mask = gen_erosion(gen_dilate(mask, 10, 10), 10, 10)
        model = MatAnyone2.from_pretrained("PeiqingYang/MatAnyone2")
        proc = InferenceCore(model, device="cuda:0")

        def tensor(frame):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return (torch.from_numpy(rgb).permute(2, 0, 1).float() / 255).to("cuda:0")

        first_t = tensor(first)
        count, suspect, prev_area = 0, [], None
        with torch.inference_mode(), safe_autocast():
            seed = torch.from_numpy(init_mask).float().to("cuda:0")
            proc.step(first_t, seed, objects=[1])
            # Match the pinned upstream warmup: frame 0, then 10 repeats.
            for _ in range(11):
                prob = proc.step(first_t, first_frame_pred=True)
            pending = first
            while True:
                if count:
                    ok, pending = cap.read()
                    if not ok:
                        break
                    pending = cv2.resize(pending, size, interpolation=cv2.INTER_AREA)
                    prob = proc.step(tensor(pending))
                alpha = np.asarray(proc.output_prob_to_mask(prob).cpu().numpy()).squeeze()
                if alpha.ndim != 2:
                    raise RuntimeError(f"异常蒙版维度：{alpha.shape}")
                if alpha.shape[::-1] != size:
                    alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_LINEAR)
                alpha_u8 = np.clip(alpha * 255, 0, 255).astype(np.uint8)
                if not cv2.imwrite(str(temp / f"{count:05d}.png"), alpha_u8):
                    raise OSError("蒙版写入失败")
                area = float((alpha_u8 > 127).mean())
                if prev_area is not None and abs(area - prev_area) > 0.25:
                    suspect.append(count)
                prev_area = area
                count += 1
                if count % 48 == 0:
                    print(f"MatAnyone2: {count} 帧", flush=True)
        if info["frames_reported"] and count != info["frames_reported"]:
            raise RuntimeError(f"蒙版帧数 {count} 与原片帧数 {info['frames_reported']} 不一致")
        if count == 0:
            raise RuntimeError("没有产生蒙版")
        report = {"frames": count, "proxy": list(size), "first_mask": "first-mask.png",
                  "suspect_area_jump_frames": suspect, "source_sha256": spec["source_sha256"],
                  "model": "MatAnyone2", "source_commit_required": spec["model_ref"],
                  "note": "异常面积仅提示人工检查，不代表全部缺陷已识别"}
        (stage / "matting-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        publish(job_dir, stage, MATTE_OUTPUTS)
        return report
    finally:
        cap.release()
