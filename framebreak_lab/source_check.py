"""Conservative source checks before a full matte or render exists.

Times are relative to clip duration, and areas are normalized to a 1080-wide
canvas so the same rules work for the four supported deliverable sizes.
These checks produce review flags; model estimates never approve a commercial shot.
"""

import json
import cv2
import numpy as np


def _check(name, level, value, detail):
    return {"check": name, "level": level, "value": value, "detail": detail}


def source_metrics(samples, category, fps_sample=2, duration_sec=None):
    """Analyze sampled {frame,t,alpha,border,luma,depth?} dictionaries.

    alpha and border are 2-D arrays of identical shape; alpha can be 0..1 or
    0..255. Optional depth is a relative *inverse* depth image (larger=nearer).
    Missing depth leaves occlusion explicitly unmeasured, never silently OK.
    """
    if not samples:
        raise ValueError("原片没有可分析的采样帧")
    samples = sorted(samples, key=lambda row: row["frame"])
    duration = max(float(duration_sec if duration_sec is not None else samples[-1]["t"]), 1. / fps_sample)
    # Advert-style turntables and short clips need their own pacing; pet clips
    # retain the upstream four-second runway only when their duration permits.
    opening = min(4., duration * (.35 if category == "pet" else .18))
    window = ((.42, .68) if category == "pet" else (.25, .82))
    contact, visibility, coverage, masks = [], [], [], []
    depth_checks = []
    for sample in samples:
        alpha, border = np.asarray(sample["alpha"]), np.asarray(sample["border"])
        if alpha.ndim != 2 or alpha.shape != border.shape:
            raise ValueError("预检蒙版和画框的采样尺寸不一致")
        mask = alpha > (.5 if alpha.dtype.kind == "f" else 127)
        region = border > 127
        ref_area = (1080. / mask.shape[1]) ** 2
        contact.append(int(round(np.count_nonzero(mask & region) * ref_area)))
        coverage.append(float(mask.mean()))
        masks.append(mask)
        # Border-visible estimate is measured on the actual frame footprint.
        # For letterbox, this includes both bars; for a studio window, its ring.
        visibility.append(1. - np.count_nonzero(mask & region) / max(1, np.count_nonzero(region)))
        if sample.get("depth") is not None and mask.any():
            depth = np.asarray(sample["depth"], dtype="float32")
            if depth.shape != mask.shape or not np.isfinite(depth).all():
                raise ValueError("景深图尺寸错误或含无效值")
            pts = cv2.findNonZero(mask.astype("uint8"))
            hull = np.zeros(mask.shape, "uint8")
            cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
            # Exclude a band around the subject to avoid edge-depth leakage.
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            gap = (hull > 0) & (cv2.dilate(mask.astype("uint8"), kernel) == 0)
            span = float(np.percentile(depth, 98) - np.percentile(depth, 2))
            threshold = float(np.percentile(depth[mask], 90)) + .1 * max(span, 1e-6)
            depth_checks.append(float(np.count_nonzero(gap & (depth > threshold))) /
                                max(1, np.count_nonzero(mask)))

    times = [float(row["t"]) for row in samples]
    checks = []
    if coverage[0] < .01 or coverage[0] > .95:
        checks.append(_check("subject_present", "review", round(coverage[0], 4), "首帧主体未可靠识别"))
    else:
        checks.append(_check("subject_present", "ok", round(coverage[0], 4), "首帧主体可识别"))
    early = next((t for t, area in zip(times, contact) if t < opening and area > 300), None)
    checks.append(_check("opening_inside_frame", "review" if early is not None else "ok", early,
                         "开场铺垫期间已越框" if early is not None else "开场主体留在框内"))
    meaningful = next((t for t, area in zip(times, contact) if area > 3000), None)
    if meaningful is None:
        level = "review"
    elif not window[0] * duration <= meaningful <= window[1] * duration:
        level = "review"
    else:
        level = "ok"
    checks.append(_check("break_out_time", level, meaningful, "按本品类节奏核对破框时刻"))
    visible_p10 = round(float(np.percentile(visibility, 10)), 3)
    checks.append(_check("frame_visible", "review" if visible_p10 < .45 else "ok", visible_p10,
                         "核对主体最近时的画框可见度"))
    if depth_checks:
        peak = round(max(depth_checks), 3)
        checks.append(_check("foreground_occlusion", "review" if peak > .07 else "ok", peak,
                             "相对景深估计的前景遮挡；仍须人工审片"))
    else:
        checks.append(_check("foreground_occlusion", "unmeasured", None,
                             "未提供授权景深数据；前景遮挡须人工审片"))
    ious = []
    if meaningful is not None:
        post = [m for m, t in zip(masks, times) if t >= meaningful]
        for a, b in zip(post, post[1:]):
            union = np.count_nonzero(a | b)
            if union:
                ious.append(np.count_nonzero(a & b) / union)
    if ious:
        mn = round(min(ious), 3)
        # At 2 Hz, a turning watch can change appearance without being bad.
        checks.append(_check("motion_after_break", "review" if category == "pet" and mn < .4 else "ok", mn,
                             "高速动作提示仅用于宠物；商品运动由人工判断"))
    else:
        checks.append(_check("motion_after_break", "unmeasured", None, "破框后样本不足"))
    luma = samples[0].get("luma")
    if luma is not None and masks[0].any():
        lum = np.asarray(luma)
        if lum.shape != masks[0].shape:
            raise ValueError("亮度图与蒙版尺寸不一致")
        mean = round(float(lum[masks[0]].mean()), 1)
        checks.append(_check("subject_exposure", "review" if not 25 <= mean <= 235 else "ok", mean,
                             "主体首帧亮度；镜面高光和逆光须人工审片"))
    else:
        checks.append(_check("subject_exposure", "unmeasured", None, "缺少亮度信息"))
    return {"verdict": "REVIEW" if any(row["level"] == "review" for row in checks) else "INCOMPLETE"
            if any(row["level"] == "unmeasured" for row in checks) else "CANDIDATE",
            "category": category, "sampling_fps": fps_sample, "checks": checks,
            "sampled_frames": [row["frame"] for row in samples], "series": {"t": times, "over_frame_ref_px": contact}}


def preflight_source(job_dir, *, device="auto", max_side=960, sample_fps=2, depth_dir=None,
                     depth_rights=None):
    """Sample the original clip using the pinned commercial BiRefNet model.

    Independent of existing mattes; loading the model never writes to the job.
    """
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from .artifacts import job_lock, publish
    from .birefnet import predictor
    from .core import load_job, sha256
    from .geometry import FrameGeometry
    from .subjects import select_subject

    if max_side not in (480, 960, 1280) or not 1 <= sample_fps <= 8:
        raise ValueError("采样长边须为 480、960 或 1280，采样帧率须为 1–8")
    spec, path = load_job(Path(job_dir))
    configuration_sha256 = sha256(Path(job_dir) / "job.json")
    if depth_dir is not None:
        if spec.get("use") == "commercial" and not str(depth_rights or "").strip():
            raise ValueError("商业任务使用外部景深图时须登记其使用权来源")
        depth_dir = Path(depth_dir).expanduser().resolve()
        if not depth_dir.is_dir():
            raise ValueError("景深图目录不存在")
    info = spec["source_probe"]
    size = (max(2, round(info["width"] * max_side / max(info["width"], info["height"]))),
            max(2, round(info["height"] * max_side / max(info["width"], info["height"]))))
    predict, actual_device = predictor(device)
    geom = FrameGeometry(*spec["canvas"], spec["style"], spec.get("shot", {}).get("frame_keyframes", []))
    box, point = spec.get("shot", {}).get("subject_box"), spec.get("shot", {}).get("subject_point")
    cap = cv2.VideoCapture(str(path))
    rows, last, index = [], None, 0
    stride = max(1, round(info["fps"] / sample_fps))
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if index % stride == 0:
                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                alpha = np.clip(predict(image), 0, 1)
                if not np.isfinite(alpha).all():
                    raise RuntimeError("预检模型输出含无效值")
                alpha = select_subject(alpha, box=box if last is None else None,
                                       point=point if last is None else None, reference=last)
                last = alpha
                border = geom.at(index, size, surface=False)[0]
                row = {"frame": index, "t": index / info["fps"], "alpha": alpha, "border": border,
                       "luma": cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)}
                if depth_dir is not None:
                    file = depth_dir / f"{index:05d}.npy"
                    if not file.is_file():
                        raise ValueError(f"景深图缺少采样帧 {index}")
                    row["depth"] = np.load(file, allow_pickle=False)
                rows.append(row)
            index += 1
    finally:
        cap.release()
    result = source_metrics(rows, spec["category"], info["fps"] / stride,
                            duration_sec=index / info["fps"])
    result.update(source_sha256=spec["source_sha256"], job_config_sha256=configuration_sha256,
                  model="ZhengPeng7/BiRefNet",
                  revision="e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4", device=actual_device,
                  depth={"source": str(depth_dir), "rights": depth_rights,
                         "convention": "relative_inverse_depth_larger_nearer"} if depth_dir else "unmeasured",
                  format=spec["format"])
    result["model_metadata"] = getattr(predict, "metadata", {})
    if depth_dir is not None:
        result["depth"]["sample_sha256"] = {f"{row['frame']:05d}.npy": sha256(depth_dir / f"{row['frame']:05d}.npy")
                                            for row in rows}
    job = Path(job_dir)
    with job_lock(job), TemporaryDirectory(dir=job, prefix=".framebreak-preflight-") as tmp:
        if sha256(job / "job.json") != configuration_sha256:
            raise RuntimeError("原片预检期间任务设置变化，请重新预检")
        current, _ = load_job(job)
        if current["source_sha256"] != spec["source_sha256"]:
            raise RuntimeError("原片预检期间素材变化，请重新预检")
        (Path(tmp) / "source-preflight.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                                           encoding="utf-8")
        publish(job, Path(tmp), ("source-preflight.json",))
    return result
