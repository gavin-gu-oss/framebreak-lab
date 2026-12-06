"""Format-independent project preparation and quality checks."""

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

from .products import USE_MODES, shot_settings

FORMATS = {
    "portrait-1080": (1080, 1920),
    "portrait-4k": (2160, 3840),
    "landscape-1080": (1920, 1080),
    "landscape-4k": (3840, 2160),
}
CATEGORIES = ("pet", "product", "object", "car", "promotion", "watch", "electronics")
STYLES = ("letterbox", "window", "studio", "phone")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
JOBS = PROJECT_ROOT / "jobs"
MODEL_REF = "0079197"
ENGINE_REF = "d5d3ea24843127ce6d12f22c7023801a948f4284"


def probe_video(path):
    from .media import ffmpeg_streams, optional_float, summarize_stream

    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        import cv2
        cap = cv2.VideoCapture(str(path))
        try:
            width, height, fps, frames = (cap.get(key) for key in
                (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT,
                 cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or min(width, height, fps, frames) <= 0:
                raise ValueError("无法读取视频元数据，请安装 ffprobe")
        finally:
            cap.release()
        streams = ffmpeg_streams(path)
        from fractions import Fraction
        rate = Fraction(fps).limit_denominator(1001)
        return {"width": int(width), "height": int(height), "fps": fps,
                "fps_rational": str(rate), "duration": frames / fps,
                "frames_reported": int(frames), "probe": "opencv+ffmpeg", **streams}
    command = [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise ValueError(f"ffprobe 无法读取媒体：{result.stderr[-1000:]}")
    data = json.loads(result.stdout)
    video = next((item for item in data.get("streams", []) if item.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError("视频没有可解码的画面流")
    from fractions import Fraction
    rate = next((Fraction(value) for name in ("avg_frame_rate", "r_frame_rate")
                 if (value := video.get(name)) not in ("0/0", "N/A", None) and Fraction(value) > 0), None)
    if rate is None:
        raise ValueError("帧率无法读取")
    frames = str(video.get("nb_frames", ""))
    streams = summarize_stream(video, [s for s in data["streams"] if s.get("codec_type") == "audio"])
    # ProRes may carry legal range in decoded frame metadata while omitting
    # color_range on the stream (FFmpeg 7.x). Verify the first frame instead
    # of treating a missing stream tag as proof of an invalid master.
    if streams["video_stream"].get("color_range") is None:
        frames_probe = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0",
                                       "-read_intervals", "%+#1", "-show_frames",
                                       "-show_entries", "frame=color_range", "-of", "json", str(path)],
                                      capture_output=True, text=True)
        if frames_probe.returncode == 0:
            frame_rows = json.loads(frames_probe.stdout).get("frames", [])
            if frame_rows and frame_rows[0].get("color_range") in ("tv", "pc"):
                streams["video_stream"]["color_range"] = frame_rows[0]["color_range"]
                streams["video_stream"]["color_range_source"] = "decoded_first_frame"
    width, height = int(video["width"]), int(video["height"])
    if abs(streams["video_stream"]["rotation"] or 0) % 180 == 90:
        width, height = height, width
    duration = optional_float(video.get("duration")) or optional_float(data["format"].get("duration"))
    return {"width": width, "height": height, "fps": float(rate), "fps_rational": str(rate),
            "duration": duration or (int(frames) / float(rate) if frames.isdigit() else None),
            "frames_reported": int(frames) if frames.isdigit() else None, "probe": "ffprobe", **streams}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_id(job_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{1,63}", job_id):
        raise ValueError("任务编号只能由字母、数字、下划线或连字符组成，长度为 2–64")


def prepare(job_id, source, category, fmt, style=None, pop_at=None, jobs=JOBS, *,
            use="research", settings=None):
    validate_id(job_id)
    if category not in CATEGORIES:
        raise ValueError("未知主体类型")
    if fmt not in FORMATS:
        raise ValueError("输出规格须选择竖屏或横屏的 1080p／4K")
    if use not in USE_MODES:
        raise ValueError("用途须为 research 或 commercial")
    source = Path(source).expanduser().resolve()
    if not source.is_file() or source.suffix.lower() != ".mp4":
        raise ValueError("输入必须是现有的 MP4 文件")
    info = probe_video(source)
    out_w, out_h = FORMATS[fmt]
    in_ratio = info["width"] / info["height"]
    if abs(in_ratio - out_w / out_h) > 0.03:
        raise ValueError("输入与目标画幅不一致；请先确认构图并制作该画幅的原片，避免自动裁掉主体")
    if pop_at is not None and not 0 <= pop_at < info["duration"]:
        raise ValueError("破框开始秒数必须在视频时长以内")
    shot = shot_settings(category, {} if settings is None else settings, info, pop_at)
    shot["style"] = style or shot["style"]
    if shot["style"] not in STYLES:
        raise ValueError("未知画框样式")
    jobs = Path(jobs).resolve()
    job_dir = jobs / job_id
    if job_dir.exists():
        raise FileExistsError(f"任务已存在：{job_dir}")
    job_dir.mkdir(parents=True)
    target = job_dir / "source.mp4"
    try:
        shutil.copy2(source, target)
        spec = {"schema": 1, "id": job_id, "category": category, "format": fmt,
                "canvas": [out_w, out_h], "style": shot["style"], "shot": shot,
                "pop_at": pop_at, "source": "source.mp4", "source_sha256": sha256(target),
                "source_probe": info, "model_ref": MODEL_REF,
                "upstream_engine_ref": ENGINE_REF, "use": use}
        (job_dir / "job.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Exception:
        shutil.rmtree(job_dir)
        raise
    return job_dir


def load_job(job_dir):
    job_dir = Path(job_dir).resolve()
    spec = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    if spec.get("format") in ("portrait-2k", "landscape-2k"):
        raise ValueError("这是旧版 2K 任务，请使用原版本回看，或按 1080p／4K 新建任务")
    if spec.get("schema") != 1 or tuple(spec.get("canvas", ())) != FORMATS.get(spec.get("format")):
        raise ValueError("任务配置或画布尺寸无效")
    source = job_dir / "source.mp4"
    if not source.is_file() or sha256(source) != spec.get("source_sha256"):
        raise ValueError("原片缺失或已改变；为避免混用蒙版，请新建任务")
    return spec, source


def inspect(job_dir):
    from .artifacts import job_lock
    with job_lock(Path(job_dir)):
        return _inspect(job_dir)


def _inspect(job_dir):
    spec, source = load_job(job_dir)
    info = probe_video(source)
    expected_w, expected_h = spec["canvas"]
    warnings = []
    if (info["width"], info["height"]) != (expected_w, expected_h):
        warnings.append("输入分辨率与输出不同；合成会缩放画面，不等于原生像素采集")
    if info["duration"] > 20.2:
        warnings.append("超过已规划的 20 秒样片范围；GPU 和人工检查成本会增加")
    job_dir = Path(job_dir)
    mask_dir = job_dir / "mattes"
    masks = sorted(mask_dir.glob("[0-9][0-9][0-9][0-9][0-9].png")) if mask_dir.exists() else []
    if masks and [p.name for p in masks] != [f"{i:05d}.png" for i in range(len(masks))]:
        raise ValueError("蒙版序号不连续")
    output = job_dir / "finished.mp4"
    out_info = probe_video(output) if output.exists() else None
    if out_info and (out_info["width"], out_info["height"]) != (expected_w, expected_h):
        raise ValueError("输出分辨率与目标规格不一致")
    report_file = job_dir / "render-report.json"
    report = json.loads(report_file.read_text(encoding="utf-8")) if output.exists() and report_file.exists() else {}
    logo_review = {"status": "not_configured", "compared_frames": 0, "flagged_frames": []}
    from .delivery_review import is_current, review_status
    from .quality_review import status as qc_status
    current = is_current(job_dir, report) if report else False
    if report.get("logo_review"):
        from .logo import logo_status
        logo_review = logo_status(job_dir, report, current=current)
    return {"job": spec["id"], "category": spec["category"], "format": spec["format"],
            "use": spec.get("use", "research"), "pop_mode": spec.get("shot", {}).get("pop_mode", "timed"),
            "source": info, "mask_count": len(masks), "output": out_info, "resolution": report.get("resolution"),
            "logo_review": logo_review, "delivery_review": review_status(job_dir, report, current=current),
            "quality_audit": report.get("quality_audit"), "quality_review": qc_status(job_dir, report, current),
            "warnings": warnings, "visual_review_required": output.exists()}
