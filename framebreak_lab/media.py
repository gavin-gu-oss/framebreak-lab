"""Video stream metadata and timestamp inspection."""

import re
import shutil
import subprocess
from fractions import Fraction
from contextlib import contextmanager


@contextmanager
def decode_bgr8(path, width, height):
    """Decode via FFmpeg so BT.709 matrix metadata is honored on 8-bit review."""
    import numpy as np

    command = [ffmpeg_executable(), "-nostdin", "-v", "error", "-threads", "2", "-i", str(path),
               "-map", "0:v:0", "-fps_mode", "passthrough", "-an", "-pix_fmt", "bgr24",
               "-f", "rawvideo", "pipe:1"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as decoder:
        def read():
            data = decoder.stdout.read(width * height * 3)
            if not data:
                if decoder.wait() != 0:
                    raise RuntimeError(f"8 位视频解码失败：{decoder.stderr.read().decode(errors='replace')[-1200:]}")
                return False, None
            if len(data) != width * height * 3:
                raise RuntimeError("8 位视频解码帧长度不完整")
            return True, np.frombuffer(data, dtype="uint8").reshape(height, width, 3)
        try:
            yield read
        finally:
            if decoder.poll() is None:
                decoder.kill()


def ffmpeg_executable():
    installed = shutil.which("ffmpeg")
    if installed:
        return installed
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("未找到 ffmpeg；请将其加入 PATH 或安装 imageio-ffmpeg") from exc


def optional_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def summarize_stream(video, audio):
    fields = ("codec_name", "pix_fmt", "bits_per_raw_sample", "color_range", "color_space",
              "color_transfer", "color_primaries", "start_time", "duration", "time_base")
    color = {name: video.get(name) for name in fields}
    color["rotation"] = next((v.get("rotation") for v in video.get("side_data_list", [])
                              if "rotation" in v), None)
    return {"video_stream": color, "audio_tracks": [
        {name: stream.get(name) for name in ("codec_name", "sample_rate", "channels", "start_time", "duration")}
        for stream in audio]}


def ffmpeg_streams(path):
    """Read metadata on hosts that only have the bundled FFmpeg binary."""
    try:
        command = [ffmpeg_executable(), "-hide_banner", "-i", str(path)]
    except RuntimeError:
        return {"video_stream": {}, "audio_tracks": None}
    result = subprocess.run(command, capture_output=True, text=True)
    lines = result.stderr.splitlines()
    video = next((line.split("Video: ", 1)[1] for line in lines
                  if re.match(r"\s+Stream #\d+:\d+.*Video: ", line)), "")
    codec = video.split(" ", 1)[0].rstrip(",") if video else None
    match = re.search(r",\s*([a-z][a-z0-9_]+)(?:\(([^)]*)\))?,\s*\d+x\d+", video)
    info = {"codec_name": codec}
    if match:
        info["pix_fmt"] = match[1]
        tags = (match[2] or "").split(",")
        for tag in (t.strip().split(" ", 1)[0] for t in tags):
            if tag in ("tv", "pc"):
                info["color_range"] = tag
            elif "/" in tag:
                for name, value in zip(("color_space", "color_primaries", "color_transfer"), tag.split("/")):
                    if value != "unknown":
                        info[name] = value
            elif tag in ("bt709", "bt470bg", "smpte170m", "bt2020nc"):
                info["color_space"] = tag
    if video and any(name not in info for name in ("color_range", "color_space", "color_primaries", "color_transfer")):
        fields = {"color_range": "color_range", "color_space": "color_space",
                  "color_primaries": "color_primaries", "color_trc": "color_transfer"}
        decoded = subprocess.run([*command[:2], "-nostdin", "-i", str(path), "-map", "0:v:0",
                                  "-frames:v", "1", "-vf", "showinfo", "-an", "-f", "null", "-"],
                                 capture_output=True, text=True)
        for name, key in fields.items():
            match_color = re.search(rf"\b{name}:([a-z0-9_]+)", decoded.stderr)
            if match_color and match_color[1] not in ("unknown", "unspecified"):
                info[key] = match_color[1]
        info["color_probe"] = "decoded_first_frame"
    rate = re.search(r"([\d.]+) fps\b", video)
    if rate:
        approx = float(rate[1])
        canonical = {23.98: "24000/1001", 29.97: "30000/1001", 59.94: "60000/1001"}
        info["fps_rational"] = canonical.get(approx, str(Fraction(rate[1])))
    audio = []
    for line in lines:
        if re.match(r"\s+Stream #\d+:\d+.*Audio: ", line):
            codec = line.split("Audio: ", 1)[1].split(" ", 1)[0].rstrip(",")
            sample = re.search(r"(\d+) Hz", line)
            audio.append({"codec_name": codec, "sample_rate": int(sample[1]) if sample else None})
    rotation = re.search(r"displaymatrix: rotation of ([-.\d]+) degrees", result.stderr)
    if rotation:
        info["rotation"] = float(rotation[1])
    return {"video_stream": info, "audio_tracks": audio if video else None}


def timestamp_mode(path):
    command = [ffmpeg_executable(), "-hide_banner", "-nostdin", "-i", str(path),
               "-map", "0:v:0", "-an", "-vf", "vfrdet", "-f", "null", "-"]
    proc = subprocess.run(command, capture_output=True, text=True)
    match = re.search(r"VFR:[\d.]+ \((\d+)/(\d+)\)(?: min: (\d+) max: (\d+))?", proc.stderr)
    if proc.returncode or not match:
        raise RuntimeError(f"无法检验源片时间戳：{proc.stderr[-1000:]}")
    changing, fixed = int(match[1]), int(match[2])
    # One tick of spread can result from a constant rate represented in a coarser time base.
    quantized_cfr = match[3] is not None and int(match[4]) - int(match[3]) <= 1
    state = "insufficient_frames" if changing + fixed == 0 else (
        "constant" if changing == 0 or quantized_cfr else "variable")
    return {"status": state, "changing_intervals": changing, "stable_intervals": fixed,
            "min_ticks": int(match[3]) if match[3] is not None else None,
            "max_ticks": int(match[4]) if match[4] is not None else None}


def decoded_video_frames(path):
    command = [ffmpeg_executable(), "-hide_banner", "-nostdin", "-v", "error", "-xerror",
               "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough", "-an",
               "-progress", "pipe:1", "-f", "null", "-"]
    proc = subprocess.run(command, capture_output=True, text=True)
    counted = re.findall(r"^frame=(\d+)", proc.stdout, re.M)
    if proc.returncode or not counted:
        raise RuntimeError(f"成片解码失败：{proc.stderr[-1500:]}")
    return int(counted[-1])
