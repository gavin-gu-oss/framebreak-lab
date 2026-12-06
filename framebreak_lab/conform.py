"""Normalize VFR and retain observed source-to-output frame correspondence."""

import json
import re
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from .core import probe_video, sha256
from .master import source_sdr
from .media import ffmpeg_executable, timestamp_mode


def conform(source, destination, fps, assume=False):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("请为恒定帧率输出指定新目录")
    if not destination.parent.is_dir():
        raise ValueError("输出目录的父目录不存在")
    rate = Fraction(fps)
    if not 1 <= rate <= 120:
        raise ValueError("恒定帧率须在 1–120 范围内")
    info = probe_video(source)
    color = source_sdr(info, assume)
    fmt = "yuv420p10le" if color["source_bits"] > 8 else "yuv420p"
    with TemporaryDirectory(dir=destination.parent, prefix=".framebreak-conform-") as temp:
        folder = Path(temp) / "result"
        folder.mkdir()
        output = folder / "source-cfr.mp4"
        cmd = [ffmpeg_executable(), "-hide_banner", "-nostdin", "-loglevel", "debug", "-y", "-i", str(source),
               "-map", "0:v:0", "-map", "0:a?", "-vf",
               f"showinfo,fps={rate}:start_time=0:round=near,scale=out_color_matrix=bt709:out_range=tv",
               "-c:v", "libx264", "-threads", "4", "-crf", "14", "-pix_fmt", fmt, "-colorspace", "bt709",
               "-color_trc", "bt709", "-color_primaries", "bt709", "-color_range", "tv",
               "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"恒定帧率转换失败：{result.stderr[-2000:]}")
        mapping = []
        incoming = {}
        by_pts = {}
        for line in result.stderr.splitlines():
            if "Parsed_showinfo" in line:
                match = re.search(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:(\S+)", line)
                if match:
                    incoming[int(match[2])] = (int(match[1]), float(match[3]))
            elif "Parsed_fps" in line:
                read = re.search(r"Read frame with in pts (-?\d+), out pts (-?\d+)", line)
                if read and int(read[1]) in incoming:
                    by_pts[int(read[2])] = incoming[int(read[1])]
                wrote = re.search(r"Writing frame with pts (-?\d+) to pts (-?\d+)", line)
                if wrote:
                    index, sec = by_pts[int(wrote[1])]
                    mapping.append({"output_frame": int(wrote[2]), "source_frame": index, "source_pts_sec": sec})
        probe = probe_video(output)
        if (not mapping or (probe["frames_reported"] is not None and len(mapping) != probe["frames_reported"])
                or any(row["output_frame"] != i for i, row in enumerate(mapping))
                or timestamp_mode(output)["status"] == "variable"):
            raise RuntimeError("恒定帧率输出和逐帧映射未能核对")
        original_audio = info.get("audio_tracks")
        if original_audio is not None and probe["audio_tracks"] is not None and len(original_audio) != len(probe["audio_tracks"]):
            raise RuntimeError("恒定帧率输出的音轨数量改变")
        report = {"source_sha256": sha256(source), "output_sha256": sha256(output),
                  "source": info, "output": probe, "fps": str(rate), "frames": mapping}
        (folder / "frame-map.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        folder.rename(destination)
        return {"directory": str(destination), "frames": len(mapping), "fps": str(rate)}
