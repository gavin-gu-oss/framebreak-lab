"""Explicit BT.709 SDR 16-bit processing and ProRes HQ delivery helpers."""

from contextlib import contextmanager
import subprocess

import numpy as np

from .media import ffmpeg_executable


def linearize(code):
    return np.where(code < .081, code / 4.5, np.power((code + .099) / 1.099, 1 / .45))


def srgb_to_linear(code):
    return np.where(code <= .04045, code / 12.92, np.power((code + .055) / 1.055, 2.4))


def encode_light(light):
    light = np.clip(light, 0, 1)
    return np.where(light < .018, light * 4.5, 1.099 * np.power(light, .45) - .099)


def source_sdr(info, assume=False):
    stream = info.get("video_stream", {})
    matrix, primaries, transfer, span = (stream.get(name) for name in
        ("color_space", "color_primaries", "color_transfer", "color_range"))
    unknown = {None, "unknown", "unspecified"}
    if (matrix not in unknown | {"bt709", "gbr"} or primaries not in unknown | {"bt709"}
            or transfer not in unknown | {"bt709"} or span not in unknown | {"tv", "pc"}):
        raise ValueError("高位深母版目前接受 BT.709 SDR。请先将 HDR、Log 或其他色彩空间转换为标记正确的 BT.709 SDR")
    pixel_format = stream.get("pix_fmt") or ""
    if not pixel_format:
        raise ValueError("无法读取源片像素格式，无法确认高位深解码；请安装 ffprobe")
    rgb = pixel_format.startswith(("rgb", "bgr", "gbr"))
    if (transfer in unknown or primaries in unknown or matrix in unknown or span in unknown) and not assume:
        raise ValueError("源片色彩标记不完整。确认是 BT.709 SDR 后指定 --assume-bt709")
    return {"matrix": matrix if matrix not in unknown else ("gbr" if rgb else "bt709"),
            "range": span if span not in unknown else ("pc" if rgb or pixel_format.startswith("yuvj") else "tv"),
            "transfer": "bt709", "primaries": "bt709", "source_pix_fmt": pixel_format,
            "source_bits": source_bits(stream),
            "assumed": [name for name, value in zip(("matrix", "primaries", "transfer", "range"),
                         (matrix, primaries, transfer, span)) if value in unknown]}


def source_bits(stream):
    import re
    value = str(stream.get("bits_per_raw_sample") or "")
    if value.isdigit() and int(value) > 0:
        return int(value)
    fmt = stream.get("pix_fmt") or ""
    match = re.search(r"p(9|10|12|14|16)(le|be)?$", fmt)
    if match:
        return int(match[1])
    if fmt.startswith(("rgb48", "bgr48", "rgba64", "bgra64", "gray16")):
        return 16
    return 8 if fmt else None


@contextmanager
def decode_bgr16(path, info, color):
    w, h = info["width"], info["height"]
    matrix = "bt709" if color["matrix"] == "gbr" else color["matrix"]
    filter_chain = f"scale=in_color_matrix={matrix}:in_range={color['range']}:out_range=pc,format=bgr48le"
    command = [ffmpeg_executable(), "-nostdin", "-v", "error", "-threads", "2", "-i", str(path),
               "-map", "0:v:0", "-vf", filter_chain, "-fps_mode", "passthrough", "-an", "-c:v", "rawvideo",
               "-threads", "2", "-pix_fmt", "bgr48le", "-f", "rawvideo", "pipe:1"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as decoder:
        def read():
            data = decoder.stdout.read(w * h * 6)
            if not data:
                if decoder.wait() != 0:
                    raise RuntimeError(f"16 位解码失败：{decoder.stderr.read().decode(errors='replace')[-1200:]}")
                return False, None
            if len(data) != w * h * 6:
                raise RuntimeError("16 位解码帧长度不完整")
            return True, np.frombuffer(data, dtype="<u2").reshape(h, w, 3)
        try:
            yield read
        finally:
            if decoder.poll() is None:
                decoder.kill()


def prores_options():
    return ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", "-threads", "3",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
            "-color_range", "tv", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-c:a", "pcm_s24le"]
