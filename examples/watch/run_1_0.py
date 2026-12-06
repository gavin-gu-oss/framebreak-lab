"""Generate a six-second CG watch review and a reproducible six-frame change."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from framebreak_lab.media import ffmpeg_executable


def cli(*args):
    out = subprocess.run([sys.executable, "-m", "framebreak_lab", *map(str, args)],
                         capture_output=True, text=True, check=False)
    if out.returncode:
        raise RuntimeError(out.stderr)
    return json.loads(out.stdout)


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def make_clip(work, landscape=False):
    size = (576, 324) if landscape else (324, 576)
    w, h = size
    frames, fps = 72, 12
    video = work / "watch-source.mp4"
    mattes = work / "original-alpha"
    mattes.mkdir()
    labels = work / "logo-region"
    labels.mkdir()
    watch = cv2.imread(str(Path(__file__).with_name("watch.png")), cv2.IMREAD_UNCHANGED)
    edge = int(min(size) * .72)
    watch = cv2.resize(watch, (edge, edge), interpolation=cv2.INTER_AREA)
    alpha = watch[:, :, 3:].astype("float32") / 255
    y, x = np.ogrid[:h, :w]
    light = np.exp(-5 * (((x / w - .30)**2) + (y / h - .30)**2))
    base = np.stack([18 + light * 60, 22 + light * 55, 23 + light * 45], axis=2)
    stream = [ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
              "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0", "-c:v", "libx264", "-pix_fmt", "yuv420p",
              "-vf", "scale=out_color_matrix=bt709:out_range=tv,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv", "-colorspace", "bt709",
              "-color_trc", "bt709", "-color_primaries", "bt709", "-color_range", "tv", str(video)]
    with subprocess.Popen(stream, stdin=subprocess.PIPE) as encoder:
        for index in range(frames):
            t = index / (frames - 1)
            left = int((w-edge) * (.42 + (.55 if landscape else .04)*np.sin(t*np.pi*.55)))
            top = int((h-edge) * (.62 - .56*np.sin(t*np.pi*.7)))
            region = np.s_[top:top+edge, left:left+edge]
            plate = base.copy()
            plate[region] = watch[:, :, :3] * alpha + plate[region] * (1 - alpha)
            matte = np.zeros((h, w), np.uint16)
            matte[region] = watch[:, :, 3].astype("uint16") * 257
            if not cv2.imwrite(str(mattes / f"{index:05d}.png"), matte):
                raise OSError("无法写入腕表原生 Alpha")
            label = np.zeros((h, w), np.uint8)
            polygon = np.float32([[.48,.35],[.65,.44],[.63,.48],[.46,.38]]) * edge + (left, top)
            cv2.fillConvexPoly(label, np.rint(polygon).astype("int32"), 255)
            if not cv2.imwrite(str(labels / f"{index:05d}.png"), label):
                raise OSError("无法写入表盘字样区域")
            encoder.stdin.write(np.rint(plate).astype("uint8").tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("腕表案例源片编码失败")
    return video, mattes, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("--landscape", action="store_true")
    parser.add_argument("--master", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    source, alpha, labels = make_clip(work, args.landscape)
    format_name = "landscape-1080" if args.landscape else "portrait-1080"
    job = Path(cli("init", "watch", source, "--jobs", work, "--format", format_name,
                   "--category", "watch", "--pop-mode", "frame-range", "--start-frame", 24,
                   "--end-frame", 66)["created"])
    cli("import-mattes", job, alpha, "--origin", "repo watch CG straight alpha")
    cli("import-regions", job, "protect", labels)
    def opening(index):
        return {"pop_mode": "frame-range", "start_frame": index, "end_frame": 71,
                "frame_keyframes": [{"frame": 0, "box": [0,.9,1,1], "ease": "hold"},
                                    {"frame": index, "box": [0,0,1,1]}]}
    start = 63 if args.landscape else 50
    cli("design", job, save(work / "initial.json", opening(start)))
    original = cli("preflight", job)
    change = save(work / "earlier.json", opening(start - 6))
    render_flags = ["--master", "--assume-bt709"] if args.master else []
    first = cli("render", job, *render_flags)
    shutil.copyfile(job / "finished.mp4", work / "before.mp4")
    cli("review-delivery", job, "--decision", "pass", "--reviewer", "CG workflow test",
        "--note", "Exercises the sign-off API for the synthetic fixture.")
    cli("design", job, change)
    stale = cli("status", job)["delivery_review"]["status"]
    second = cli("render", job, *render_flags)
    settings = save(work / "alternate.json", {"style": "phone",
                    "frame_keyframes": [{"frame": 0, "box": [.06,.02,.94,.98], "ease": "smoothstep"},
                                        {"frame": 34, "box": [0,0,1,1]}]})
    updated = cli("preflight", job, "--alternate", settings, "--panel", work / "storyboard.png")
    assert original["peak_frame"] == first["shot_preflight"]["peak_frame"]
    assert updated["peak_frame"] == second["shot_preflight"]["peak_frame"]
    assert stale == "stale"
    assert first["pop_frame_ranges"][0][0] - second["pop_frame_ranges"][0][0] == 6
    assert first["output_sha256"] != second["output_sha256"]
    before_logo, after_logo = first["logo_review"], second["logo_review"]
    assert before_logo["compared_frames"] > 0 and after_logo["compared_frames"] > 0
    assert not before_logo["flagged_frames"] and not after_logo["flagged_frames"]
    save(work / "workflow.json", {"source": "CG watch", "format": format_name,
         "first": first, "updated": second, "preflight": updated, "approval_after_edit": stale})
    print(work / "workflow.json")


if __name__ == "__main__":
    main()
