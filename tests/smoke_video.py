"""CPU-only video smoke check: synthetic masks exercise every exact output canvas."""

import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from framebreak_lab.compositor import render
from framebreak_lab.core import FORMATS, prepare, sha256


def main(style=None):
    results = []
    with tempfile.TemporaryDirectory(prefix="framebreak-smoke-") as tmp:
        root = Path(tmp)
        for fmt, (w, h) in FORMATS.items():
            source = root / f"{fmt}.mp4"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                            "-f", "lavfi", "-i", f"color=c=steelblue:s={w}x{h}:r=2:d=1",
                            "-frames:v", "2", "-c:v", "libx264", "-preset", "ultrafast", str(source)], check=True)
            job = prepare(fmt, source, "product", fmt, style=style, pop_at=0, jobs=root / "jobs")
            matte_dir = job / "mattes"
            matte_dir.mkdir()
            proxy_w, proxy_h = (w // 4, h // 4)
            alpha = np.zeros((proxy_h, proxy_w), dtype=np.uint8)
            cv2.rectangle(alpha, (proxy_w // 4, 0), (proxy_w * 3 // 4, proxy_h * 3 // 4), 255, -1)
            for i in range(2):
                assert cv2.imwrite(str(matte_dir / f"{i:05d}.png"), alpha)
            (job / "matting-report.json").write_text(json.dumps({"frames": 2,
                "source_sha256": sha256(job / "source.mp4")}), encoding="utf-8")
            report = render(job, crf=23)
            assert report["output_probe"]["width"] == w
            assert report["output_probe"]["height"] == h
            assert report["output_probe"]["frames_reported"] == 2
            assert report["peak_border_overlap_px"] > 0
            assert report["contact_guard"]["first_touch_frame"] == 0
            assert report["contact_guard"]["ghost_frames_after"] == 0
            results.append(f"{fmt}: {w}x{h}, 2 frames, pop={report['peak_border_overlap_px']}px")
    print("\n".join(results))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--style", choices=("letterbox", "window", "studio", "phone"))
    main(parser.parse_args().style)
