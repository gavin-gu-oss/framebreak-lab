"""Editable 16-bit layers and a reproducible linear-light round-trip."""

import json
from pathlib import Path

import cv2
import numpy as np

from .core import sha256
from .master import encode_light, linearize


class Handoff:
    def __init__(self, folder, size):
        self.folder, self.size = folder, size
        self.names = ("frame", "foreground", "base", "matte")
        for name in self.names:
            (folder / name).mkdir(parents=True)
        self.files = []

    def layers(self):
        w, h = self.size
        return (np.zeros((h, w, 4), np.uint16), np.zeros((h, w, 4), np.uint16),
                np.empty((h, w, 3), np.uint16))

    def write(self, index, layers, alpha):
        if alpha.dtype != np.uint16:
            alpha = alpha.astype("uint16") * 257
        for name, image in zip(self.names, (*layers, alpha)):
            path = self.folder / name / f"{index:05d}.png"
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
                raise OSError(f"无法写入交接层 {path.name}")
            self.files.append({"path": str(path.relative_to(self.folder)), "sha256": sha256(path)})

    def finish(self, report):
        timeline = {"schema": 1, "canvas": list(self.size), "fps": report["output_probe"]["fps_rational"],
                    "first_frame": 0, "frames": report["source_frames"], "source_file": "../source.mp4",
                    "source_sha256": report["source_sha256"], "input_revision": report["input_revision"],
                    "color": "BT.709 OETF / full range RGB; blend in BT.709 linear light",
                    "alpha": "straight, 16-bit coverage", "stack_bottom_to_top": ["base", "frame", "foreground"],
                    "matte": "corrected alpha at delivery dimensions",
                    "report": "../render-report.json", "quality_audit": report["quality_audit"],
                    "logo_review": report["logo_review"], "matte_edits": report["matte_edits"], "files": self.files}
        path = self.folder / "timeline.json"
        path.write_text(json.dumps(timeline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"path": "handoff/timeline.json", "sha256": sha256(path), "layers": list(self.names)}


def reassemble(folder, index, output):
    folder = Path(folder)
    data = json.loads((folder / "timeline.json").read_text(encoding="utf-8"))
    if not 0 <= index < data["frames"]:
        raise ValueError("帧号超出交接包区间")
    hashes = {item["path"]: item["sha256"] for item in data["files"]}
    result = None
    for name in ("base", "frame", "foreground"):
        relative = f"{name}/{index:05d}.png"
        path = folder / relative
        if sha256(path) != hashes.get(relative):
            raise ValueError(f"交接层指纹不一致：{relative}")
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None or image.dtype != np.uint16 or tuple(image.shape[:2][::-1]) != tuple(data["canvas"]):
            raise ValueError(f"交接层尺寸或精度无效：{relative}")
        rgb = linearize(image[:, :, :3].astype("float32") / 65535)
        if result is None:
            result = rgb
        else:
            alpha = image[:, :, 3:].astype("float32") / 65535
            result = rgb * alpha + result * (1 - alpha)
    if not cv2.imwrite(str(output), np.rint(encode_light(result) * 65535).astype("uint16")):
        raise OSError("无法写入重组帧")
    return {"frame": index, "output": str(output), "sha256": sha256(output)}
