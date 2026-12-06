"""Frame-indexed logo fixes, final-video comparisons and human sign-off."""

import json
from datetime import datetime, timezone
from hashlib import sha256 as hash_bytes
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .artifacts import job_lock, publish
from .core import load_job, sha256
from .products import normalized_coords, pixel_box


def load_fixes(path, spec, count):
    """Accept normalized, job-local corrections with optional canvas/source binding."""
    if path is None:
        return {}, None
    path = Path(path).expanduser().resolve()
    manifest_bytes = path.read_bytes()
    data = json.loads(manifest_bytes)
    if not isinstance(data, dict) or not isinstance(data.get("fixes"), list):
        raise ValueError("Logo 修复清单须有 fixes 列表")
    for field, name in (("job", "id"), ("canvas", "canvas"), ("source_sha256", "source_sha256")):
        if field in data and data[field] != spec[name]:
            raise ValueError(f"Logo 修复清单的 {field} 与当前任务不符")
    fixes, assets = {}, {}
    manifest = {"dependencies": [str(path)], "manifest_sha256": hash_bytes(manifest_bytes).hexdigest(), "fixes": []}
    for item in data["fixes"]:
        if not isinstance(item, dict) or set(item) - {"frame", "box", "image"}:
            raise ValueError("每项 Logo 修复使用 frame、box 和可选 image")
        index = item.get("frame")
        if type(index) is not int or not 0 <= index < count:
            raise ValueError(f"Logo 修复帧号须在 0–{count - 1} 内")
        box = normalized_coords(item.get("box"), "Logo 修复区域", 4)
        image, image_hash = None, None
        if "image" in item:
            if not isinstance(item["image"], str) or not item["image"].strip():
                raise ValueError("Logo 贴片须为有效的 PNG 路径")
            patch = (path.parent / item["image"]).resolve()
            if patch.suffix.lower() != ".png" or not patch.is_file():
                raise ValueError("Logo 贴片须为现有 PNG 文件")
            if patch not in assets:
                raw = patch.read_bytes()
                decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if (decoded is None or decoded.ndim != 3 or decoded.shape[2] not in (3, 4)
                        or decoded.dtype != np.uint8):
                    raise ValueError(f"{patch.name} 须为 8 位 RGB 或 RGBA PNG")
                assets[patch] = decoded, hash_bytes(raw).hexdigest()
                manifest["dependencies"].append(str(patch))
            image, image_hash = assets[patch]
        fixes.setdefault(index, []).append((box, image))
        manifest["fixes"].append({"frame": index, "box": box, "image_sha256": image_hash})
    return fixes, manifest


def apply_fixes(original, plate, protection, changes):
    """Restore approved source pixels or composite a supplied patch before framing."""
    from .master import encode_light, linearize, srgb_to_linear

    limit = np.iinfo(original.dtype).max
    high = original.dtype == np.uint16
    if protection is not None and plate is not original:
        blend = protection[:, :, None].astype("float32") / 255.
        if high:
            merged = linearize(original.astype("float32") / limit) * blend
            merged += linearize(plate.astype("float32") / limit) * (1 - blend)
            plate = np.rint(encode_light(merged) * limit).astype(original.dtype)
        else:
            plate = np.rint(original * blend + plate * (1 - blend)).astype(original.dtype)
    if not changes:
        return plate, original, protection
    plate = plate.copy()
    mask = np.zeros(original.shape[:2], np.uint8) if protection is None else protection.copy()
    reference = original.copy()
    h, w = mask.shape
    for box, image in changes:
        x0, y0, x1, y1 = pixel_box(box, w, h)
        region = np.s_[y0:y1, x0:x1]
        if image is None:
            reference[region] = original[region]
            plate[region] = original[region]
            mask[region] = 255
            continue
        if image.shape[2] == 3:
            pixels = cv2.resize(image, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LANCZOS4).astype(original.dtype)
            if high:
                patch = srgb_to_linear(image.astype("float32") / 255)
                patch = cv2.resize(patch, (x1-x0, y1-y0), interpolation=cv2.INTER_LANCZOS4)
                pixels = np.rint(encode_light(patch) * limit).astype(original.dtype)
            active = np.ones(pixels.shape[:2], dtype=bool)
        else:
            # Resize premultiplied RGB so transparent PNG borders cannot bleed into the mark.
            alpha = image[:, :, 3].astype("float32") / 255
            size = (x1 - x0, y1 - y0)
            coverage = cv2.resize(alpha, size)[:, :, None]
            if high:
                rgb = srgb_to_linear(image[:, :, :3].astype("float32") / 255)
                premultiplied = cv2.resize(rgb * alpha[:, :, None], size)
                under = linearize(original[region].astype("float32") / limit)
                pixels = np.rint(encode_light(premultiplied + under * (1 - coverage)) * limit).astype(original.dtype)
            else:
                rgb = cv2.resize(image[:, :, :3] * alpha[:, :, None], size)
                pixels = np.rint(rgb + original[region] * (1 - coverage)).clip(0, 255).astype(original.dtype)
            active = coverage[:, :, 0] > 0
        reference[region][active] = pixels[active]
        plate[region][active] = pixels[active]
        mask[region][active] = 255
    return plate, reference, mask


class LogoAudit:
    """Compare only fully visible protected pixels at the actual delivery size."""

    def __init__(self, folder, export):
        self.folder, self.export = Path(folder), export
        self.reference_folder = self.folder.parent / ".logo-reference"
        self.pending, self.frames = {}, []

    def capture(self, index, reference, composed, mask, in_window, alpha, glass, weight, repaired):
        if mask is None:
            return
        roi = mask > 0
        bounds = cv2.boundingRect(mask)
        if not bounds[2] or not bounds[3]:
            return
        # Outside the aperture, a mark is comparable only when it is solidly in front of the frame.
        visible = in_window.copy()
        if weight >= .995:
            opaque = alpha >= 250
            if glass is not None:
                opaque &= glass <= 5
            visible |= opaque
        visible &= mask >= 250
        rows, cols = np.nonzero(visible)
        samples = len(rows)
        if samples > 768:
            chosen = np.linspace(0, samples - 1, 768).astype(np.intp)
            rows, cols = rows[chosen], cols[chosen]
        record = {"frame": index, "box_px": list(bounds), "repaired": repaired,
                  "visible_pixels": samples, "region_pixels": int(np.count_nonzero(roi)),
                  "samples": len(rows)}
        crop = None
        if self.export != "none":
            self.reference_folder.mkdir(exist_ok=True)
            crop = self.reference_folder / f"{index:05d}.png"
            if not cv2.imwrite(str(crop), self._crop(reference, bounds), [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError("无法保存 Logo 对照参考图")
        self.pending[index] = record, rows, cols, reference[rows, cols], composed[rows, cols], crop

    @staticmethod
    def _crop(image, bounds):
        x, y, w, h = bounds
        roi = image[y:y+h, x:x+w]
        scale = min(1., 384 / max(w, h))
        return roi if scale == 1 else cv2.resize(roi, (max(1, round(w * scale)), max(1, round(h * scale))),
                                                interpolation=cv2.INTER_AREA)

    def scan(self, index, frame):
        data = self.pending.pop(index, None)
        if data is None:
            return None
        record, rows, cols, expected, before, crop = data
        error = None
        if len(rows):
            decoded = frame[rows, cols].astype("float32")
            reference_error = float(np.mean(np.abs(before.astype("float32") - expected)))
            codec_error = float(np.mean(np.abs(decoded - before)))
            error = float(np.mean(np.abs(decoded - expected)))
            record.update(before_encode_mae=round(reference_error, 3), codec_mae=round(codec_error, 3),
                          decoded_reference_mae=round(error, 3))
            record["status"] = "flagged" if reference_error > 2 or error > 12 else "compared"
        else:
            record["status"] = "not_visible"
        if crop is not None and (self.export == "all" or record["status"] == "flagged" or record["repaired"]):
            reference_crop = cv2.imread(str(crop), cv2.IMREAD_COLOR)
            if reference_crop is None:
                raise OSError("无法读取 Logo 对照参考图")
            decoded_crop = self._crop(frame, record["box_px"])
            panel = np.concatenate((reference_crop, decoded_crop), axis=1)
            self.folder.mkdir(exist_ok=True)
            name = f"{index:05d}-reference-and-final.png"
            if not cv2.imwrite(str(self.folder / name), panel):
                raise OSError("无法写入 Logo 对照图")
            record["review_image"] = f"logo-review/{name}"
        if crop is not None:
            crop.unlink()
        self.frames.append(record)
        return error

    def summary(self, fixes):
        return {"status": "pending" if self.frames else "not_configured", "frames": self.frames,
                "compared_frames": sum(1 for row in self.frames if row["samples"]),
                "flagged_frames": [row["frame"] for row in self.frames if row["status"] == "flagged"],
                "not_visible_frames": [row["frame"] for row in self.frames if row["status"] == "not_visible"],
                "fix_manifest": fixes}


def logo_status(job, report, *, current=None):
    from .delivery_review import is_current
    entry = report.get("logo_review", {})
    result = {"status": entry.get("status", "not_configured"),
              "compared_frames": entry.get("compared_frames", 0),
              "flagged_frames": entry.get("flagged_frames", [])}
    approval = job / "logo-approval.json"
    if approval.is_file():
        signed = json.loads(approval.read_text(encoding="utf-8"))
        current = is_current(job, report) if current is None else current
        if current and signed["output_sha256"] == report.get("output_sha256"):
            if signed.get("render_revision") != report.get("render_revision") and signed.get("render_revision"):
                return {**result, "status": "stale"}
            result.update(signed)
        else:
            result["status"] = "stale"
    return result


def sign_logo(job, decision, reviewer, note):
    job = Path(job)
    with job_lock(job), TemporaryDirectory(dir=job, prefix=".framebreak-logo-") as temp:
        spec, _ = load_job(job)
        report = json.loads((job / "render-report.json").read_text(encoding="utf-8"))
        checks = report.get("logo_review", {})
        from .delivery_review import is_current
        digest = report.get("output_sha256")
        if not is_current(job, report) or report.get("source_sha256") != spec["source_sha256"]:
            raise ValueError("成片或源片已变化，请先重新渲染和查看 Logo 质检")
        if not checks.get("frames") or (decision == "pass" and not checks.get("compared_frames")):
            raise ValueError("该成片没有可供签收的 Logo 对照帧")
        if decision not in ("pass", "revise") or not reviewer.strip() or not note.strip():
            raise ValueError("请填写验收人、结论与具体备注")
        signed = {"status": "approved" if decision == "pass" else "needs_revision", "scope": "logo",
                  "reviewer": reviewer.strip(), "note": note.strip(), "canvas": spec["canvas"],
                  "output_sha256": digest, "render_revision": report.get("render_revision"), "reviewed_at_utc": datetime.now(timezone.utc).isoformat()}
        stage = Path(temp)
        (stage / "logo-approval.json").write_text(json.dumps(signed, ensure_ascii=False, indent=2) + "\n")
        publish(job, stage, ("logo-approval.json",))
        return signed
