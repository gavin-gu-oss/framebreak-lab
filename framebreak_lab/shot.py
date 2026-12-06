"""Shot composition shared by preflight, previews and delivery."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .annotations import read_mask
from .artifacts import job_lock, publish
from .core import load_job, probe_video
from .geometry import FrameGeometry
from .media import timestamp_mode
from .products import pixel_box, shot_settings, validate_matte_use
from .timing import analyze_shot


def job_masks(job, spec):
    report = json.loads((job / "matting-report.json").read_text(encoding="utf-8"))
    if report.get("source_sha256") != spec["source_sha256"]:
        raise ValueError("蒙版与原片的指纹不一致")
    validate_matte_use(spec, report)
    masks = sorted((job / "mattes").glob("*.png"))
    if (not masks or len(masks) != report["frames"]
            or any(p.name != f"{i:05d}.png" for i, p in enumerate(masks))):
        raise ValueError("逐帧蒙版为空，或数量与编号不一致")
    return report, masks


def design(job, updates):
    if not isinstance(updates, dict):
        raise ValueError("镜头修改须为 JSON 对象")
    job = Path(job)
    with job_lock(job), TemporaryDirectory(dir=job, prefix=".framebreak-design-") as temp:
        spec, source = load_job(job)
        info = probe_video(source)
        shot = spec.get("shot", {}).copy()
        pop_at = updates.get("pop_at", spec.get("pop_at"))
        if pop_at is not None and (type(pop_at) not in (float, int)
                                   or not math.isfinite(pop_at) or not 0 <= pop_at < info["duration"]):
            raise ValueError("破框开始秒数必须在视频时长以内")
        if updates.get("pop_mode") in ("timed", "border-touch") or (
                "pop_at" in updates and pop_at is not None and "pop_mode" not in updates):
            shot.update(start_frame=None, end_frame=None)
        if "pop_at" in updates and pop_at is not None and "pop_mode" not in updates:
            shot["pop_mode"] = "timed"
        if updates.get("pop_mode") in ("border-touch", "frame-range") and "pop_at" not in updates:
            pop_at = None
        shot.update({k: v for k, v in updates.items() if k != "pop_at"})
        shot.setdefault("style", spec["style"])
        shot = shot_settings(spec["category"], shot, info, pop_at)
        from .core import STYLES
        if shot["style"] not in STYLES:
            raise ValueError("未知画框样式")
        spec.update(shot=shot, pop_at=pop_at, style=shot["style"])
        stage = Path(temp)
        (stage / "job.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        publish(job, stage, ("job.json",))
        return spec


class Shot:
    def __init__(self, job, spec, masks, info, *, logo_fixes=None, corrections=True, cache=None, high=False, area_cache=None):
        from .compositor import region_assets
        from .logo import load_fixes
        from .matte_edits import MatteEdits
        from .tracking import PlanarLogo

        self.job, self.spec, self.masks, self.info = job, spec, masks, info
        self.width, self.height = spec["canvas"]
        self.size = (self.width, self.height)
        self.options = spec.get("shot", {})
        self.geometry = FrameGeometry(*self.size, spec["style"], self.options.get("frame_keyframes", []))
        if self.geometry.keys and self.geometry.keys[-1]["frame"] >= len(masks):
            raise ValueError("画框关键帧超出实际源片帧数")
        self.fixes, self.fix_manifest = load_fixes(logo_fixes, spec, len(masks))
        self.track = PlanarLogo(job, job / "source.mp4", len(masks))
        self.edits = MatteEdits(job, job / "source.mp4", masks, active=corrections, cache=cache)
        self.static, self.sequences = region_assets(job, spec, len(masks), self.size, native=high)
        self.high, self.area_cache = high, area_cache
        self.protection = None
        if self.options.get("protect_boxes"):
            self.protection = np.zeros((self.height, self.width), np.uint8)
            for box in self.options["protect_boxes"]:
                left, top, right, bottom = pixel_box(box, *self.size)
                self.protection[top:bottom, left:right] = 255
        self.plan = None
        self.last_gate = {"removed_px": 0, "haze_reduced_px": 0}
        self.last_visible_alpha = None
        self.repair_rollbacks = {}
        self.post_repair_median_frames = set()

    def corrected_alpha(self, index, *, native=False):
        """Keep deliberate edits, but reject propagation that creates a blink."""
        alpha = self.edits.alpha(index, native=native)
        operations = self.edits.operations.get(index, [])
        if (not self.options.get("propagated_flicker_guard", True) or not 0 < index < len(self.masks) - 1
                or not operations or any(op.get("op") == "replace" or op.get("frame") == index
                                      for op in operations)):
            return alpha
        from .outframe import repair_creates_pop_flicker

        def area(image, at):
            size = tuple(max(2, round(n * min(1., 480 / max(image.shape)))) for n in image.shape[::-1])
            tiny = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            border = self.geometry.at(at, size, surface=False)[0] > 127
            return int(round(np.count_nonzero((tiny > np.iinfo(tiny.dtype).max / 2) & border)
                             * (1080 / size[0]) ** 2))

        raw = read_mask(self.masks[index], native=native)
        prev = read_mask(self.masks[index - 1], native=native)
        following = read_mask(self.masks[index + 1], native=native)
        values = (area(raw, index), area(alpha, index), area(prev, index - 1), area(following, index + 1))
        if repair_creates_pop_flicker(*values):
            self.repair_rollbacks[index] = {"frame": index, "reason": "propagation_creates_pop_flicker",
                                            "before_ref_px": values[0], "after_ref_px": values[1]}
            return raw
        return alpha

    def temporal_alpha(self, index, alpha, *, native=False):
        """When explicitly enabled, median propagated repairs after correction."""
        if (not self.options.get("border_temporal_median", False) or not 0 < index < len(self.masks)-1
                or self.geometry.keys):
            return alpha
        for other in (index-1, index, index+1):
            if any(op.get("op") == "replace" or op.get("frame") == other
                   for op in self.edits.operations.get(other, [])):
                return alpha
        from .outframe import border_median
        neighbours = []
        for other in (index - 1, index + 1):
            a = self.corrected_alpha(other, native=native)
            neighbours.append(cv2.resize(a, alpha.shape[::-1], interpolation=cv2.INTER_LINEAR)
                              if a.shape != alpha.shape else a)
        border = self.geometry.at(index, alpha.shape[::-1], surface=False)[0]
        if self.edits.operations.get(index):
            self.post_repair_median_frames.add(index)
        return border_median(neighbours[0], alpha, neighbours[1], border)

    def timing(self):
        if self.plan is None:
            def reader(index):
                alpha = self.corrected_alpha(index)
                return self.temporal_alpha(index, alpha)
            def key(index, box):
                from .core import sha256
                mask = self.masks[index]
                stat = mask.stat()
                ops = self.edits.operations.get(index, [])
                repairs = [sha256(self.job / "matte-edits" / op["image"]) for op in ops if op["op"] == "replace"]
                return (self.spec["source_sha256"], self.geometry.style, self.size, box,
                        self.options.get("outframe_anchor", True), self.options.get("border_temporal_median", False),
                        self.options.get("propagated_flicker_guard", True), str(mask),
                        stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, json.dumps(ops), tuple(repairs))
            self.plan = analyze_shot(self.geometry, self.masks, self.options, self.info, self.spec.get("pop_at"),
                                     reader, cache=self.area_cache, cache_key=key)
        return self.plan

    def compose(self, index, original, plate=None, *, layers=None):
        from .compositor import border_regions, composite
        from .logo import apply_fixes

        border, color = self.geometry.at(index)
        if original.shape[:2] != border.shape:
            original = cv2.resize(original, self.size, interpolation=cv2.INTER_CUBIC)
        alpha = self.corrected_alpha(index, native=self.high)
        if alpha.shape != border.shape:
            alpha = cv2.resize(alpha, self.size, interpolation=cv2.INTER_LINEAR)
        alpha = self.temporal_alpha(index, alpha, native=self.high)
        weight = self.timing()[0][index]
        gate = None
        if weight > .02 and (self.options.get("outframe_anchor", True) or self.options.get("outframe_haze", True)):
            from .outframe import visible_gate
            gate, self.last_gate = visible_gate(alpha, border,
                                                anchor=self.options.get("outframe_anchor", True),
                                                haze=self.options.get("outframe_haze", True))
        else:
            self.last_gate = {"removed_px": 0, "haze_reduced_px": 0}
        self.last_visible_alpha = alpha if gate is None else np.rint(alpha.astype("float32") * gate).astype(alpha.dtype)
        auxiliary = dict(self.static)
        for name, folder in self.sequences.items():
            auxiliary[name] = cv2.resize(read_mask(folder / self.masks[index].name, native=self.high), self.size)
        protection = auxiliary.get("protect")
        if protection is not None and protection.dtype == np.uint16:
            protection = ((protection.astype("uint32") + 128) // 257).astype("uint8")
        if self.protection is not None:
            protection = self.protection if protection is None else np.maximum(protection, self.protection)
        changes = self.fixes.get(index)
        plate, reference, protection = apply_fixes(original, original if plate is None else plate, protection, changes)
        tracked = self.track.patches(index, self.size)
        if tracked:
            plate, reference, protection = self.track.apply(plate, reference, protection, tracked, auxiliary.get("occlusion"))
        if not self.geometry.keys:
            if "regions" not in self.geometry.base:
                self.geometry.base["regions"] = border_regions(border, 128)
            regions = self.geometry.base["regions"]
        else:
            regions = None
        tint = tuple(reversed(self.options.get("glass_tint_rgb", [132, 153, 172])))
        glass = auxiliary.get("glass")
        occlusion = auxiliary.get("occlusion")
        if glass is not None and occlusion is not None:
            glass = np.rint(glass * (1 - occlusion.astype("float32") / np.iinfo(occlusion.dtype).max)).astype(glass.dtype)
            auxiliary["glass"] = glass
        if layers is not None:
            np.copyto(layers[2], plate)
        composed, overlap = composite(plate, alpha, border, weight, frame_color=color, regions=regions,
                                      glass=glass, glass_opacity=self.options.get("glass_opacity", .25),
                                      glass_tint=tint, highlight_mask=auxiliary.get("glass-highlights"), glass_highlights=self.options.get("glass_highlights", 0.),
                                      shadow_direction=self.options.get("shadow_direction", [.75, 1.]),
                                      shadow_distance=self.options.get("shadow_distance", 1.),
                                      shadow_softness=self.options.get("shadow_softness", 1.),
                                      foreground_rgb=self.edits.decontaminate(plate, alpha), layers=layers[:2] if layers else None,
                                      outframe_gate=gate)
        return composed, overlap, alpha, auxiliary, reference, protection, border, color, bool(changes or tracked)


def preflight(job, panel=None, alternate=None):
    job = Path(job)
    with job_lock(job):
        spec, source = load_job(job)
        info = probe_video(source)
        out = {"job": spec["id"], "format": spec["format"], "source": info, "timestamps": timestamp_mode(source)}
        if not (job / "matting-report.json").is_file():
            out["contact_reason"] = "missing_mattes"
            return out
        _, masks = job_masks(job, spec)
        logo_path = job / "logo-fixes.json"
        shot = Shot(job, spec, masks, info, logo_fixes=logo_path if logo_path.is_file() else None)
        out.update(shot.timing()[2])
        other = None
        if alternate is not None:
            if not isinstance(alternate, dict):
                raise ValueError("对照画框须为 JSON 对象")
            settings = shot_settings(spec["category"], {**shot.options, **alternate}, info, spec.get("pop_at"))
            other = Shot(job, {**spec, "shot": settings, "style": settings["style"]}, masks, info)
            out["alternate"] = other.timing()[2]
        if panel is not None:
            storyboard(source, shot, other, panel)
        return out


def storyboard(source, shot, alternate, path):
    plan = shot.timing()[2]
    indices = sorted(set([0, len(shot.masks)-1, *[i for i in (plan["first_touch_frame"], plan["peak_frame"]) if i is not None]]))
    capture = cv2.VideoCapture(str(source))
    rows = []
    try:
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"无法定位分镜帧 {index}")
            tiles = []
            for version in (shot, alternate):
                if version is None:
                    continue
                image = version.compose(index, frame)[0]
                size = tuple(max(1, round(n * 480 / max(version.size))) for n in version.size)
                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                cv2.putText(image, str(index), (10, 32), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
                tiles.append(image)
            rows.append(np.hstack(tiles))
    finally:
        capture.release()
    if not cv2.imwrite(str(path), np.vstack(rows)):
        raise OSError("无法写入分镜图")
