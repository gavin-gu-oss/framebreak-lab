"""Non-destructive native-size mask corrections and guarded propagation."""

import hashlib
import json
import math
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .annotations import read_mask
from .artifacts import job_lock, publish
from .core import load_job, sha256
from .motion import grayscale_video, track_points
from .products import normalized_coords, pixel_box


def frame_number(number, count):
    if type(number) is not int or not 0 <= number < count:
        raise ValueError(f"帧号须在 0–{count-1} 内")
    return number


def validate_edit(edit, count):
    if not isinstance(edit, dict):
        raise ValueError("蒙版修改须为 JSON 对象")
    op = edit.get("op")
    if op not in ("add", "subtract", "replace", "lock", "decontaminate", "refine"):
        raise ValueError("蒙版操作须为 add、subtract、replace、lock、refine 或 decontaminate")
    if op == "decontaminate":
        strength = edit.get("strength")
        if type(strength) not in (int, float) or not 0 <= strength <= 1:
            raise ValueError("去色污染强度须为 0–1")
        return {"op": op, "strength": strength}
    index = frame_number(edit.get("frame"), count)
    if op in ("lock", "refine"):
        end = frame_number(edit.get("end", index), count)
        if end < index:
            raise ValueError("锁定区间末帧早于首帧")
        settings = {"op": op, "frame": index, "end": end}
        if op == "refine":
            strength = edit.get("strength", .75)
            radius = edit.get("radius_px", 7)
            if type(strength) not in (float, int) or not 0 <= strength <= 1 or type(radius) is not int or not 2 <= radius <= 40:
                raise ValueError("边缘精修强度须在 0–1，半径须为 2–40 个原片像素")
            settings.update(box=normalized_coords(edit.get("box", [0,0,1,1]), "精修范围", 4),
                            radius_px=radius, strength=strength)
        return settings
    if op == "replace":
        image = edit.get("image")
        if not isinstance(image, str) or not image.strip() or Path(image).suffix.lower() != ".png":
            raise ValueError("修正蒙版须为 PNG")
        return {"op": op, "frame": index, "image": image}
    points = edit.get("points")
    if not isinstance(points, list) or not 1 <= len(points) <= 1024:
        raise ValueError("笔画需要 1–1024 项归一化坐标")
    radius = edit.get("radius", .008)
    strength = edit.get("strength", 1.)
    radius_ok = type(radius) in (int, float) and .001 <= radius <= .15
    strength_ok = type(strength) in (int, float) and 0 < strength <= 1
    if not radius_ok or not strength_ok:
        raise ValueError("笔画半径须为 .001–.15，强度须在 0–1 内")
    reach = edit.get("reach", 0)
    if type(reach) is not int or not 0 <= reach <= 96:
        raise ValueError("双向传播半径须为 0–96 帧")
    return {"op": op, "frame": index, "points": [normalized_coords(p, "笔画点", 2) for p in points],
            "radius": radius, "strength": strength, "reach": reach}


def update_edits(job, edit, *, root=None):
    """Append one action or undo the latest action. PNGs are copied into the job."""
    from .shot import job_masks
    job = Path(job)
    with job_lock(job), TemporaryDirectory(dir=job, prefix=".framebreak-edit-") as temp:
        spec, _ = load_job(job)
        _, masks = job_masks(job, spec)
        file = job / "matte-edits.json"
        data = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {"actions": []}
        stage = Path(temp)
        names = ["matte-edits.json"]
        if edit == {"op": "undo"}:
            if not data["actions"]:
                raise ValueError("没有可撤销的修改")
            data["actions"].pop()
        else:
            action = validate_edit(edit, len(masks))
            if action["op"] == "replace":
                source = Path(root or ".") / action["image"]
                alpha = read_mask(source, native=True)
                info = spec["source_probe"]
                if abs(alpha.shape[1] / alpha.shape[0] - info["width"] / info["height"]) > .03:
                    raise ValueError("修正蒙版的构图比例与源片不一致")
                dirname = "matte-edits"
                if (job / dirname).exists():
                    shutil.copytree(job / dirname, stage / dirname)
                else:
                    (stage / dirname).mkdir()
                name = f"{sha256(source)}.png"
                shutil.copyfile(source, stage / dirname / name)
                action["image"] = name
                names.append(dirname)
            data["actions"].append(action)
        (stage / file.name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        publish(job, stage, names)
        return {"actions": len(data["actions"]), "status": "updated"}


class MatteEdits:
    def __init__(self, job, source, masks, *, active=True, cache=None):
        self.job, self.source, self.masks, self.cache = job, source, masks, cache
        path = job / "matte-edits.json"
        actions = json.loads(path.read_text(encoding="utf-8"))["actions"] if active and path.is_file() else []
        self.enabled = bool(actions)
        self.operations, self.stops = {}, []
        self.strength = 0.
        self.hits = 0
        self.cache_namespace = None
        self.frame_size = None
        if actions:
            actions = [validate_edit(item, len(masks)) for item in actions]
            if cache is not None:
                self.cache_namespace = sha256(source)
            info = cv2.VideoCapture(str(source))
            try:
                self.frame_size = (int(info.get(cv2.CAP_PROP_FRAME_WIDTH)), int(info.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            finally:
                info.release()
            if min(self.frame_size) < 2:
                raise ValueError("无法取得原片尺寸以精修")
            self.build(actions)

    def build(self, actions):
        locks = set()
        # Snapshot at each lock. Earlier direct edits stay visible, later edits cannot modify locked frames.
        with grayscale_video(self.source) as read:
            for item in actions:
                op = item["op"]
                if op == "decontaminate":
                    self.strength = item["strength"]
                    continue
                index = item["frame"]
                if op == "lock":
                    locks.update(range(index, item["end"] + 1))
                    continue
                if op == "refine":
                    for at in range(index, item["end"] + 1):
                        if at not in locks:
                            self.operations.setdefault(at, []).append(item)
                    continue
                if index in locks:
                    self.stops.append({"frame": index, "anchor": index, "reason": "locked"})
                    continue
                self.operations.setdefault(index, []).append(item)
                if "reach" not in item or item["reach"] == 0:
                    continue
                anchor = read(index)
                scale = np.array([anchor.shape[1]-1, anchor.shape[0]-1], dtype="float32")
                center = np.float32(item["points"]) * scale
                for step in (-1, 1):
                    previous, points = anchor, center.copy()
                    for distance in range(1, item["reach"] + 1):
                        other = index + step * distance
                        if not 0 <= other < len(self.masks):
                            break
                        if other in locks:
                            self.stops.append({"frame": other, "anchor": index, "reason": "locked"})
                            break
                        current = read(other)
                        found, reason = track_points(previous, current, points)
                        if found is not None:
                            moved, good = found
                            if np.count_nonzero(good) >= math.ceil(len(good) * .7):
                                displacement = np.median((moved - points)[good], axis=0)
                                points = np.where(good[:, None], moved, points + displacement)
                                if np.all((points >= 0) & (points <= scale)):
                                    self.operations.setdefault(other, []).append(
                                        {**item, "points": (points / scale).tolist()})
                                    previous = current
                                    continue
                        self.stops.append({"frame": other, "anchor": index,
                                           "reason": reason or "occluded_or_low_confidence"})
                        break
        self.locked = sorted(locks)

    def alpha(self, index, *, native=False):
        ops = self.operations.get(index)
        if not ops:
            return read_mask(self.masks[index], native=native)
        cache = None
        if self.cache is not None:
            replacements = [sha256(self.job / "matte-edits" / item["image"])
                            for item in ops if item["op"] == "replace"]
            key_inputs = [3, self.cache_namespace, self.frame_size, sha256(self.masks[index]), ops, replacements]
            key = hashlib.sha256(json.dumps(key_inputs, sort_keys=True).encode()).hexdigest()
            cache = self.cache / f"{key}.png"
            if cache.is_file():
                self.hits += 1
                return read_mask(cache, native=native)
        alpha = read_mask(self.masks[index], native=True)
        alpha = cv2.resize(to_u16(alpha), self.frame_size, interpolation=cv2.INTER_LINEAR)
        guide = None
        for item in ops:
            if item["op"] == "replace":
                path = self.job / "matte-edits" / item["image"]
                alpha = cv2.resize(to_u16(read_mask(path, native=True)), self.frame_size, interpolation=cv2.INTER_LINEAR)
            elif item["op"] == "refine":
                if guide is None:
                    cap = cv2.VideoCapture(str(self.source))
                    try:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                        ok, guide = cap.read()
                        if not ok:
                            raise RuntimeError(f"无法读取原片精修帧 {index}")
                    finally:
                        cap.release()
                refine_edges(alpha, guide, item)
            else:
                self.stroke(alpha, item)
        if cache is not None:
            cache.parent.mkdir(exist_ok=True)
            with TemporaryDirectory(dir=cache.parent) as tmp:
                staged = Path(tmp) / cache.name
                if not cv2.imwrite(str(staged), alpha):
                    raise OSError("无法保存精修蒙版预览缓存")
                os.replace(staged, cache)
        return alpha if native else ((alpha.astype("uint32") + 128) // 257).astype("uint8")

    def stroke(self, alpha, item):
        w, h = self.frame_size
        radius = max(1, round(min(w, h) * item["radius"]))
        points = np.rint(np.float32(item["points"]) * [w - 1, h - 1]).astype("int32")
        left, top = np.maximum(points.min(axis=0) - radius * 2, 0)
        right, bottom = np.minimum(points.max(axis=0) + radius * 2 + 1, (w, h))
        points -= (left, top)
        coverage = np.zeros((bottom-top, right-left), np.uint8)
        cv2.polylines(coverage, [points], False, 255, radius * 2, cv2.LINE_AA)
        for point in (points[0], points[-1]):
            cv2.circle(coverage, tuple(point), radius, 255, -1, cv2.LINE_AA)
        soft = cv2.GaussianBlur(coverage, (0, 0), max(.5, radius * .18)).astype("f")
        blend = soft * (item["strength"] / 255.)
        roi = alpha[top:bottom, left:right]
        target = 65535 if item["op"] == "add" else 0
        roi[:] = np.rint(roi * (1 - blend) + target * blend).astype("uint16")

    def decontaminate(self, source, alpha):
        if self.strength == 0:
            return None
        full = 65535 if alpha.dtype == np.uint16 else 255
        color = source.astype("float32")
        a = alpha.astype("float32") / full
        background = (a < .035).astype("float32")
        bg = cv2.blur(color * background[:, :, None], (13, 13))
        coverage = cv2.blur(background, (13, 13))
        estimate = bg / np.maximum(coverage[:, :, None], 1e-6)
        unmixed = (color - estimate * (1 - a[:, :, None])) / np.maximum(a[:, :, None], .12)
        strength = self.strength * (coverage > .03) * (a > .12) * (a < .97)
        return np.rint(color + (np.clip(unmixed, 0, full) - color) * strength[:, :, None]).astype(source.dtype)


def to_u16(alpha):
    return alpha if alpha.dtype == np.uint16 else alpha.astype("uint16") * 257


def refine_edges(alpha, source, item):
    """Luma-guided matte smoothing restricted to the soft transition and selected ROI."""
    h, w = alpha.shape
    x0, y0, x1, y1 = pixel_box(item["box"], w, h)
    radius = item["radius_px"]
    x2, y2 = max(0, x0 - 2*radius), max(0, y0 - 2*radius)
    region = np.s_[y2:min(h, y1+2*radius), x2:min(w, x1+2*radius)]
    reference = cv2.cvtColor(source[region], cv2.COLOR_BGR2GRAY).astype("float32") / 255
    mask = alpha[region].astype("float32") / 65535
    def mean(image):
        return cv2.boxFilter(image, -1, (2*radius+1, 2*radius+1), borderType=cv2.BORDER_REFLECT101)

    g, a = mean(reference), mean(mask)
    slope = (mean(reference * mask) - g*a) / np.maximum(mean(reference*reference) - g*g + .002, .002)
    predicted = mean(slope) * reference + mean(a - slope*g)
    inner = np.s_[y0-y2:y1-y2, x0-x2:x1-x2]
    partial = mask[inner]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    distance = np.minimum(np.minimum(xx-x0+1 if x0 > 0 else radius, x1-xx if x1 < w else radius),
                          np.minimum(yy-y0+1 if y0 > 0 else radius, y1-yy if y1 < h else radius))
    mix = np.clip(distance / radius, 0, 1) * item["strength"] * np.clip(4*partial*(1-partial), 0, 1)
    alpha[y0:y1, x0:x1] = np.rint(
        np.clip(partial + mix*(predicted[inner]-partial), 0, 1) * 65535).astype("uint16")
