"""Planar Logo tracking with explicit occlusion and manual restart frames."""

import json
from pathlib import Path

import cv2
import numpy as np

from .core import sha256
from .matte_edits import frame_number
from .motion import grayscale_video, track_points
from .products import normalized_coords


def read_quad(value):
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError("Logo 四角按左上、右上、右下、左下填写")
    quad = np.float32([normalized_coords(point, "Logo 角点", 2) for point in value])
    if not cv2.isContourConvex(quad) or cv2.contourArea(quad, oriented=True) <= .00001:
        raise ValueError("Logo 四角必须构成顺时针凸四边形")
    return quad


class PlanarLogo:
    def __init__(self, job, source, count):
        self.dependencies, self.tracks, self.report = [], [], []
        file = job / "logo-track.json"
        if not file.is_file():
            return
        data = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("tracks"), list):
            raise ValueError("Logo 跟踪配置须包含 tracks 列表")
        self.dependencies.append(str(file.resolve()))
        with grayscale_video(source) as read:
            for item in data["tracks"]:
                self.tracks.append(self.solve(file, item, count, read))

    def solve(self, file, item, count, read):
        if not isinstance(item, dict) or not isinstance(item.get("image"), str):
            raise ValueError("每条 Logo 跟踪须有一张批准的 PNG")
        path = (file.parent / item["image"]).resolve()
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if path.suffix.lower() != ".png" or image is None or image.ndim != 3 or image.shape[2] not in (3, 4) or min(image.shape[:2]) < 2:
            raise ValueError("Logo 跟踪贴片须为 RGB/RGBA PNG")
        self.dependencies.append(str(path))
        start = frame_number(item.get("start"), count)
        end = frame_number(item.get("end"), count)
        blur = item.get("motion_blur", 0)
        if start > end or type(blur) not in (float, int) or not 0 <= blur <= 1:
            raise ValueError("跟踪范围或运动模糊无效")
        anchors = {start: read_quad(item.get("quad"))}
        for entry in item.get("keyframes", []):
            i = frame_number(entry.get("frame"), count)
            if not start <= i <= end:
                raise ValueError("Logo 关键帧超出区间")
            anchors[i] = read_quad(entry.get("quad"))
        hidden = set()
        for span in item.get("occluded", []):
            if not isinstance(span, list) or len(span) != 2:
                raise ValueError("Logo 遮挡须为 [首帧, 末帧]")
            a, b = [frame_number(n, count) for n in span]
            if not start <= a <= b <= end:
                raise ValueError("Logo 遮挡区间无效")
            hidden.update(range(a, b + 1))
        solved, report = {}, []
        self.report.append({"patch_sha256": sha256(path), "frames": report})
        previous = points = quad = None
        for index in range(start, end + 1):
            if index in hidden:
                report.append({"frame": index, "status": "occluded"})
                previous = None
                continue
            current = read(index)
            scale = np.float32([current.shape[1]-1, current.shape[0]-1])
            if index in anchors:
                quad = anchors[index] * scale
                points = self.features(current, quad)
                status = "keyframe"
            elif previous is None or points is None:
                report.append({"frame": index, "status": "manual_keyframe_required"})
                continue
            else:
                tracked, reason = track_points(previous, current, points)
                if tracked is None or np.count_nonzero(tracked[1]) < 6:
                    report.append({"frame": index, "status": reason or "low_confidence"})
                    previous = None
                    continue
                moved, good = tracked
                transform, inliers = cv2.findHomography(points[good].reshape(-1, 2), moved[good], cv2.RANSAC, 2.)
                if transform is None or inliers is None or inliers.mean() < .65:
                    report.append({"frame": index, "status": "unstable_plane"})
                    previous = None
                    continue
                projected = cv2.perspectiveTransform(quad[None, :, :], transform)[0]
                ratio = cv2.contourArea(projected, oriented=True) / max(1e-6, cv2.contourArea(quad))
                if not np.isfinite(projected).all() or not .65 <= ratio <= 1.55 or not cv2.isContourConvex(projected):
                    report.append({"frame": index, "status": "unstable_plane"})
                    previous = None
                    continue
                quad, points = projected, self.features(current, projected)
                status = "tracked"
            solved[index] = quad / scale
            report.append({"frame": index, "status": status, "quad": solved[index].tolist()})
            previous = current
        return image, solved, blur

    @staticmethod
    def features(gray, quad):
        mask = np.zeros_like(gray)
        # Follow texture slightly outside the mark as well as the brand pixels.
        center = quad.mean(axis=0)
        cv2.fillConvexPoly(mask, np.rint(center + (quad - center) * 1.35).astype("int32"), 255)
        return cv2.goodFeaturesToTrack(gray, 70, .012, 3, mask=mask, blockSize=3)

    def patches(self, index, size):
        factor = np.float32([size[0]-1, size[1]-1])
        return [(image, frames[index] * factor, frames.get(index - 1, frames[index]) * factor, blur)
                for image, frames, blur in self.tracks if index in frames]

    @staticmethod
    def apply(plate, reference, protection, patches, occlusion=None):
        plate, reference = plate.copy(), reference.copy()
        h, w = plate.shape[:2]
        mask = np.zeros((h, w), np.uint8) if protection is None else protection.copy()
        from .master import encode_light, linearize, srgb_to_linear
        high = plate.dtype == np.uint16
        limit = float(np.iinfo(plate.dtype).max)
        for image, quad, previous, blur in patches:
            moved = quad + (previous - quad) * blur
            both = np.vstack((quad, moved))
            left, top = np.maximum(np.floor(both.min(axis=0)).astype(int), 0)
            right, bottom = np.minimum(np.ceil(both.max(axis=0)).astype(int) + 1, (w, h))
            if right <= left or bottom <= top:
                continue
            roi = np.s_[top:bottom, left:right]
            ih, iw = image.shape[:2]
            maximum = float(np.iinfo(image.dtype).max)
            pixels = image.astype("float32") / maximum
            a = pixels[:, :, 3] if image.shape[2] == 4 else np.ones((ih, iw), np.float32)
            rgb = srgb_to_linear(pixels[:, :, :3]) if high else pixels[:, :, :3]
            prepared = np.dstack((rgb * a[:, :, None], a))
            size = (right-left, bottom-top)
            origin = np.float32([[0, 0], [iw-1, 0], [iw-1, ih-1], [0, ih-1]])
            samples = (quad,) if not blur else (quad, (quad + moved) / 2, moved)
            dst = np.zeros((size[1], size[0], 4), np.float32)
            for at in samples:
                transform = cv2.getPerspectiveTransform(origin, np.float32(at - [left, top]))
                dst += cv2.warpPerspective(prepared, transform, size) / len(samples)
            if occlusion is not None:
                blocked = occlusion[roi].astype("float32") / np.iinfo(occlusion.dtype).max
                dst *= (1 - blocked[:, :, None])
            coverage = dst[:, :, 3:]
            for target in (plate, reference):
                if high:
                    under = linearize(target[roi].astype("float32") / limit)
                    encoded = encode_light(under * (1 - coverage) + dst[:, :, :3])
                    target[roi] = np.rint(encoded * limit).astype(plate.dtype)
                else:
                    target[roi] = np.rint((target[roi] * (1 - coverage) + dst[:, :, :3] * limit)).astype(plate.dtype)
            mask[roi] = np.maximum(mask[roi], np.rint(coverage[:, :, 0] * 255).astype("uint8"))
        return plate, reference, mask
