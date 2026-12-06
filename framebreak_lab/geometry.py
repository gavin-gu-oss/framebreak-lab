"""Shared normalized geometry for preflight, frame coverage and rendering."""

import cv2
import numpy as np


def validate_keyframes(value):
    if not isinstance(value, list):
        raise ValueError("frame_keyframes 须为关键帧列表")
    from .products import normalized_coords

    result = []
    for item in value:
        if (not isinstance(item, dict) or set(item) - {"frame", "box", "ease"}
                or type(item.get("frame")) is not int or item["frame"] < 0
                or (result and item["frame"] <= result[-1]["frame"])):
            raise ValueError("画框关键帧从 0 编号，须按时间递增且不能重复")
        ease = item.get("ease", "linear")
        if ease not in ("linear", "smoothstep", "hold"):
            raise ValueError("画框缓动可选 linear、smoothstep 或 hold")
        result.append({"frame": item["frame"], "box": normalized_coords(item.get("box"), "画框", 4),
                       "ease": ease})
    return result


class FrameGeometry:
    def __init__(self, width, height, style, keyframes=()):
        self.width, self.height, self.style = width, height, style
        self.keys = keyframes
        self.base = {}
        self.last_transform = None
        self.analysis = {}

    def box_at(self, index):
        if not self.keys:
            return (0., 0., 1., 1.)
        left = self.keys[0]
        for right in self.keys[1:]:
            if index < right["frame"]:
                t = max(0., (index - left["frame"]) / (right["frame"] - left["frame"]))
                if left["ease"] == "hold":
                    t = 0.
                if left["ease"] == "smoothstep":
                    t = t * t * (3 - 2 * t)
                return tuple(a + (b - a) * t for a, b in zip(left["box"], right["box"]))
            left = right
        return tuple(left["box"])

    def at(self, index, size=None, *, surface=True):
        from .compositor import overlay_mask
        from .studio import frame_surface

        width, height = size or (self.width, self.height)
        key = (width, height)
        if key not in self.base:
            if self.style in ("studio", "phone"):
                self.base[key] = frame_surface(width, height, self.style)
            else:
                self.base[key] = (overlay_mask(width, height, self.style), None)
        mask, color = self.base[key]
        x0, y0, x1, y1 = self.box_at(index)
        if (x0, y0, x1, y1) == (0., 0., 1., 1.):
            return mask, color if surface else None
        cache_key = (key, x0, y0, x1, y1, surface)
        if self.last_transform is not None and self.last_transform[0] == cache_key:
            return self.last_transform[1]
        sx, sy = x1 - x0, y1 - y0
        transform = np.float32([[sx, 0, x0 * width + (sx - 1) / 2],
                                [0, sy, y0 * height + (sy - 1) / 2]])
        def warp(image):
            return cv2.warpAffine(image, transform, key, flags=cv2.INTER_LINEAR)

        if color is not None and surface:
            # Warp premultiplied color at the frame edge, then recover straight RGB.
            warped = warp(mask.astype("f") / 255)
            pixels = warp(color * (mask.astype("f") / 255)[:, :, None])
            np.divide(pixels, warped[:, :, None], out=pixels, where=warped[:, :, None] > 0)
            projected = np.rint(warped * 255).astype("uint8"), np.rint(pixels).astype("uint8")
        else:
            projected = warp(mask), None
        self.last_transform = cache_key, projected
        return projected

    def analysis_border(self, index, size):
        # Analyze the same raster as the compositor and release moving 4K rasters immediately.
        key = (size, self.box_at(index))
        if key not in self.analysis:
            mask, _ = self.at(index, surface=False)
            if len(self.analysis) == 16:
                self.analysis.pop(next(iter(self.analysis)))
            self.analysis[key] = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
        return self.analysis[key]
