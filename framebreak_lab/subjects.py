"""Explicit first-frame selection and motion-aware matte stabilization."""

import cv2
import numpy as np

from .products import pixel_box


def select_subject(alpha, box=None, point=None, reference=None):
    """Keep the selected component and its soft boundary without filling holes."""
    if box is None and point is None and reference is None:
        return alpha
    h, w = alpha.shape
    if box is not None:
        x0, y0, x1, y1 = pixel_box(box, w, h)
        bounded = np.zeros_like(alpha)
        bounded[y0:y1, x0:x1] = alpha[y0:y1, x0:x1]
        alpha = bounded
        if point is None:
            return alpha
    count, labels = cv2.connectedComponents((alpha >= .5).astype("uint8"), connectivity=8)
    if point is not None:
        x, y = point
        selected = labels[min(h - 1, int(y * h)), min(w - 1, int(x * w))]
        if selected == 0:
            raise ValueError("主体点未落在预测前景内，请调整点位或指定人工首帧蒙版")
        keep = labels == selected
    else:
        # Keep every component with credible overlap so disconnected product parts can survive.
        votes = np.bincount(labels.ravel(), weights=(reference >= .5).ravel(), minlength=count)
        areas = np.bincount(labels.ravel(), minlength=count)
        allowed = (votes >= np.maximum(4, areas * .12))
        allowed[0] = False
        if not np.any(allowed):
            return np.zeros_like(alpha)
        keep = allowed[labels]
    support = cv2.dilate(keep.astype("uint8"), np.ones((5, 5), "uint8")) > 0
    return np.where(support & (keep | (alpha < .5)), alpha, 0)


class TemporalMatte:
    """Align previous alpha using backward DIS flow, then blend reliable soft edges."""

    def __init__(self):
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.gray = self.alpha = None

    def align(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if self.gray is None:
            return gray, None, None
        h, w = gray.shape
        scale = min(1, 480 / max(h, w))
        size = (max(16, round(w * scale)), max(16, round(h * scale)))
        flow = self.flow.calc(cv2.resize(gray, size), cv2.resize(self.gray, size), None)
        flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR)
        flow *= (w / size[0], h / size[1])
        y, x = np.indices((h, w), dtype=np.float32)
        maps = (x + flow[:, :, 0], y + flow[:, :, 1])
        prev_alpha = cv2.remap(self.alpha, *maps, cv2.INTER_LINEAR)
        prev_gray = cv2.remap(self.gray, *maps, cv2.INTER_LINEAR)
        return gray, prev_alpha, cv2.absdiff(gray, prev_gray) <= 18

    def commit(self, gray, alpha, previous, reliable):
        if previous is not None:
            edge = (alpha > .04) & (alpha < .96)
            # Strong disagreement can be a real disocclusion or thin feature entering the shot.
            mix = reliable & edge & (np.abs(alpha - previous) < .33)
            alpha[mix] = alpha[mix] * .72 + previous[mix] * .28
        self.gray, self.alpha = gray, alpha
        return alpha
