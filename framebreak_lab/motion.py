"""Bounded optical flow with forward/backward and appearance checks."""

from collections import OrderedDict
from contextlib import contextmanager

import cv2
import numpy as np


@contextmanager
def grayscale_video(path, long_edge=960):
    cap = cv2.VideoCapture(str(path))
    cache = OrderedDict()
    position = 0

    def frame(index):
        nonlocal position
        if index in cache:
            cache.move_to_end(index)
            return cache[index]
        if position != index:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"无法读取第 {index} 帧")
        position = index + 1
        scale = min(1., long_edge / max(bgr.shape[:2]))
        w, h = (max(1, round(v * scale)) for v in bgr.shape[1::-1])
        gray = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        cache[index] = gray
        if len(cache) > 6:
            cache.popitem(last=False)
        return gray
    try:
        yield frame
    finally:
        cap.release()


def is_cut(a, b):
    a = cv2.resize(a, (48, 48), interpolation=cv2.INTER_AREA)
    b = cv2.resize(b, (48, 48), interpolation=cv2.INTER_AREA)
    return float(np.mean(cv2.absdiff(a, b))) > 42


def track_points(a, b, points):
    if is_cut(a, b):
        return None, "cut"
    points = np.float32(points).reshape(-1, 1, 2)
    following, ok, errors = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(19, 19), maxLevel=3)
    if following is None:
        return None, "low_confidence"
    reverse, back, _ = cv2.calcOpticalFlowPyrLK(b, a, following, None, winSize=(19, 19), maxLevel=3)
    if reverse is None:
        return None, "low_confidence"
    delta = np.linalg.norm(reverse.reshape(-1, 2) - points.reshape(-1, 2), axis=1)
    following = following.reshape(-1, 2)
    good = (ok.ravel().astype(bool) & back.ravel().astype(bool) & (delta < 1.6)
            & (errors.ravel() < 22) & np.isfinite(following).all(axis=1))
    return (following, good), None
