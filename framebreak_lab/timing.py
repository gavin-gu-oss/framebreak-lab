"""Resolve pop timing in mask space so an existing contact never fades on the frame."""

import math

import cv2
import numpy as np

from .annotations import read_mask


REFERENCE_PIXELS = 1080 * 1920
CONTACT_REFERENCE_PIXELS = 300


def measure_contacts(border, masks):
    """Scan cached alpha only, using a canvas-relative overlap threshold."""
    h, w = border.shape
    scale = min(1., 960 / max(h, w))
    size = (max(2, round(w * scale)), max(2, round(h * scale)))
    frame_mask = cv2.resize(border, size, interpolation=cv2.INTER_AREA) > 127
    threshold = max(1, math.ceil(CONTACT_REFERENCE_PIXELS * frame_mask.size / REFERENCE_PIXELS))
    return np.asarray([
        np.count_nonzero((cv2.resize(read_mask(path), size, interpolation=cv2.INTER_AREA) >= 128) & frame_mask)
        >= threshold for path in masks
    ], dtype=bool)


def guard_contact_weights(requested, contact, ramp_frames):
    """Finish entry before a selected contact and postpone retreat until it clears."""
    safe = requested.copy()
    edges = np.flatnonzero(np.diff(contact, prepend=False, append=False))
    runs = list(zip(edges[::2], edges[1::2]))  # end is exclusive
    for i, (start, end) in enumerate(runs):
        # A contact wholly outside the selected effect remains behind the frame.
        if not np.any(requested[start:end] > 0):
            continue
        safe[start:end] = 1.
        if requested[start] < 1:
            previous_end = runs[i - 1][1] if i else 0
            begin = max(previous_end, start - ramp_frames)
            preceding = np.arange(begin, start)
            safe[preceding] = np.maximum(safe[preceding], (preceding - start + ramp_frames + 1) / (ramp_frames + 1))
        if requested[end - 1] < 1:
            next_start = runs[i + 1][0] if i + 1 < len(runs) else len(safe)
            following = np.arange(end, min(next_start, end + ramp_frames))
            safe[following] = np.maximum(safe[following], 1 - (following - end + 1) / (ramp_frames + 1))
    return safe


def build_pop_schedule(shot, info, pop_at, contact):
    """Build the requested mode and run all three modes through the same guard."""
    mode = shot.get("pop_mode", "timed")
    fps = info["fps"]
    contact = np.asarray(contact, dtype=bool)
    frames = np.arange(len(contact))
    touched = np.flatnonzero(contact)
    first = int(touched[0]) if touched.size else None
    if mode == "frame-range":
        start, end = shot["start_frame"], shot["end_frame"]
        if not 0 <= start <= end < len(frames):
            raise ValueError("自定义出框帧区间超出源片")
        ramp = max(1, min(round(fps * .10), (end - start + 2) // 2))
        requested = np.clip(np.minimum((frames - start + 1) / ramp, (end - frames + 1) / ramp), 0, 1)
    elif mode == "timed":
        start = pop_at if pop_at is not None else info["duration"] * .45
        ramp = math.ceil(fps * .18)
        requested = np.clip((frames / fps - start) / .18, 0, 1)
    elif mode == "border-touch":
        ramp = math.ceil(fps * .12)
        requested = np.zeros(len(frames)) if first is None else np.clip((frames - first + 1) / max(1., fps * .12), 0, 1)
    else:
        raise ValueError("未知出框模式")
    if shot.get("open_with_pop") and contact.size and contact[0]:
        ends = np.flatnonzero(~contact)
        requested[:int(ends[0]) if ends.size else len(contact)] = 1.
    weights = guard_contact_weights(requested, contact, ramp)

    def partial(candidate):
        return int(np.count_nonzero(contact & (candidate > .02) & (candidate < .98)))

    report = {"enabled": True, "contact_reference_px": CONTACT_REFERENCE_PIXELS, "first_touch_frame": first,
              "adjusted_contact_frames": np.flatnonzero(contact & (weights != requested)).tolist(),
              "ghost_frames_before": partial(requested), "ghost_frames_after": partial(weights)}
    return weights, report


def analyze_shot(geometry, masks, shot, info, pop_at, read_alpha=None, *, cache=None, cache_key=None):
    """Use one alpha/geometry plan for the preflight and the final renderer."""
    size = (max(2, round(geometry.width * min(1., 960 / max(geometry.width, geometry.height)))),
            max(2, round(geometry.height * min(1., 960 / max(geometry.width, geometry.height)))))
    fractions = []
    pixels = size[0] * size[1]
    threshold = max(1, math.ceil(CONTACT_REFERENCE_PIXELS * pixels / REFERENCE_PIXELS))
    for index, path in enumerate(masks):
        key = cache_key(index, geometry.box_at(index)) if cache is not None else None
        if key in (cache or {}):
            fractions.append(cache[key])
            continue
        alpha = read_mask(path) if read_alpha is None else read_alpha(index)
        if alpha.dtype == np.uint16:
            alpha = ((alpha.astype("uint32") + 128) // 257).astype("uint8")
        silhouette = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA) >= 128
        border_image = geometry.analysis_border(index, size)
        border = border_image > 127
        if shot.get("outframe_anchor", True) and np.any(silhouette & border):
            from .outframe import visible_gate
            gate, _ = visible_gate(cv2.resize(alpha, size, interpolation=cv2.INTER_AREA),
                                   border_image, haze=False)
            silhouette &= gate > .5
        count = int(np.count_nonzero(silhouette & border))
        fractions.append(count)
        if cache is not None:
            if len(cache) >= 8192:
                cache.pop(next(iter(cache)))
            cache[key] = count
    contact = np.asarray(fractions) >= threshold
    weights, guard = build_pop_schedule(shot, info, pop_at, contact)
    visible = np.asarray(fractions) / pixels * weights
    peak = int(np.argmax(visible)) if np.any(visible > 0) else None
    edges = np.flatnonzero(np.diff(contact, prepend=False, append=False))
    runs = [[int(a), int(b - 1)] for a, b in zip(edges[::2], edges[1::2])]
    active = contact & (weights >= .995)
    edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
    holds = [[int(a), int(b - 1)] for a, b in zip(edges[::2], edges[1::2])]
    if not runs:
        reason = "no_contact"
    elif peak is None:
        reason = "outside_pop_window"
    elif runs[0][0] == 0:
        reason = "first_frame_contact"
    elif len(runs) > 1:
        reason = "multiple_contacts"
    else:
        reason = "brief_contact" if (runs[0][1] - runs[0][0] + 1) / info["fps"] < .2 else "continuous_contact"
    return weights, guard, {"analysis_size": size, "contact_reason": reason,
            "first_touch_frame": guard["first_touch_frame"], "peak_frame": peak,
            "peak_area_fraction": round(float(visible[peak]), 7) if peak is not None else 0.,
            "contact_ranges": runs, "visible_contact_ranges": holds,
            "longest_hold_seconds": round(max((b - a + 1 for a, b in holds), default=0) / info["fps"], 4),
            "contact_area_curve": [round(n / pixels, 7) for n in fractions],
            "visible_area_curve": np.round(visible, 7).tolist()}
