"""Viewer-visible out-of-frame matte rules, scaled to any canvas orientation.

The gate changes the matte only over the frame. Analysis is bounded to a
960-pixel longest side so 4K delivery does not need a full-size label map.
"""

import cv2
import numpy as np


def visible_gate(alpha, border, *, anchor=True, haze=True):
    """Return a float gate in [0, 1] and counts in reference 1080-wide pixels.

    A component must be attached to an opaque part in the window. Small gaps
    (24 reference pixels) preserve fine details. Haze far from the opaque core
    fades only over the frame. The same calculation is used in preflight and
    the final composite, with the current frame's actual border geometry.
    """
    h, w = alpha.shape
    if border.shape != (h, w):
        raise ValueError("画框与蒙版尺寸不一致")
    if not anchor and not haze:
        return None, {"removed_px": 0, "haze_reduced_px": 0}
    scale = min(1., 960. / max(h, w))
    size = (max(2, round(w * scale)), max(2, round(h * scale)))
    a = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    a /= float(np.iinfo(alpha.dtype).max)
    region = cv2.resize(border, size, interpolation=cv2.INTER_AREA) > 127
    k = size[0] / 1080.
    gate = np.ones(a.shape, np.float32)
    if anchor and np.any(a > .3):
        radius = max(1, round(24 * k))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        connected = cv2.dilate((a > .3).astype(np.uint8), kernel)
        count, labels = cv2.connectedComponents(connected, connectivity=8)
        window_core = (~region) & (a > .5)
        anchors = np.bincount(labels[window_core], minlength=count) >= max(1, round(1500 * k * k))
        anchors[0] = False
        gate[region] = anchors[labels[region]].astype(np.float32)
    if haze and np.count_nonzero(a >= .85) >= max(1, round(800 * k * k)):
        dist = cv2.distanceTransform((a < .85).astype(np.uint8), cv2.DIST_L2, 5)
        fade = np.clip((72 * k - dist) / max(1., 36 * k), 0., 1.)
        faint = region & (a < .6)
        gate[faint] *= fade[faint]
    before = region & (a > .5)
    stats = {"removed_px": round(float(np.count_nonzero(before & (a * gate <= .5))) / (k * k)),
             "haze_reduced_px": round(float(np.sum(a * (1 - gate) * region)) / (k * k))}
    # Keep the full-resolution mask pristine in the open window. Nearest
    # interpolation also prevents a half-transparent strip at the frame seam.
    if size != (w, h):
        gate = cv2.resize(gate, (w, h), interpolation=cv2.INTER_NEAREST)
        gate[border <= 127] = 1.
    return gate, stats


def border_median(previous, current, following, border):
    """Three-frame median confined to the border; original precision survives."""
    if not (previous.shape == current.shape == following.shape == border.shape):
        raise ValueError("相邻蒙版与画框尺寸不一致")
    med = np.maximum(np.minimum(previous, following),
                     np.minimum(np.maximum(previous, following), current))
    out = current.copy()
    out[border > 127] = med[border > 127]
    return out


def repair_creates_pop_flicker(before_px, candidate_px, previous_px, following_px, *, ratio=.6, minimum=300):
    """Reject a propagated correction that introduces a new single-frame blink.

    A direct user edit is never rolled back by this rule. Units are 1080-wide
    reference pixels; neighbouring unedited mattes provide a stable baseline.
    """
    low, high = min(previous_px, following_px), max(previous_px, following_px)

    def blinks(value):
        return ((low >= minimum and value < ratio * low)
                or (value >= minimum and value * ratio > high and value - high >= minimum))

    return blinks(candidate_px) and not blinks(before_px)
