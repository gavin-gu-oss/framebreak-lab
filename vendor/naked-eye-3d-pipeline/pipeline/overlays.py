"""
Plan B v4.7.0 3-Layer RGBA Overlay & Localized Pop-Out Compositing Engine (A / F1 / F2 only).

Layer math:
  M = (1 - Fa) * B + Fa * O'
  R = (1 - eff_a) * M + eff_a * F
  where Fa == 0 (open window): R == B bit-identically (zero background degradation).
v4.7.0 adds localized pop_region support ('all' | 'top_only' | 'bottom_only') for Mode D partial pop-out.
"""
import cv2
import numpy as np

from .config import PIPELINE_VERSION, TARGET_H, TARGET_W, VALID_POP_REGIONS, VALID_TECHS

F1_SCREEN = (92, 152, 988, 1768, 72)
F2_WINDOW = (118, 210, 962, 1710)


def _fill_rounded_rect(m, xa, ya, xb, yb, rad, color=255, line_type=cv2.LINE_8):
    cv2.rectangle(m, (xa + rad, ya), (xb - rad, yb), color, -1)
    cv2.rectangle(m, (xa, ya + rad), (xb, yb - rad), color, -1)
    for cx, cy in [(xa + rad, ya + rad), (xb - rad, ya + rad), (xa + rad, yb - rad), (xb - rad, yb - rad)]:
        cv2.circle(m, (cx, cy), rad, color, -1, lineType=line_type)


def _aa_rounded_mask(xa, ya, xb, yb, rad, ss=4):
    """Anti-aliased rounded-rectangle coverage (supersampled), float32 0..1."""
    m = np.zeros((TARGET_H * ss, TARGET_W * ss), dtype=np.uint8)
    _fill_rounded_rect(m, xa * ss, ya * ss, xb * ss + ss - 1, yb * ss + ss - 1, rad * ss)
    return cv2.resize(m, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def build_pop_region_mask(pop_region="all", target_h=TARGET_H, target_w=TARGET_W, feather_px=24):
    """
    v4.7.0 Mode D localized pop-out spatial mask (float32 HxW in [0, 1]):
      - 'all':         full frame (1.0 everywhere)
      - 'top_only':    upper half pops out over top border (e.g. ears/head), lower half stays behind bottom bar
      - 'bottom_only': lower half pops out over bottom border (e.g. paws), upper half stays behind top bar
    """
    reg = str(pop_region or "all").strip().lower()
    if reg not in VALID_POP_REGIONS:
        raise ValueError(f"Unsupported pop_region '{reg}' (valid: {VALID_POP_REGIONS})")
    if reg == "all":
        return None
    mid = target_h // 2
    y = np.arange(target_h, dtype=np.float32)
    half_f = max(1.0, float(feather_px))
    if reg == "top_only":
        ramp = np.clip((mid + half_f - y) / (2.0 * half_f), 0.0, 1.0)
    else:  # bottom_only
        ramp = np.clip((y - (mid - half_f)) / (2.0 * half_f), 0.0, 1.0)
    return np.repeat(ramp[:, None], target_w, axis=1).astype(np.float32)


def build_static_overlay(tech, window_rgba=None):
    """Returns dict {O: float32 HxWx3 colour, Fa: float32 HxW opacity, dynamic: False} for A / F1 / F2."""
    H, W = TARGET_H, TARGET_W
    O = np.zeros((H, W, 3), dtype=np.float32)
    Fa = np.zeros((H, W), dtype=np.float32)
    if tech == "A":
        Fa[:419, :] = 1.0
        Fa[1501:, :] = 1.0
    elif tech == "F1":
        x1, y1, x2, y2, r = F1_SCREEN
        screen = _aa_rounded_mask(x1, y1, x2, y2, r)
        outer = _aa_rounded_mask(x1 - 14, y1 - 14, x2 + 14, y2 + 14, r + 10)
        base = np.array([34, 32, 30], dtype=np.float32)
        ring = np.array([14, 14, 15], dtype=np.float32)
        O[:] = base * (1 - outer[:, :, None]) + ring * outer[:, :, None]
        Fa = 1.0 - screen
    elif tech == "F2":
        x1, y1, x2, y2 = F2_WINDOW
        dim = np.full((H, W), 0.15, dtype=np.float32)
        dim[y1:y2, x1:x2] = 0.0
        br = np.zeros((H, W), dtype=np.uint8)
        L, t = 72, 4
        for (cx, cy, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
            cv2.line(br, (cx, cy), (cx + dx * L, cy), 255, t, cv2.LINE_AA)
            cv2.line(br, (cx, cy), (cx, cy + dy * L), 255, t, cv2.LINE_AA)
        ab = br.astype(np.float32) / 255.0
        Fa = ab + dim * (1.0 - ab)
        O = (255.0 * ab / np.maximum(Fa, 1e-6))[:, :, None].repeat(3, axis=2)
    else:
        raise ValueError(f"Unsupported tech '{tech}' in v{PIPELINE_VERSION} (valid: {VALID_TECHS})")
    return {"O": O, "Fa": Fa, "dynamic": False}


def overlay_for_frame(tech, frame_bgr, overlay):
    return overlay["O"], overlay["Fa"]


def make_phone_bezel_overlay(frame_bgr, bg_bgr=(34, 32, 30)):
    ov = build_static_overlay("F1")
    fa = ov["Fa"][:, :, None]
    return np.clip(frame_bgr.astype(np.float32) * (1 - fa) + ov["O"] * fa + 0.5, 0, 255).astype(np.uint8)


def make_viewfinder_overlay(frame_bgr):
    ov = build_static_overlay("F2")
    fa = ov["Fa"][:, :, None]
    return np.clip(frame_bgr.astype(np.float32) * (1 - fa) + ov["O"] * fa + 0.5, 0, 255).astype(np.uint8)


def get_frame_border_mask(tech, window_rgba=None):
    """Boolean mask of virtual frame / border pixels (pop-out is measured only here)."""
    mask = np.zeros((TARGET_H, TARGET_W), dtype=bool)
    if tech == "A":
        mask[:419, :] = True
        mask[1501:, :] = True
        return mask
    if tech == "F1":
        x1, y1, x2, y2, r = F1_SCREEN
        inner = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
        _fill_rounded_rect(inner, x1, y1, x2, y2, r)
        return inner == 0
    if tech == "F2":
        x1, y1, x2, y2 = F2_WINDOW
        mask[:, :] = True
        mask[y1:y2, x1:x2] = False
        return mask
    raise ValueError(f"Unsupported tech '{tech}' in v{PIPELINE_VERSION} (valid: {VALID_TECHS})")


def _blur_fusion_step(image, F, B, alpha, r):
    a3 = alpha[:, :, None]
    blurred_alpha = cv2.blur(alpha, (r, r))[:, :, None]
    blurred_F = cv2.blur(F * a3, (r, r)) / (blurred_alpha + 1e-5)
    blurred_B = cv2.blur(B * (1.0 - a3), (r, r)) / ((1.0 - blurred_alpha) + 1e-5)
    F = blurred_F + a3 * (image - a3 * blurred_F - (1.0 - a3) * blurred_B)
    return np.clip(F, 0.0, 1.0), blurred_B


def estimate_foreground(image_bgr_u8, alpha):
    """Forte & Pitie (2021) approximate fast foreground colour estimation (two-pass blur fusion). Float 0..255."""
    img = image_bgr_u8.astype(np.float32) / 255.0
    a = alpha.astype(np.float32)
    F, B = _blur_fusion_step(img, img, img, a, 90)
    F, _ = _blur_fusion_step(img, F, B, a, 6)
    return F * 255.0


def _to_linear(x):
    x = np.clip(x / 255.0, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055) * 255.0


def composite_depth_3d(frame_bgr, alpha_f32, depth_f32, tech, z_thresh, window_rgba=None, border_mask=None,
                       obj_pop_weight=None, decontaminate=True, overlay=None, linear=False,
                       return_overlap_px=False, pop_region_mask=None):
    """
    3-layer RGBA compositing with optional localized pop_region_mask (Mode D).
    Returns (out_bgr, border_overlap_ratio, eff_a[, overlap_px]).
    """
    assert frame_bgr.shape == (TARGET_H, TARGET_W, 3), f"Unexpected frame shape: {frame_bgr.shape}"
    if tech not in VALID_TECHS:
        raise ValueError(f"Unsupported tech '{tech}' in v{PIPELINE_VERSION} (valid: {VALID_TECHS})")
    if alpha_f32.shape != (TARGET_H, TARGET_W):
        alpha_f32 = cv2.resize(alpha_f32.astype(np.float32), (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
    if overlay is None:
        overlay = build_static_overlay(tech)
    O, Fa = overlay_for_frame(tech, frame_bgr, overlay)

    if obj_pop_weight is not None:
        eff_a = np.clip(alpha_f32 * float(obj_pop_weight), 0.0, 1.0).astype(np.float32)
    else:
        depth_1080 = cv2.resize(depth_f32, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
        eff_a = np.clip(alpha_f32 * np.clip((depth_1080 - (z_thresh - 0.04)) / 0.08, 0.0, 1.0), 0.0, 1.0).astype(np.float32)

    if pop_region_mask is not None:
        eff_a = np.clip(eff_a * pop_region_mask, 0.0, 1.0).astype(np.float32)

    if border_mask is None:
        border_mask = get_frame_border_mask(tech)
    overlap_px = int(np.sum((eff_a > 0.5) & border_mask))
    border_px = int(border_mask.sum())
    border_overlap_ratio = overlap_px / float(border_px) if border_px else 0.0

    region = Fa > 1e-3
    scene = frame_bgr.astype(np.float32)
    pop_drive = min(1.0, border_overlap_ratio * 5.0)
    if tech != "A" and np.any(eff_a > 0.002):
        M = np.float32([[1, 0, 6 + 10 * pop_drive], [0, 1, 8 + 14 * pop_drive]])
        sigma = 9.0 + 5.0 * pop_drive
        sh = cv2.GaussianBlur(cv2.warpAffine(eff_a, M, (TARGET_W, TARGET_H)), (0, 0), sigma)
        O = O * (1.0 - np.clip(sh * 0.34, 0.0, 0.45))[:, :, None]

    fg = scene
    hit = (eff_a > 0.002) & region
    if decontaminate and np.any(hit):
        fg = scene.copy()
        ys, xs = np.where(hit)
        pad = 120
        y0, y1 = max(0, ys.min() - pad), min(TARGET_H, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(TARGET_W, xs.max() + pad + 1)
        fg[y0:y1, x0:x1] = estimate_foreground(frame_bgr[y0:y1, x0:x1], alpha_f32[y0:y1, x0:x1])

    fa3, ea3 = Fa[:, :, None], eff_a[:, :, None]
    if linear:
        s_l, o_l, f_l = _to_linear(scene), _to_linear(O), _to_linear(fg)
        mixed = _to_srgb(f_l * ea3 + (1.0 - ea3) * (s_l * (1.0 - fa3) + o_l * fa3))
    else:
        mixed = fg * ea3 + (1.0 - ea3) * (scene * (1.0 - fa3) + O * fa3)
    out = np.where(region[:, :, None], mixed, scene)
    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    if return_overlap_px:
        return out, border_overlap_ratio, eff_a, overlap_px
    return out, border_overlap_ratio, eff_a
