"""
Plan B v4.7.6 Full-Frame 100% QC Engine:
  - Optical-Flow Motion-Compensated Temporal Audit:
      * GPU: torchvision native `raft_small` (FP32, 0 extra pip dependencies!)
      * CPU fallback (e.g. offline tests / CPU --patch-frames): OpenCV DISOpticalFlow
      * On-demand forward-backward flow consistency & scene-cut detection to prevent false alarms on fast
        cat motion, occlusions, or subject entry/exit without doubling normal-frame compute!
      * Flow-guided alpha interpolation for contiguous anomaly span motion compensation.
  - 12-Dimension Interpretable Quality Scorecard (S / A / B / C / D + non-blocking Veto flags)
  - 4 explicit coverage metrics (decode / programmatic QC / independent BiRefNet / human-or-VLM review)
  - 100% All-Frame Numbered Review Contact Sheets (#000..#N-1) & Full-Res Suspect Triptychs
"""
import os

import cv2
import numpy as np

from .config import (
    DEFAULT_DIMENSION_WEIGHTS,
    DEFAULT_GRADE_THRESHOLDS,
    DEFAULT_VETO_THRESHOLDS,
    TARGET_H,
    TARGET_W,
)

FRAME_QC_THRESHOLDS = {
    "min_alpha_iou": 0.88,
    "max_fg_area_jump": 0.18,
    "max_border_semi_alpha_ratio": 0.35,
    "min_border_active_px": 400,
    "max_floating_blob_px": 120,
    "max_pop_drop_ratio": 0.35,
    "min_pop_prev_px": 3000,
    "max_flow_warp_mae": 0.12,
    "min_birefnet_recall": 0.80,
    "max_birefnet_fp_ratio": 0.22,
}

REVIEW_SHEET_COLS = 8
REVIEW_SHEET_ROWS = 5
REVIEW_THUMB_W = 216
REVIEW_THUMB_H = 384
MAX_SUSPECT_TRIPTYCHS = 30
FLOW_W, FLOW_H = 272, 480  # divisible by 8 for torchvision raft_small


class OpticalFlowEngine:
    """
    Zero-extra-dependency optical flow engine:
      - Uses torchvision native `raft_small` (FP32) on CUDA GPU when prefer_raft=True & CUDA available
      - Cleanly uses OpenCV DISOpticalFlow on CPU (fast, deterministic, 100% offline testable)
    """

    def __init__(self, prefer_raft=True):
        self.prefer_raft = bool(prefer_raft)
        self.backend = "uninitialized"
        self.weights_info = None
        self._raft = None
        self._device = None
        self._dis = None

    def _init(self):
        if self.backend != "uninitialized":
            return
        if self.prefer_raft:
            try:
                import torch
                if torch.cuda.is_available():
                    import torchvision
                    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
                    self._device = torch.device("cuda")
                    # Keep raft_small in native FP32: torchvision RAFT constructs FP32 sampling grids internally,
                    # so .half() triggers cuDNN grid_sample dtype mismatch (Half vs Float) on CUDA GPUs.
                    self._raft = raft_small(weights=Raft_Small_Weights.DEFAULT, progress=False).to(self._device).eval()
                    self.backend = "torchvision_raft_small_fp32"
                    self.weights_info = f"Raft_Small_Weights.DEFAULT(torchvision={getattr(torchvision, '__version__', 'unknown')})"
                    print(f"[PROOF][FLOW] Loaded torchvision native raft_small FP32 ({self.weights_info}).", flush=True)
                    return
            except Exception as e:
                print(f"[WARN][FLOW] torchvision raft_small unavailable ({e}); using OpenCV DISOpticalFlow.", flush=True)
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.backend = "opencv_dis_cpu"
        self.weights_info = f"opencv_dis_fast(cv2={cv2.__version__})"

    def compute_flow(self, prev_bgr, cur_bgr):
        """Returns dense optical flow (FLOW_H, FLOW_W, 2) float32 mapping prev -> cur."""
        self._init()
        p_sm = cv2.resize(prev_bgr, (FLOW_W, FLOW_H), interpolation=cv2.INTER_AREA)
        c_sm = cv2.resize(cur_bgr, (FLOW_W, FLOW_H), interpolation=cv2.INTER_AREA)
        if self._raft is not None:
            import torch
            p_rgb = cv2.cvtColor(p_sm, cv2.COLOR_BGR2RGB)
            c_rgb = cv2.cvtColor(c_sm, cv2.COLOR_BGR2RGB)
            t1 = (torch.from_numpy(p_rgb).permute(2, 0, 1).unsqueeze(0).to(self._device).float() / 127.5) - 1.0
            t2 = (torch.from_numpy(c_rgb).permute(2, 0, 1).unsqueeze(0).to(self._device).float() / 127.5) - 1.0
            with torch.no_grad():
                flow = self._raft(t1, t2)[-1][0].permute(1, 2, 0).float().cpu().numpy()
            return flow
        g1 = cv2.cvtColor(p_sm, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(c_sm, cv2.COLOR_BGR2GRAY)
        return self._dis.calc(g1, g2, None).astype(np.float32)

    @staticmethod
    def _is_scene_cut(prev_bgr, cur_bgr):
        p_g = cv2.cvtColor(cv2.resize(prev_bgr, (136, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        c_g = cv2.cvtColor(cv2.resize(cur_bgr, (136, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        mad = float(np.mean(np.abs(p_g.astype(np.float32) - c_g.astype(np.float32))))
        h1 = cv2.calcHist([p_g], [0], None, [32], [0, 256])
        h2 = cv2.calcHist([c_g], [0], None, [32], [0, 256])
        corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
        return (mad > 55.0 and corr < 0.55) or corr < 0.35

    def warp_alpha_error_detailed(self, prev_bgr, cur_bgr, prev_alpha_f32, cur_alpha_f32, fb_check_threshold=0.08):
        """
        v4.7.5 Motion-compensated temporal alpha consistency with on-demand forward-backward occlusion &
        scene-cut detection:
          - Normal frames compute only 1 backward flow (0 extra cost).
          - Suspect frames (raw_mae >= fb_check_threshold) trigger on-demand forward flow to exclude
            occlusions / subject entry-exit regions before flagging flicker.
        Returns dict: {mae, raw_mae, flow_reliable, reliable_ratio, scene_cut}.
        """
        if self._is_scene_cut(prev_bgr, cur_bgr):
            return {"mae": 0.0, "raw_mae": 0.0, "flow_reliable": False, "reliable_ratio": 0.0, "scene_cut": True}

        flow_bwd = self.compute_flow(cur_bgr, prev_bgr)
        pa = cv2.resize(prev_alpha_f32, (FLOW_W, FLOW_H), interpolation=cv2.INTER_AREA)
        ca = cv2.resize(cur_alpha_f32, (FLOW_W, FLOW_H), interpolation=cv2.INTER_AREA)
        grid_x, grid_y = np.meshgrid(np.arange(FLOW_W, dtype=np.float32), np.arange(FLOW_H, dtype=np.float32))
        map_x = (grid_x + flow_bwd[:, :, 0]).astype(np.float32)
        map_y = (grid_y + flow_bwd[:, :, 1]).astype(np.float32)
        warped = cv2.remap(pa, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        active = (ca > 0.05) | (warped > 0.05)
        if not active.any():
            return {"mae": 0.0, "raw_mae": 0.0, "flow_reliable": True, "reliable_ratio": 1.0, "scene_cut": False}

        diff = np.abs(ca - warped)
        raw_mae = float(np.mean(diff[active]))
        if raw_mae < fb_check_threshold:
            return {"mae": raw_mae, "raw_mae": raw_mae, "flow_reliable": True, "reliable_ratio": 1.0, "scene_cut": False}

        # On-demand forward-backward consistency check for suspect frames only
        flow_fwd = self.compute_flow(prev_bgr, cur_bgr)
        fwd_x = cv2.remap(flow_fwd[:, :, 0], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fwd_y = cv2.remap(flow_fwd[:, :, 1], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fb_err = np.hypot(flow_bwd[:, :, 0] + fwd_x, flow_bwd[:, :, 1] + fwd_y)
        in_bounds = (map_x >= 1.0) & (map_x <= FLOW_W - 2.0) & (map_y >= 1.0) & (map_y <= FLOW_H - 2.0)
        consistent = (fb_err <= 3.5) & in_bounds
        rel_active = active & consistent
        rel_ratio = float(rel_active.sum()) / float(max(1, active.sum()))
        if rel_ratio < 0.35:
            return {"mae": raw_mae, "raw_mae": raw_mae, "flow_reliable": False,
                    "reliable_ratio": round(rel_ratio, 4), "scene_cut": False}
        rel_mae = float(np.mean(diff[rel_active]))
        return {"mae": rel_mae, "raw_mae": raw_mae, "flow_reliable": True,
                "reliable_ratio": round(rel_ratio, 4), "scene_cut": False}

    def warp_alpha_error(self, prev_bgr, cur_bgr, prev_alpha_f32, cur_alpha_f32):
        """Backward-compatible scalar wrapper returning motion-compensated MAE."""
        return float(self.warp_alpha_error_detailed(prev_bgr, cur_bgr, prev_alpha_f32, cur_alpha_f32)["mae"])

    def flow_guided_interpolate(self, prev_bgr, cur_bgr, next_bgr, prev_alpha_f32, next_alpha_f32, weight=0.5):
        """
        Motion-compensated alpha interpolation for contiguous anomaly spans:
        Warps prev_alpha -> cur via backward flow(cur->prev) and next_alpha -> cur via flow(cur->next),
        then blends at `weight` in [0, 1] (0=prev, 1=next).
        """
        w = float(np.clip(weight, 0.0, 1.0))
        h, w_img = prev_alpha_f32.shape[:2]
        sx, sy = w_img / float(FLOW_W), h / float(FLOW_H)
        gx, gy = np.meshgrid(np.arange(w_img, dtype=np.float32), np.arange(h, dtype=np.float32))

        def _warp_from(ref_bgr, ref_alpha):
            fl = self.compute_flow(cur_bgr, ref_bgr)
            dx = cv2.resize(fl[:, :, 0], (w_img, h), interpolation=cv2.INTER_LINEAR) * sx
            dy = cv2.resize(fl[:, :, 1], (w_img, h), interpolation=cv2.INTER_LINEAR) * sy
            return cv2.remap(ref_alpha.astype(np.float32), (gx + dx).astype(np.float32),
                             (gy + dy).astype(np.float32), interpolation=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)

        wp = _warp_from(prev_bgr, prev_alpha_f32)
        wn = _warp_from(next_bgr, next_alpha_f32)
        return np.clip(wp * (1.0 - w) + wn * w, 0.0, 1.0).astype(np.float32)

    def close(self):
        if self._raft is not None:
            del self._raft
            self._raft = None
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


def analyze_frame_qc(idx, fps, alpha_f32, prev_alpha_f32, eff_a, border_mask, ov_px, prev_ov_px, obj_pop_w,
                     raw_bgr=None, comp_bgr=None, flow_warp_mae=None, birefnet_metrics=None,
                     open_window_mask=None, flow_reliable=True, scene_cut=False):
    """Compute comprehensive deterministic per-frame QC metrics for frame `idx` (0..N-1)."""
    cur_bin = alpha_f32 > 0.5
    fg_area = int(cur_bin.sum())
    iou_prev = 1.0
    area_jump = 0.0
    if prev_alpha_f32 is not None:
        prev_bin = prev_alpha_f32 > 0.5
        prev_area = int(prev_bin.sum())
        if fg_area >= 500 or prev_area >= 500:
            inter = int((cur_bin & prev_bin).sum())
            union = int((cur_bin | prev_bin).sum())
            iou_prev = inter / float(max(1, union))
        if prev_area >= 500:
            area_jump = abs(fg_area - prev_area) / float(prev_area)

    border_active = border_mask & (eff_a > 0.05)
    border_active_px = int(border_active.sum())
    if border_active_px >= 200:
        semi = border_mask & (eff_a > 0.15) & (eff_a < 0.85)
        border_semi_ratio = float(semi.sum()) / float(border_active_px)
    else:
        border_semi_ratio = 0.0

    floating_blob_px = 0
    border_fg = (border_mask & (eff_a > 0.30)).astype(np.uint8)
    if border_fg.any():
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(border_fg, connectivity=8)
        if n_cc > 1:
            cc_areas = stats[1:, cv2.CC_STAT_AREA]
            floating_blob_px = int(cc_areas[cc_areas < 400].sum())

    pop_drop = 0.0
    if obj_pop_w > 0.9 and prev_ov_px is not None and prev_ov_px >= FRAME_QC_THRESHOLDS["min_pop_prev_px"]:
        pop_drop = max(0.0, (prev_ov_px - ov_px) / float(prev_ov_px))

    open_window_mae = 0.0
    if raw_bgr is not None and comp_bgr is not None and open_window_mask is not None and open_window_mask.any():
        open_window_mae = float(np.mean(np.abs(comp_bgr[open_window_mask].astype(np.float32) -
                                               raw_bgr[open_window_mask].astype(np.float32))))

    sharpness_var = 120.0
    if comp_bgr is not None:
        sm = cv2.cvtColor(cv2.resize(comp_bgr, (270, 480), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        sharpness_var = float(cv2.Laplacian(sm, cv2.CV_64F).var())

    edge_band = (alpha_f32 > 0.05) & (alpha_f32 < 0.95)
    soft_edge_px = int(edge_band.sum())

    rec = {
        "frame": int(idx),
        "time_sec": round(idx / float(fps), 3),
        "fg_area_px": fg_area,
        "alpha_iou_prev": round(float(iou_prev), 4),
        "fg_area_jump": round(float(area_jump), 4),
        "flow_warp_mae": round(float(flow_warp_mae), 4) if flow_warp_mae is not None else None,
        "flow_reliable": bool(flow_reliable),
        "scene_cut": bool(scene_cut),
        "border_active_px": border_active_px,
        "border_semi_alpha_ratio": round(float(border_semi_ratio), 4),
        "floating_blob_px": floating_blob_px,
        "pop_overlap_px": int(ov_px),
        "pop_drop_ratio": round(float(pop_drop), 4),
        "pop_weight": round(float(obj_pop_w), 4),
        "open_window_mae": round(float(open_window_mae), 4),
        "sharpness_var": round(float(sharpness_var), 2),
        "soft_edge_px": soft_edge_px,
    }
    if birefnet_metrics:
        rec.update(birefnet_metrics)
    return rec


def _flow_confirms_smooth_motion(rec, max_flow_mae):
    """True when reliable optical flow confirms smooth motion despite fast-motion raw IoU displacement."""
    f_mae = rec.get("flow_warp_mae")
    if f_mae is None or not rec.get("flow_reliable", True):
        return False
    return float(f_mae) <= float(max_flow_mae) * 0.65


def score_frame_12d(rec, profile=None):
    """
    v4.7.5 12-dimension interpretable scorecard (0.0-10.0) + non-blocking severity Veto flags.
    Visual grades & vetoes guide repair priority and human review — they NEVER block final MP4 delivery.
    When reliable optical flow is available, motion-compensated `flow_warp_mae` is the primary temporal
    signal so fast cat movement is NOT misclassified as matting flicker.
    """
    weights = (profile or {}).get("dimension_weights") or DEFAULT_DIMENSION_WEIGHTS
    g_th = (profile or {}).get("grade_thresholds") or DEFAULT_GRADE_THRESHOLDS
    v_th = (profile or {}).get("veto_thresholds") or DEFAULT_VETO_THRESHOLDS

    def _clip10(x):
        return round(float(np.clip(x, 0.0, 10.0)), 2)

    b_rec = rec.get("birefnet_recall")
    b_up = rec.get("birefnet_upper_recall")
    b_fp = rec.get("birefnet_fp_ratio")
    b_iou = rec.get("birefnet_core_iou")

    # 1. subject_completeness (15%)
    if b_rec is not None:
        comp_base = 0.6 * b_rec + 0.4 * (b_up if b_up is not None else b_rec)
        d_completeness = _clip10(10.0 * min(1.0, comp_base / 0.94))
    else:
        d_completeness = _clip10(9.2 if rec["fg_area_px"] >= 500 else 5.0)

    # 2. background_false_positive (10%)
    fp_pen = (b_fp * 18.0) if b_fp is not None else 0.0
    blob_pen = min(4.0, rec["floating_blob_px"] / 150.0)
    d_bg_fp = _clip10(10.0 - fp_pen - blob_pen)

    # 3. subject_miss (10%)
    miss_pen = max(0.0, (0.95 - b_rec) * 20.0) if b_rec is not None else 0.0
    jump_pen = 0.0 if rec.get("scene_cut") else max(0.0, (rec["fg_area_jump"] - 0.08) * 15.0)
    d_miss = _clip10(10.0 - miss_pen - jump_pen)

    # 4. edge_precision (10%)
    ghost_pen = max(0.0, (rec["border_semi_alpha_ratio"] - 0.15) * 14.0) if rec["border_active_px"] >= 200 else 0.0
    d_edge = _clip10(10.0 - ghost_pen)

    # 5. fur_detail (10%)
    d_fur = _clip10(9.4 - min(2.0, ghost_pen * 0.4)) if rec["soft_edge_px"] > 50 else _clip10(8.2)

    # 6. temporal_consistency (15%): optical-flow primary when reliable, raw IoU auxiliary
    flow_mae = rec.get("flow_warp_mae")
    flow_rel = rec.get("flow_reliable", True)
    scene_cut = rec.get("scene_cut", False)
    if rec["frame"] == 0 or scene_cut:
        d_temporal = 10.0
    else:
        iou_pen = max(0.0, (0.95 - rec["alpha_iou_prev"]) * 28.0)
        if flow_mae is not None and flow_rel:
            flow_pen = max(0.0, (flow_mae - 0.03) * 35.0)
            # Optical-flow compensated error dominates (85%) so fast smooth motion isn't penalized as flicker
            d_temporal = _clip10(10.0 - (0.85 * flow_pen + 0.15 * min(iou_pen, 3.0)))
        else:
            d_temporal = _clip10(10.0 - iou_pen)

    # 7. popout_accuracy (10%)
    drop_pen = 0.0 if scene_cut else max(0.0, (rec["pop_drop_ratio"] - 0.10) * 14.0)
    b_border_pen = max(0.0, (0.85 - rec.get("birefnet_border_iou", 1.0)) * 12.0)
    d_popout = _clip10(10.0 - drop_pen - b_border_pen)

    # 8. spatial_occlusion (5%)
    d_occlusion = _clip10(9.5 - drop_pen * 0.8)

    # 9. source_fidelity (5%)
    d_fidelity = _clip10(10.0 - rec.get("open_window_mae", 0.0) * 5.0)

    # 10. lighting_shadow (3%)
    d_shadow = _clip10(9.4 - min(2.5, ghost_pen * 0.5))

    # 11. sharpness (4%)
    sv = rec.get("sharpness_var", 120.0)
    d_sharp = _clip10(6.5 + 3.3 * min(1.0, sv / 180.0))

    # 12. composite_naturalness (3%)
    iou_bonus = (b_iou if b_iou is not None else 0.92)
    d_natural = _clip10(10.0 * min(1.0, iou_bonus / 0.94) - min(2.5, ghost_pen * 0.5))

    dims = {
        "subject_completeness": d_completeness,
        "background_false_positive": d_bg_fp,
        "subject_miss": d_miss,
        "edge_precision": d_edge,
        "fur_detail": d_fur,
        "temporal_consistency": d_temporal,
        "popout_accuracy": d_popout,
        "spatial_occlusion": d_occlusion,
        "source_fidelity": d_fidelity,
        "lighting_shadow": d_shadow,
        "sharpness": d_sharp,
        "composite_naturalness": d_natural,
    }
    w_sum = sum(weights.values()) or 1.0
    total = round(sum(dims[k] * weights.get(k, 0.0) for k in dims) / w_sum, 2)

    # Severity flags (force grade D for repair priority; NEVER block MP4 delivery)
    vetoes = []
    if b_rec is not None and b_rec < v_th["min_birefnet_recall"]:
        vetoes.append(f"veto_birefnet_miss:{b_rec:.2f}<{v_th['min_birefnet_recall']}")
    if b_fp is not None and b_fp > v_th["max_birefnet_fp_ratio"]:
        vetoes.append(f"veto_birefnet_fp:{b_fp:.2f}>{v_th['max_birefnet_fp_ratio']}")
    if rec["frame"] > 0 and not scene_cut:
        smooth_motion = _flow_confirms_smooth_motion(rec, v_th["max_flow_warp_mae"])
        if flow_mae is not None and flow_rel:
            if flow_mae > v_th["max_flow_warp_mae"]:
                vetoes.append(f"veto_flow_flicker:{flow_mae:.2f}>{v_th['max_flow_warp_mae']}")
        elif not smooth_motion and rec["alpha_iou_prev"] < v_th["min_alpha_iou"]:
            vetoes.append(f"veto_alpha_flicker:{rec['alpha_iou_prev']:.2f}<{v_th['min_alpha_iou']}")
    if rec["border_active_px"] >= FRAME_QC_THRESHOLDS["min_border_active_px"] and \
            rec["border_semi_alpha_ratio"] > v_th["max_border_semi_alpha_ratio"]:
        vetoes.append(f"veto_border_ghosting:{rec['border_semi_alpha_ratio']:.2f}>{v_th['max_border_semi_alpha_ratio']}")

    if vetoes:
        grade = "D"
        qc_status = "FAIL"
    elif total >= g_th["S"]:
        grade, qc_status = "S", "PASS"
    elif total >= g_th["A"]:
        grade, qc_status = "A", "PASS"
    elif total >= g_th["B"]:
        grade, qc_status = "B", "PASS"
    elif total >= g_th["C"]:
        grade, qc_status = "C", "NEEDS_REPAIR"
    else:
        grade, qc_status = "D", "FAIL"

    return {
        "score": total,
        "grade": grade,
        "qc_status": qc_status,
        "vetoes": vetoes,
        "needs_repair": grade in ("C", "D"),
        "dimensions": dims,
    }


def summarize_frame_qc(ep, frame_records, thresholds=None, profile=None, expected_frames=None):
    """
    Flag all suspect frames across 0..N-1 AND attach full 12-dimension S/A/B/C/D scorecard summary
    plus 4 explicit coverage metrics (decode / programmatic / independent BiRefNet / human-or-VLM).
    """
    th = dict(FRAME_QC_THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    suspects = []
    grade_counts = {"S": 0, "A": 0, "B": 0, "C": 0, "D": 0}
    all_scores = []
    biref_verified_count = 0

    for rec in frame_records:
        if rec.get("birefnet_recall") is not None:
            biref_verified_count += 1
        sc_card = score_frame_12d(rec, profile=profile)
        rec["score_12d"] = sc_card["score"]
        rec["grade"] = sc_card["grade"]
        rec["qc_status"] = sc_card["qc_status"]
        rec["vetoes"] = sc_card["vetoes"]
        rec["dimensions"] = sc_card["dimensions"]
        grade_counts[sc_card["grade"]] += 1
        all_scores.append(sc_card["score"])

        reasons = []
        sev = 0.0
        scene_cut = rec.get("scene_cut", False)
        smooth_motion = _flow_confirms_smooth_motion(rec, th["max_flow_warp_mae"])

        if rec["frame"] > 0 and not scene_cut:
            if rec.get("flow_warp_mae") is not None and rec.get("flow_reliable", True):
                if rec["flow_warp_mae"] > th["max_flow_warp_mae"]:
                    reasons.append("flow_flicker")
                    sev += (rec["flow_warp_mae"] - th["max_flow_warp_mae"]) * 3.0
            elif rec["alpha_iou_prev"] < th["min_alpha_iou"]:
                reasons.append("alpha_flicker")
                sev += (th["min_alpha_iou"] - rec["alpha_iou_prev"]) * 2.0
            # Raw IoU stays auxiliary only if flow is unavailable OR flow did not confirm smooth motion
            if not smooth_motion and "alpha_flicker" not in reasons and rec["alpha_iou_prev"] < th["min_alpha_iou"]:
                reasons.append("alpha_flicker")
                sev += (th["min_alpha_iou"] - rec["alpha_iou_prev"]) * 1.5
            if rec["fg_area_jump"] > th["max_fg_area_jump"]:
                reasons.append("fg_area_jump")
                sev += rec["fg_area_jump"] - th["max_fg_area_jump"]

        if rec.get("birefnet_recall") is not None and rec["birefnet_recall"] < th["min_birefnet_recall"]:
            reasons.append("birefnet_miss")
            sev += (th["min_birefnet_recall"] - rec["birefnet_recall"]) * 2.5
        if rec.get("birefnet_fp_ratio") is not None and rec["birefnet_fp_ratio"] > th["max_birefnet_fp_ratio"]:
            reasons.append("birefnet_fp")
            sev += (rec["birefnet_fp_ratio"] - th["max_birefnet_fp_ratio"]) * 2.0
        if rec["border_active_px"] >= th["min_border_active_px"] and rec["border_semi_alpha_ratio"] > th["max_border_semi_alpha_ratio"]:
            reasons.append("border_ghosting")
            sev += (rec["border_semi_alpha_ratio"] - th["max_border_semi_alpha_ratio"]) * 1.5
        if rec["floating_blob_px"] >= th["max_floating_blob_px"]:
            reasons.append("floating_blob")
            sev += min(1.0, rec["floating_blob_px"] / 1000.0)
        if not scene_cut and rec["pop_drop_ratio"] > th["max_pop_drop_ratio"]:
            reasons.append("pop_drop")
            sev += rec["pop_drop_ratio"] - th["max_pop_drop_ratio"]
        if sc_card["vetoes"]:
            sev += 1.0 * len(sc_card["vetoes"])

        if reasons or sc_card["needs_repair"]:
            suspects.append({
                "frame": rec["frame"],
                "time_sec": rec["time_sec"],
                "grade": sc_card["grade"],
                "score_12d": sc_card["score"],
                "reasons": reasons or ["low_12d_score"],
                "vetoes": sc_card["vetoes"],
                "severity": round(float(sev), 4),
                "metrics": rec,
            })

    suspects_sorted = sorted(suspects, key=lambda x: (-x["severity"], x["frame"]))
    avg_score = round(float(np.mean(all_scores)), 2) if all_scores else 0.0
    min_score = round(float(np.min(all_scores)), 2) if all_scores else 0.0
    g_th = (profile or {}).get("grade_thresholds") or DEFAULT_GRADE_THRESHOLDS
    target_avg = float((profile or {}).get("target_average_score", 9.0))
    target_frm = float((profile or {}).get("target_frame_score", 8.5))
    if grade_counts["D"] > 0:
        overall_grade = "D"
    elif avg_score >= g_th["S"] and min_score >= g_th["A"]:
        overall_grade = "S"
    elif avg_score >= g_th["A"] and min_score >= g_th["B"]:
        overall_grade = "A"
    elif avg_score >= g_th["B"]:
        overall_grade = "B"
    elif avg_score >= g_th["C"]:
        overall_grade = "C"
    else:
        overall_grade = "D"

    denom = int(expected_frames) if expected_frames else max(1, len(frame_records))
    coverage = {
        "decode_coverage": round(len(frame_records) / float(denom), 4),
        "programmatic_qc_coverage": round(len(all_scores) / float(denom), 4),
        "independent_model_verify_coverage": round(biref_verified_count / float(denom), 4),
        "human_or_vlm_review_coverage": 0.0,
    }

    return {
        "episode": ep,
        "total_frames": len(frame_records),
        "overall_grade": overall_grade,
        "avg_score_12d": avg_score,
        "min_score_12d": min_score,
        "target_average_score": target_avg,
        "target_frame_score": target_frm,
        "target_average_score_met": bool(avg_score >= target_avg),
        "target_frame_score_met": bool(min_score >= target_frm),
        "visual_score_blocks_delivery": False,
        "coverage": coverage,
        "grade_counts": grade_counts,
        "veto_frame_count": sum(1 for r in frame_records if r.get("vetoes")),
        "suspect_count": len(suspects),
        "suspect_frames": sorted(s["frame"] for s in suspects),
        "suspect_details": suspects_sorted,
        "thresholds": th,
        "frames": frame_records,
    }


def build_all_frame_review_sheets(thumbs_bgr, out_dir, suspect_set=None, fixed_set=None,
                                  cols=REVIEW_SHEET_COLS, rows=REVIEW_SHEET_ROWS, frame_grades=None):
    """Render 100% of frames (0..N-1) into numbered 8x5 contact sheets with optional S/A/B/C/D grade badges."""
    os.makedirs(out_dir, exist_ok=True)
    suspect_set = set(suspect_set or ())
    fixed_set = set(fixed_set or ())
    frame_grades = frame_grades or {}
    per_sheet = cols * rows
    n = len(thumbs_bgr)
    sheet_paths = []
    if n == 0:
        return sheet_paths
    th, tw = thumbs_bgr[0].shape[:2]
    for s_idx, start in enumerate(range(0, n, per_sheet), 1):
        end = min(n, start + per_sheet)
        canvas = np.full((rows * th, cols * tw, 3), (18, 18, 20), dtype=np.uint8)
        for offset, f_idx in enumerate(range(start, end)):
            rr, cc = divmod(offset, cols)
            tile = thumbs_bgr[f_idx].copy()
            is_sus = f_idx in suspect_set
            is_fix = f_idx in fixed_set
            grade = frame_grades.get(f_idx, "")
            badge_bg = (20, 20, 210) if is_sus else ((20, 150, 40) if is_fix else (20, 20, 24))
            label = f"#{f_idx:03d}" + (f" {grade}" if grade else "") + (" !" if is_sus else (" *FIX" if is_fix else ""))
            cv2.rectangle(tile, (4, 4), (min(tw - 4, 4 + len(label) * 13 + 10), 32), badge_bg, -1)
            cv2.putText(tile, label, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
            if is_sus:
                cv2.rectangle(tile, (1, 1), (tw - 2, th - 2), (30, 30, 240), 3)
            elif is_fix:
                cv2.rectangle(tile, (1, 1), (tw - 2, th - 2), (40, 210, 60), 2)
            canvas[rr * th:(rr + 1) * th, cc * tw:(cc + 1) * tw] = tile
        p = os.path.join(out_dir, f"sheet_{s_idx:02d}_f{start:03d}-{end - 1:03d}.jpg")
        cv2.imwrite(p, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        sheet_paths.append(p)
    return sheet_paths


def export_suspect_triptych(frame_idx, raw_bgr, alpha_f32, comp_bgr, reasons, out_dir):
    """Export a side-by-side [Raw | Alpha | Composited] high-res diagnostic image for one suspect frame."""
    os.makedirs(out_dir, exist_ok=True)
    pw, ph = 540, 960
    p_raw = cv2.resize(raw_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    a_u8 = np.clip(alpha_f32 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    p_alp = cv2.cvtColor(cv2.resize(a_u8, (pw, ph), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    p_cmp = cv2.resize(comp_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    banner = np.full((52, pw * 3, 3), (24, 24, 28), dtype=np.uint8)
    hdr = f"Frame #{frame_idx:03d} | Suspect: {', '.join(reasons)}   [Left: Raw | Center: Alpha | Right: Composited]"
    cv2.putText(banner, hdr, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    tri = np.vstack([banner, np.hstack([p_raw, p_alp, p_cmp])])
    p = os.path.join(out_dir, f"suspect_{frame_idx:04d}.jpg")
    cv2.imwrite(p, tri, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return p
