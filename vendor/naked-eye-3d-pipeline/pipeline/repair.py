"""
Plan B v4.7.5 Frame-Indexed Targeted Repair & Auto-Repair Closed Loop (with Rollback + repair_history.jsonl).

Capabilities:
  - Strict CPU vs GPU isolation (`allow_gpu=False` NEVER triggers BiRefNet or SAM2)
  - Contiguous anomaly span merging (merge_anomaly_spans)
  - Automatic multi-round staged repair planning & escalation (plan_auto_repair_actions):
      * Round 1: non-destructive CPU fixes (flow_guided_interpolate / interpolate_alpha for short spans,
                 tighten_edge, fill_holes, cached ref_pha blend)
      * Round 2: GPU re_segment_birefnet (when allow_gpu=True) or stronger CPU tighten/fill
      * Round 3+: GPU sam2_relocate (when allow_gpu=True & enable_sam2=True, with clean fallback to BiRefNet)
  - Strict before/after comparison, BOTH prev & next neighbor non-degradation guard, anti-BiRefNet
    self-verification bias check & automatic rollback (evaluate_repair_acceptance)
  - Permanent audit log in `{ep}-repair-history.jsonl`
  - Manual `frame_fixes.json` + `_review_cache` export/restore
"""
import datetime
import hashlib
import json
import os
import shutil
import tarfile

import cv2
import numpy as np

from .config import TARGET_H, TARGET_W
from .matting import sam2_relocate_frame

REVIEW_CACHE_DIRNAME = "_review_cache"

VALID_FIX_ACTIONS = (
    "interpolate_alpha",
    "flow_guided_interpolate",
    "tighten_edge",
    "fill_holes",
    "override_pop",
    "re_segment_birefnet",
    "sam2_relocate",
    "replace_alpha",
    "replace_frame",
)

GPU_FIX_ACTIONS = ("re_segment_birefnet", "sam2_relocate")


def _sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_frame_spec(spec, n_frames):
    """Parse int, list of ints, or range string (e.g. '142', '142-145', '142,145-147') into sorted unique indices."""
    indices = set()
    items = spec if isinstance(spec, (list, tuple)) else [spec]
    for item in items:
        if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            indices.add(int(item))
        elif isinstance(item, str):
            for tok in item.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                if "-" in tok:
                    parts = tok.split("-", 1)
                    a, b = int(parts[0].strip()), int(parts[1].strip())
                    if b < a:
                        raise ValueError(f"Invalid descending frame range: {tok!r}")
                    indices.update(range(a, b + 1))
                else:
                    indices.add(int(tok))
        else:
            raise ValueError(f"Unsupported frame spec entry: {item!r}")
    bad = [idx for idx in sorted(indices) if idx < 0 or idx >= n_frames]
    if bad:
        raise ValueError(f"Frame indices out of bounds [0..{n_frames - 1}]: {bad}")
    return sorted(indices)


def merge_anomaly_spans(frame_indices, max_gap=1, pad=0, n_frames=None):
    """
    Merge adjacent or near-adjacent suspect frame indices into contiguous (start, end) spans.
    Example: [127, 128, 130, 180] with max_gap=2 -> [(127, 130), (180, 180)].
    """
    uniq = sorted(set(int(i) for i in frame_indices))
    if not uniq:
        return []
    spans = []
    s = e = uniq[0]
    for idx in uniq[1:]:
        if idx - e <= max_gap:
            e = idx
        else:
            spans.append((s, e))
            s = e = idx
    spans.append((s, e))
    if pad > 0:
        padded = []
        for a, b in spans:
            na = max(0, a - pad)
            nb = min(n_frames - 1, b + pad) if n_frames is not None else b + pad
            if padded and na <= padded[-1][1] + 1:
                padded[-1] = (padded[-1][0], max(padded[-1][1], nb))
            else:
                padded.append((na, nb))
        return padded
    return spans


def plan_auto_repair_actions(suspect_details, n_frames, round_idx=1, enable_sam2=False,
                             ref_pha_dir=None, allow_gpu=True, use_flow_interp=False):
    """
    Map suspect frames (grouped into contiguous spans) to deterministic repair rules for auto-repair round `round_idx`.
    v4.7.5 staged escalation:
      - Round 1 (CPU / fast):
          * 1-frame flicker/drop -> interpolate_alpha (or flow_guided_interpolate if enabled)
          * 2-4 frame contiguous span -> flow_guided_interpolate (when enabled) or interpolate_alpha
          * border_ghosting / floating_blob -> tighten_edge
          * birefnet_miss / birefnet_fp -> cached ref_pha blend if available, else fill_holes
          * fg_area_jump (short <=4 frames) -> interpolate_alpha (NEVER triggers GPU in Round 1!)
      - Round 2 (Escalation):
          * allow_gpu=True -> re_segment_birefnet + stronger tighten_edge
          * allow_gpu=False -> stronger CPU tighten_edge / fill_holes / interpolate_alpha
      - Round 3+ (Heavy Escalation):
          * allow_gpu=True & enable_sam2 -> sam2_relocate
          * allow_gpu=True -> high-blend re_segment_birefnet
          * allow_gpu=False -> no further GPU strategy (returns empty if no CPU strategy left)
    """
    if not suspect_details:
        return {}
    by_frame_info = {int(d["frame"]): d for d in suspect_details}
    spans = merge_anomaly_spans(list(by_frame_info.keys()), max_gap=1, pad=0, n_frames=n_frames)
    plan = {}

    for start, end in spans:
        span_len = end - start + 1
        reasons = set()
        for f_idx in range(start, end + 1):
            reasons.update(by_frame_info.get(f_idx, {}).get("reasons", []))

        rules = []
        temporal_issue = bool(reasons & {"alpha_flicker", "flow_flicker", "pop_drop", "fg_area_jump"})
        biref_issue = bool(reasons & {"birefnet_miss", "birefnet_fp"})
        edge_issue = bool(reasons & {"border_ghosting", "floating_blob"})

        if round_idx == 1:
            if temporal_issue and span_len <= 4:
                act_interp = "flow_guided_interpolate" if (use_flow_interp and span_len >= 2) else "interpolate_alpha"
                rules.append({
                    "action": act_interp,
                    "from": max(0, start - 1),
                    "to": min(n_frames - 1, end + 1),
                    "_run_start": start,
                    "_run_end": end,
                })
            if edge_issue:
                rules.append({
                    "action": "tighten_edge",
                    "low": 0.25,
                    "high": 0.80,
                    "erode_px": 0,
                    "_run_start": start,
                    "_run_end": end,
                })
            if biref_issue or (temporal_issue and span_len > 4):
                rules.append({
                    "action": "fill_holes",
                    "max_hole_frac": 0.025,
                    "close_px": 3,
                    "_run_start": start,
                    "_run_end": end,
                })
        elif round_idx == 2:
            if edge_issue:
                rules.append({
                    "action": "tighten_edge",
                    "low": 0.32,
                    "high": 0.78,
                    "erode_px": 1,
                    "_run_start": start,
                    "_run_end": end,
                })
            if allow_gpu:
                rules.append({
                    "action": "re_segment_birefnet",
                    "blend": 0.80,
                    "_run_start": start,
                    "_run_end": end,
                })
            elif not rules:
                rules.append({
                    "action": "fill_holes",
                    "max_hole_frac": 0.035,
                    "close_px": 4,
                    "_run_start": start,
                    "_run_end": end,
                })
        else:
            if allow_gpu and enable_sam2 and (biref_issue or temporal_issue):
                rules.append({"action": "sam2_relocate", "blend": 0.85, "_run_start": start, "_run_end": end})
            elif allow_gpu:
                rules.append({"action": "re_segment_birefnet", "blend": 0.92, "_run_start": start, "_run_end": end})
            elif span_len <= 6:
                rules.append({
                    "action": "interpolate_alpha",
                    "from": max(0, start - 1),
                    "to": min(n_frames - 1, end + 1),
                    "_run_start": start,
                    "_run_end": end,
                })

        if not rules:
            if round_idx == 1:
                rules.append({"action": "fill_holes", "max_hole_frac": 0.02, "_run_start": start, "_run_end": end})
            else:
                continue

        for f_idx in range(start, end + 1):
            f_rules = list(rules)
            if round_idx == 1 and ref_pha_dir and biref_issue:
                rp = os.path.join(ref_pha_dir, f"{f_idx:05d}.png")
                if os.path.isfile(rp):
                    f_rules = [{"action": "replace_alpha", "path": rp, "blend": 0.75,
                                "_from_birefnet_ref": True, "_run_start": start, "_run_end": end}]
            plan[f_idx] = f_rules
    return plan


def evaluate_repair_acceptance(before_score, after_score, before_vetoes, after_vetoes,
                               neighbor_score_delta=0.0, prev_neighbor_delta=0.0,
                               self_verify_biased=False, independent_evidence_ok=True):
    """
    v4.7.5 Rollback guard: accept a repaired frame ONLY if:
      1. Both previous and next neighbor frames do NOT degrade beyond tolerance;
      2. If `self_verify_biased` (BiRefNet repaired a frame verified by BiRefNet), independent edge/temporal
         evidence (`independent_evidence_ok`) MUST confirm non-degradation;
      3. Veto count strictly decreased (e.g. 1 -> 0), OR veto count did not increase AND 12D score improved > 0.05.
    Otherwise reject & roll back candidate alpha (never blocks final MP4 delivery).
    """
    worst_nbr = min(float(neighbor_score_delta), float(prev_neighbor_delta))
    if self_verify_biased and not independent_evidence_ok:
        return False, (f"rollback(birefnet_self_verify_guard: independent edge/temporal degraded; "
                       f"score {before_score:.2f}->{after_score:.2f})")
    if after_vetoes < before_vetoes and worst_nbr >= -0.5:
        return True, (f"accepted(vetoes {before_vetoes}->{after_vetoes}, score {before_score:.2f}->{after_score:.2f}, "
                      f"nbr_min={worst_nbr:+.2f})")
    if after_vetoes <= before_vetoes and (after_score > before_score + 0.05) and worst_nbr >= -0.35:
        return True, (f"accepted(score {before_score:.2f}->{after_score:.2f}, nbr_min={worst_nbr:+.2f})")
    return False, (f"rollback(vetoes {before_vetoes}->{after_vetoes}, score {before_score:.2f}->{after_score:.2f}, "
                   f"nbr_min={worst_nbr:+.2f})")


def append_repair_history(history_path, record):
    os.makedirs(os.path.dirname(os.path.abspath(history_path)), exist_ok=True)
    entry = {"timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), **record}
    with open(history_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_frame_fixes(fdir, n_frames, explicit_path=None):
    """Load frame-indexed repair instructions from frame_fixes.json (or explicit_path)."""
    path = explicit_path or os.path.join(fdir, "frame_fixes.json")
    if not path or not os.path.isfile(path):
        return {}, {"path": None, "sha256": None, "fixed_frames": [], "rule_count": 0, "needs_gpu": False}
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    rules = raw.get("fixes", raw) if isinstance(raw, dict) else raw
    if not isinstance(rules, list):
        raise ValueError(f"frame_fixes.json must contain a 'fixes' list: {path}")
    by_frame = {}
    needs_gpu = False
    for rule in rules:
        action = str(rule.get("action", "")).strip()
        if action not in VALID_FIX_ACTIONS:
            raise ValueError(f"Unknown frame fix action '{action}' (valid: {VALID_FIX_ACTIONS})")
        if action in GPU_FIX_ACTIONS:
            needs_gpu = True
        idxs = parse_frame_spec(rule.get("frames", []), n_frames)
        if not idxs:
            continue
        run_start, run_end = idxs[0], idxs[-1]
        for idx in idxs:
            entry = dict(rule)
            entry["_run_start"] = run_start
            entry["_run_end"] = run_end
            by_frame.setdefault(idx, []).append(entry)
    return by_frame, {
        "path": path,
        "sha256": _sha256_file(path),
        "fixed_frames": sorted(by_frame.keys()),
        "rule_count": len(rules),
        "needs_gpu": needs_gpu,
    }


def apply_frame_alpha_fixes(idx, alpha_f32, frame_bgr, rules, matte, fdir, n_frames,
                            biref_cache=None, align_fn=None, fill_holes_fn=None, biref_fn=None,
                            allow_gpu=True, sam2_repo=None, sam2_rev="main",
                            flow_engine=None, frame_reader_fn=None):
    """Apply alpha-domain fixes for frame `idx` only. Returns (new_alpha_f32, pop_override_or_None, applied_actions)."""
    a = alpha_f32.astype(np.float32)
    pop_override = None
    applied = []
    for rule in rules:
        act = rule["action"]
        if act == "interpolate_alpha":
            f_from = int(rule["from"]) if rule.get("from") is not None else max(0, rule["_run_start"] - 1)
            f_to = int(rule["to"]) if rule.get("to") is not None else min(n_frames - 1, rule["_run_end"] + 1)
            if f_from == f_to:
                a = matte.alpha(f_from)
            else:
                w = float(np.clip((idx - f_from) / float(f_to - f_from), 0.0, 1.0))
                a = matte.alpha(f_from) * (1.0 - w) + matte.alpha(f_to) * w
            applied.append(f"interpolate_alpha({f_from}->{f_to})")
        elif act == "flow_guided_interpolate":
            f_from = int(rule["from"]) if rule.get("from") is not None else max(0, rule["_run_start"] - 1)
            f_to = int(rule["to"]) if rule.get("to") is not None else min(n_frames - 1, rule["_run_end"] + 1)
            if f_from == f_to:
                a = matte.alpha(f_from)
                applied.append(f"flow_guided_interpolate({f_from})")
            else:
                w = float(np.clip((idx - f_from) / float(f_to - f_from), 0.0, 1.0))
                p_fr = frame_reader_fn(f_from) if frame_reader_fn is not None else None
                n_fr = frame_reader_fn(f_to) if frame_reader_fn is not None else None
                if flow_engine is not None and p_fr is not None and n_fr is not None:
                    a = flow_engine.flow_guided_interpolate(p_fr, frame_bgr, n_fr,
                                                            matte.alpha(f_from), matte.alpha(f_to), weight=w)
                    applied.append(f"flow_guided_interpolate({f_from}->{f_to})")
                else:
                    a = matte.alpha(f_from) * (1.0 - w) + matte.alpha(f_to) * w
                    applied.append(f"interpolate_alpha_fallback({f_from}->{f_to})")
        elif act == "tighten_edge":
            low = float(rule.get("low", 0.25))
            high = float(rule.get("high", 0.80))
            a = np.clip((a - low) / max(1e-4, high - low), 0.0, 1.0).astype(np.float32)
            erode_px = int(rule.get("erode_px", 0))
            if erode_px > 0:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
                a = cv2.erode(a, k)
            applied.append(f"tighten_edge({low:.2f}..{high:.2f},erode={erode_px})")
        elif act == "fill_holes":
            max_frac = float(rule.get("max_hole_frac", 0.02))
            close_px = int(rule.get("close_px", 0))
            if close_px > 0:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_px + 1, 2 * close_px + 1))
                a = np.maximum(a, cv2.morphologyEx(a, cv2.MORPH_CLOSE, k))
            if fill_holes_fn is not None:
                a = fill_holes_fn(a, max_hole_frac=max_frac)
            applied.append(f"fill_holes(frac={max_frac})")
        elif act == "override_pop":
            pop_override = float(np.clip(rule.get("value", 1.0), 0.0, 1.0))
            applied.append(f"override_pop({pop_override:.2f})")
        elif act == "re_segment_birefnet":
            if not allow_gpu:
                raise RuntimeError("CPU Patch mode forbids GPU action 're_segment_birefnet'. Use GPU Patch mode instead.")
            blend = float(np.clip(rule.get("blend", 1.0), 0.0, 1.0))
            assert biref_fn is not None, "biref_fn required for re_segment_birefnet"
            seg = biref_fn(frame_bgr, biref_cache if biref_cache is not None else {})
            a = np.clip(seg * blend + a * (1.0 - blend), 0.0, 1.0).astype(np.float32)
            applied.append(f"re_segment_birefnet(blend={blend:.2f})")
        elif act == "sam2_relocate":
            if not allow_gpu:
                raise RuntimeError("CPU Patch mode forbids GPU action 'sam2_relocate'. Use GPU Patch mode instead.")
            kwargs = {"cache_holder": biref_cache, "revision": sam2_rev}
            if sam2_repo:
                kwargs["model_id"] = sam2_repo
            seg, status = sam2_relocate_frame(frame_bgr, a, **kwargs)
            if seg is not None:
                blend = float(np.clip(rule.get("blend", 0.85), 0.0, 1.0))
                a = np.clip(seg * blend + a * (1.0 - blend), 0.0, 1.0).astype(np.float32)
                applied.append(f"sam2_relocate({status})")
            elif biref_fn is not None:
                seg_b = biref_fn(frame_bgr, biref_cache if biref_cache is not None else {})
                a = np.clip(seg_b * 0.85 + a * 0.15, 0.0, 1.0).astype(np.float32)
                applied.append(f"sam2_fallback_birefnet({status})")
        elif act == "replace_alpha":
            rel = rule.get("path")
            assert rel, f"replace_alpha on frame {idx} requires 'path'"
            p = rel if os.path.isabs(rel) else os.path.join(fdir, rel)
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g is None:
                raise FileNotFoundError(f"replace_alpha image not readable for frame {idx}: {p}")
            if align_fn is not None:
                aligned, _ = align_fn(g)
            else:
                aligned = cv2.resize(g, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR) if g.shape != (TARGET_H, TARGET_W) else g
            rep_a = aligned.astype(np.float32) / 255.0
            blend = float(np.clip(rule.get("blend", 1.0), 0.0, 1.0))
            a = np.clip(rep_a * blend + a * (1.0 - blend), 0.0, 1.0).astype(np.float32)
            applied.append(f"replace_alpha({os.path.basename(p)},blend={blend:.2f})")
    return np.clip(a, 0.0, 1.0).astype(np.float32), pop_override, applied


def apply_frame_comp_fixes(idx, comp_bgr, rules, fdir):
    out = comp_bgr
    applied = []
    for rule in rules:
        if rule["action"] == "replace_frame":
            rel = rule.get("path")
            assert rel, f"replace_frame on frame {idx} requires 'path'"
            p = rel if os.path.isabs(rel) else os.path.join(fdir, rel)
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(f"replace_frame image not readable for frame {idx}: {p}")
            if img.shape[:2] != (TARGET_H, TARGET_W):
                img = cv2.resize(img, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
            out = img
            applied.append(f"replace_frame({os.path.basename(p)})")
    return out, applied


def export_review_cache(cache_dir, dst_dir):
    """Persist Stage 1-4 artifacts (stage1 video, pha.tar, stage35_birefnet_verify.json, stage4_depth.json) for fast --patch-frames."""
    os.makedirs(dst_dir, exist_ok=True)
    copied = []
    for name in ("stage1.done.json", "stage2.done.json", "stage3.done.json", "stage35.done.json",
                 "stage4.done.json", "stage35_birefnet_verify.json", "stage4_depth.json",
                 "first_frame.png", "first_mask.png", "stage1_1080.mp4", "source_reuse.mp4"):
        src = os.path.join(cache_dir, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(dst_dir, name))
            copied.append(name)
    for subdir, tar_name in (("pha", "pha.tar"), ("ref_pha", "ref_pha.tar")):
        d = os.path.join(cache_dir, subdir)
        if os.path.isdir(d) and any(fn.endswith(".png") for fn in os.listdir(d)):
            tar_p = os.path.join(dst_dir, tar_name)
            tmp_tar = tar_p + f".tmp.{os.getpid()}"
            with tarfile.open(tmp_tar, "w") as tf:
                for fn in sorted(os.listdir(d)):
                    if fn.endswith(".png"):
                        tf.add(os.path.join(d, fn), arcname=fn)
            os.replace(tmp_tar, tar_p)
            copied.append(tar_name)
    return copied


def restore_review_cache(src_dir, cache_dir, done_path_fn):
    """Restore persisted _review_cache into local cache_dir and rewrite internal paths for --patch-frames."""
    if not os.path.isdir(src_dir):
        raise FileNotFoundError(f"Review cache not found at {src_dir}. Run render with --export-review-cache first.")
    os.makedirs(cache_dir, exist_ok=True)
    for name in ("stage1.done.json", "stage2.done.json", "stage3.done.json", "stage35.done.json",
                 "stage4.done.json", "stage35_birefnet_verify.json", "stage4_depth.json",
                 "first_frame.png", "first_mask.png", "stage1_1080.mp4", "source_reuse.mp4"):
        src = os.path.join(src_dir, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(cache_dir, name))
    for subdir, tar_name in (("pha", "pha.tar"), ("ref_pha", "ref_pha.tar")):
        tar_p = os.path.join(src_dir, tar_name)
        target_d = os.path.join(cache_dir, subdir)
        if os.path.isfile(tar_p):
            if os.path.exists(target_d):
                shutil.rmtree(target_d)
            os.makedirs(target_d, exist_ok=True)
            with tarfile.open(tar_p, "r") as tf:
                tf.extractall(target_d)
    for sname, keys_to_rebase in (
        ("stage1", ("work_video", "first_frame_png")),
        ("stage2", ("mask_png",)),
        ("stage3", ("pha_dir",)),
        ("stage35", ("verify_json", "ref_pha_dir")),
        ("stage4", ("depth_json",)),
    ):
        dp = done_path_fn(cache_dir, sname)
        if os.path.isfile(dp):
            with open(dp, "r", encoding="utf-8") as f:
                d = json.load(f)
            for k in keys_to_rebase:
                if d.get(k):
                    d[k] = os.path.join(cache_dir, os.path.basename(d[k]))
            with open(dp, "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False, indent=2)
    return cache_dir
