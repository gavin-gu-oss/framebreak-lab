"""
Plan B v4.7.5 Independent Matting Cross-Verification (BiRefNet Stage 3.5) & Lazy SAM2 Anomaly Relocator.

Core principle:
  - Production model (MatAnyone2) and independent verification model (BiRefNet) are strictly separated.
  - All BiRefNet & SAM2 calls honor unified `models/model_lock.json` revisions and record resolved commit SHAs.
  - BiRefNet runs FP16 batched over all frames (0 new pip dependencies; ~20s for 240 frames on L4) to catch
    persistent missing ears/paws or persistent background false positives that temporal metrics alone miss.
  - SAM2 is NEVER loaded on healthy frames; it is lazily loaded only inside anomaly repair when enabled,
    with explicit warning & clean fallback to BiRefNet if unavailable, and explicitly unloadable to cap VRAM.
"""
import gc
import json
import os
import time
import traceback

import cv2
import numpy as np

from .config import TARGET_H, TARGET_W

BIREFNET_VERIFY_BATCH = 8
SAM2_DEFAULT_MODEL = "facebook/sam2.1-hiera-small"


def compare_matte_vs_reference(prod_alpha_f32, ref_alpha_f32, border_mask=None):
    """
    Compare production alpha (MatAnyone2) against independent reference alpha (BiRefNet) on core subject regions.
    Deliberately focuses on solid core (>0.5) rather than fine whiskers so soft fur never causes false alarms.
    Returns dict with core_iou, recall (subject completeness), fp_ratio (background false positive),
    upper_recall (ears/head completeness), and border_iou.
    """
    p = (prod_alpha_f32 > 0.5)
    r = (ref_alpha_f32 > 0.5)
    p_area = int(p.sum())
    r_area = int(r.sum())
    if p_area < 200 and r_area < 200:
        return {
            "birefnet_core_iou": 1.0,
            "birefnet_recall": 1.0,
            "birefnet_fp_ratio": 0.0,
            "birefnet_upper_recall": 1.0,
            "birefnet_border_iou": 1.0,
        }
    inter = int((p & r).sum())
    union = int((p | r).sum())
    core_iou = inter / float(max(1, union))
    recall = inter / float(max(1, r_area)) if r_area >= 200 else 1.0

    # Dilate reference slightly (9px) before measuring false positives so fine fur fringes aren't penalized
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    r_dil = cv2.dilate(r.astype(np.uint8), k) > 0
    fp_px = int((p & (~r_dil)).sum())
    fp_ratio = fp_px / float(max(1, p_area)) if p_area >= 200 else 0.0

    # Upper 35% of reference bounding box = head & ears (catches missing ears specifically)
    upper_recall = recall
    if r_area >= 200:
        ys = np.where(r.any(axis=1))[0]
        if len(ys) > 0:
            y_top, y_bot = int(ys[0]), int(ys[-1])
            y_cut = y_top + max(1, int((y_bot - y_top + 1) * 0.35))
            r_up = r[y_top:y_cut, :]
            r_up_area = int(r_up.sum())
            if r_up_area >= 100:
                upper_recall = int((p[y_top:y_cut, :] & r_up).sum()) / float(r_up_area)

    border_iou = 1.0
    if border_mask is not None:
        pb = p & border_mask
        rb = r & border_mask
        b_union = int((pb | rb).sum())
        if b_union >= 200:
            border_iou = int((pb & rb).sum()) / float(b_union)

    return {
        "birefnet_core_iou": round(float(core_iou), 4),
        "birefnet_recall": round(float(recall), 4),
        "birefnet_fp_ratio": round(float(fp_ratio), 4),
        "birefnet_upper_recall": round(float(upper_recall), 4),
        "birefnet_border_iou": round(float(border_iou), 4),
    }


def stage35_birefnet_verify(work_video, matte_src, out_json_path, ref_pha_dir=None, border_mask=None,
                            birefnet_repo="ZhengPeng7/BiRefNet", birefnet_rev="main",
                            batch_size=BIREFNET_VERIFY_BATCH, save_ref_threshold=0.88):
    """
    Stage 3.5: Run BiRefNet 1024x1024 FP16 batched over ALL frames of work_video and cross-check against matte_src.
    Saves compact per-frame metrics JSON (including actual resolved model commit SHA) to out_json_path and
    (optionally) saves reference PNG masks ONLY for discrepancy frames (core_iou < save_ref_threshold).
    """
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    model = AutoModelForImageSegmentation.from_pretrained(
        birefnet_repo, revision=birefnet_rev, trust_remote_code=True
    ).to(device).eval()
    precision = "fp16" if device.type == "cuda" else "fp32"
    if device.type == "cuda":
        model = model.half()
    resolved_rev = getattr(getattr(model, "config", None), "_commit_hash", None) or birefnet_rev
    print(f"[PROOF][STAGE3.5] BiRefNet independent full-frame verifier loaded "
          f"(repo={birefnet_repo}, rev={resolved_rev}, batch={batch_size}, precision={precision}).", flush=True)

    if ref_pha_dir:
        os.makedirs(ref_pha_dir, exist_ok=True)

    cap = cv2.VideoCapture(work_video)
    n_frames = len(matte_src)
    metrics_per_frame = []
    saved_refs = []
    cur_batch = max(1, int(batch_size))

    def _infer_batch(bgr_list):
        nonlocal cur_batch
        tensors = [tf(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))) for fr in bgr_list]
        inp = torch.stack(tensors, dim=0).to(device)
        if device.type == "cuda":
            inp = inp.half()
        with torch.no_grad():
            pred = model(inp)[-1].sigmoid().float()
            pred = F.interpolate(pred, size=(TARGET_H, TARGET_W), mode="bilinear", align_corners=False)
            out_np = pred[:, 0].cpu().numpy().astype(np.float32)
        del inp, pred
        return out_np

    pending_frs, pending_idxs = [], []
    idx = 0
    try:
        while idx < n_frames:
            ret, fr = cap.read()
            if not ret:
                break
            pending_frs.append(fr)
            pending_idxs.append(idx)
            idx += 1
            if len(pending_frs) < cur_batch and idx < n_frames:
                continue
            try:
                preds = _infer_batch(pending_frs)
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and len(pending_frs) > 1:
                    print(f"[WARN][STAGE3.5] CUDA OOM at batch={len(pending_frs)}; falling back to batch=1.", flush=True)
                    cur_batch = 1
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    preds = np.stack([_infer_batch([one])[0] for one in pending_frs], axis=0)
                else:
                    raise
            for f_i, ref_a in zip(pending_idxs, preds):
                prod_a = matte_src.alpha(f_i)
                m = compare_matte_vs_reference(prod_a, ref_a, border_mask=border_mask)
                m["frame"] = int(f_i)
                metrics_per_frame.append(m)
                if ref_pha_dir and m["birefnet_core_iou"] < save_ref_threshold:
                    rp = os.path.join(ref_pha_dir, f"{f_i:05d}.png")
                    cv2.imwrite(rp, np.clip(ref_a * 255.0 + 0.5, 0, 255).astype(np.uint8),
                                [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
                    saved_refs.append(int(f_i))
            if idx % 48 == 0 or idx == n_frames:
                print(f"  [HEARTBEAT][STAGE3.5] BiRefNet verified {idx}/{n_frames} frames...", flush=True)
            pending_frs.clear()
            pending_idxs.clear()
    finally:
        cap.release()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload = {
        "verifier": "BiRefNet",
        "verifier_repo": birefnet_repo,
        "verifier_rev_requested": birefnet_rev,
        "verifier_rev_resolved": resolved_rev,
        "precision": precision,
        "expected_frames": int(n_frames),
        "total_frames": len(metrics_per_frame),
        "coverage_ratio": round(len(metrics_per_frame) / float(max(1, n_frames)), 4),
        "saved_ref_frames": saved_refs,
        "elapsed_sec": round(time.time() - t0, 1),
        "frames": metrics_per_frame,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json_path)), exist_ok=True)
    tmp = f"{out_json_path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, out_json_path)
    return payload


def unload_repair_models(cache_holder, keep_keys=()):
    """Explicitly release lazily loaded GPU repair models (BiRefNet / SAM2) to prevent VRAM co-residency."""
    if not cache_holder:
        return
    keep = set(keep_keys or ())
    removed = False
    for k in ("model", "tf", "sam2_model", "sam2_processor", "sam2_device"):
        if k in cache_holder and k not in keep:
            cache_holder.pop(k, None)
            removed = True
    if removed:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass


def sam2_relocate_frame(frame_bgr, hint_alpha_f32, cache_holder=None, model_id=SAM2_DEFAULT_MODEL, revision="main"):
    """
    Lazy SAM2 anomaly relocator for severe missing-body / ear-loss frames only.
    Unloads co-resident BiRefNet before loading SAM2 to prevent VRAM spikes.
    Returns (mask_f32_or_None, status_str). Never silently fakes SAM2; cleanly reports fallback if unavailable.
    """
    holder = cache_holder if cache_holder is not None else {}
    try:
        import torch
        from PIL import Image
        if "sam2_model" not in holder:
            # Release BiRefNet if currently resident in VRAM before loading SAM2
            if "model" in holder:
                unload_repair_models(holder, keep_keys=("birefnet_resolved_rev", "sam2_resolved_rev"))
            from transformers import Sam2Model, Sam2Processor
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            holder["sam2_device"] = device
            holder["sam2_processor"] = Sam2Processor.from_pretrained(model_id, revision=revision)
            holder["sam2_model"] = Sam2Model.from_pretrained(model_id, revision=revision).to(device).eval()
            holder["sam2_resolved_rev"] = getattr(getattr(holder["sam2_model"], "config", None), "_commit_hash", None) or revision
            print(f"[PROOF][SAM2] Lazy-loaded {model_id}@{holder['sam2_resolved_rev']} on {device} for anomaly relocation.", flush=True)

        ys, xs = np.where(hint_alpha_f32 > 0.5)
        if len(xs) < 50:
            return None, "no_valid_prompt_box"
        pad = 24
        box = [
            max(0, int(xs.min()) - pad),
            max(0, int(ys.min()) - pad),
            min(TARGET_W - 1, int(xs.max()) + pad),
            min(TARGET_H - 1, int(ys.max()) + pad),
        ]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        proc = holder["sam2_processor"]
        model = holder["sam2_model"]
        device = holder["sam2_device"]
        inputs = proc(images=Image.fromarray(rgb), input_boxes=[[[box]]], return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        masks = proc.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
        scores = outputs.iou_scores.cpu().numpy().reshape(-1)
        best_idx = int(np.argmax(scores))
        best_mask = masks[0, best_idx].numpy().astype(np.float32)
        if best_mask.shape != (TARGET_H, TARGET_W):
            best_mask = cv2.resize(best_mask, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
        return np.clip(best_mask, 0.0, 1.0).astype(np.float32), f"sam2_ok(iou={scores[best_idx]:.3f})"
    except Exception as e:
        err_short = str(e).splitlines()[0] if str(e) else type(e).__name__
        print(f"[WARN][SAM2] SAM2 unavailable ({err_short}); caller will fall back to BiRefNet.", flush=True)
        holder["sam2_last_error"] = traceback.format_exc()
        return None, f"sam2_unavailable:{err_short}"
