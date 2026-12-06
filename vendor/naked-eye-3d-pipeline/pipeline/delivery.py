"""
Plan B v4.7.0 Audio Loudness (-16 LUFS), 3:4 Cover Selection & Atomic Delivery helpers.
"""
import glob
import os
import shutil

import cv2
import numpy as np

from .config import TARGET_H, TARGET_W

BGM_GAIN_DB = -15.0
TARGET_LUFS = -16.0
TARGET_LRA = 11.0
TARGET_TP_DB = -2.0
LIMITER_DB = -3.0
MAX_TRUE_PEAK_DBTP = -1.0

COVER_H = 1440
COVER_OFFSETS = list(range(0, TARGET_H - COVER_H + 1, 40))


def pick_bgm_track(bgm_dir, ep, ep_seed):
    if not bgm_dir or not os.path.isdir(bgm_dir):
        return None
    exact = sorted(glob.glob(os.path.join(bgm_dir, f"{ep}_bgm.*")))
    if exact:
        return exact[0]
    tracks = sorted(glob.glob(os.path.join(bgm_dir, "**", "*.mp3"), recursive=True) +
                    glob.glob(os.path.join(bgm_dir, "**", "*.wav"), recursive=True))
    return tracks[ep_seed % len(tracks)] if tracks else None


def build_audio_args(source_path, has_source_audio, bgm_path, dur_sec, loudnorm=True, target_lufs=TARGET_LUFS):
    """Unified -16 LUFS loudnorm + -3 dB hard limiter (auto-level off), stereo 48 kHz, exact duration."""
    D = f"{dur_sec:.6f}"
    fmt = "aresample=48000,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
    fit = f"apad,atrim=0:{D},asetpts=PTS-STARTPTS"
    if loudnorm:
        ln = f"loudnorm=I={float(target_lufs):.1f}:TP={TARGET_TP_DB:.1f}:LRA={TARGET_LRA:.1f},{fmt}"
        lim = f"{ln},alimiter=limit={LIMITER_DB}dB:level=disabled,{fit}"
    else:
        lim = f"alimiter=limit={LIMITER_DB}dB:level=disabled,{fit}"
    inputs, chains, idx = [], [], 1
    src_lbl = bgm_lbl = None
    if has_source_audio:
        inputs += ["-i", source_path]
        chains.append(f"[{idx}:a]{fmt},{fit}[src]")
        src_lbl, idx = "[src]", idx + 1
    if bgm_path:
        inputs += ["-stream_loop", "-1", "-i", bgm_path]
        fade_st = max(0.0, dur_sec - 0.5)
        chains.append(f"[{idx}:a]{fmt},atrim=0:{D},asetpts=PTS-STARTPTS,volume={BGM_GAIN_DB}dB,"
                      f"afade=t=in:st=0:d=0.15,afade=t=out:st={fade_st:.6f}:d=0.5,{fit}[bgm]")
        bgm_lbl, idx = "[bgm]", idx + 1
    if src_lbl and bgm_lbl:
        chains.append(f"{src_lbl}{bgm_lbl}amix=inputs=2:duration=longest:normalize=0,{lim}[aout]")
    elif src_lbl or bgm_lbl:
        chains.append(f"{src_lbl or bgm_lbl}{lim}[aout]")
    else:
        chains.append(f"anullsrc=r=48000:cl=stereo,atrim=0:{D},asetpts=PTS-STARTPTS[aout]")
    return inputs, ["-filter_complex", ";".join(chains)], ["-map", "0:v:0", "-map", "[aout]"]


def build_cover_windows(dur_sec, cover_t=None, custom_window=None):
    safe_end = max(1.0, dur_sec - 0.3)
    if custom_window and len(custom_window) == 2:
        t0 = max(0.2, min(float(custom_window[0]), safe_end - 0.6))
        t1 = min(safe_end, max(float(custom_window[1]), t0 + 0.6))
    elif cover_t is not None and 0.5 < float(cover_t) < safe_end:
        half_span = 2.5 if dur_sec >= 15.0 else 1.4
        t0 = max(0.5, float(cover_t) - half_span)
        t1 = min(safe_end, float(cover_t) + half_span)
        if t1 - t0 < 0.9:
            t0 = max(0.2, safe_end - 1.5)
            t1 = safe_end
    else:
        t0 = max(0.5, dur_sec * 0.68)
        t1 = min(safe_end, dur_sec * 0.95)
    step = (t1 - t0) / 3.0
    return [(round(t0 + k * step, 3), round(t0 + (k + 1) * step, 3)) for k in range(3)]


def score_cover_crops(comp_bgr, alpha_f, eff_a, border_mask, tech, s=4):
    hs, ws = TARGET_H // s, TARGET_W // s
    gray = cv2.cvtColor(cv2.resize(comp_bgr, (ws, hs), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    a = cv2.resize(alpha_f.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA) if alpha_f is not None else None
    pop = None
    if eff_a is not None and border_mask is not None:
        pop = (cv2.resize(eff_a, (ws, hs), interpolation=cv2.INTER_AREA) > 0.5) & \
              (cv2.resize(border_mask.astype(np.uint8), (ws, hs), interpolation=cv2.INTER_NEAREST) > 0)
    ch = COVER_H // s
    best = None
    for y in COVER_OFFSETS:
        ys = y // s
        crop_lap = lap[ys:ys + ch]
        if a is not None and np.any(a[ys:ys + ch] > 0.5):
            ca = a[ys:ys + ch] > 0.5
            rows = np.where(ca.any(axis=1))[0]
            top = rows[0] + int((rows[-1] - rows[0] + 1) * 0.35)
            eye = ca.copy()
            eye[top:] = False
            sharp = float(crop_lap[eye].var()) if eye.sum() > 50 else float(crop_lap[ca].var())
            cut_top = float(np.mean(ca[0:3]))
            cut_bottom_frac = float(a[ys + ch:].sum() / max(1.0, a.sum())) if ys + ch < hs else 0.0
        else:
            sharp, cut_top, cut_bottom_frac = float(crop_lap.var()), 0.0, 0.0
        vis_pop = float(pop[ys:ys + ch].sum() * s * s) if pop is not None else 0.0
        ear = max(0.30, 1.0 - 4.0 * cut_top)
        body = max(0.5, 1.0 - cut_bottom_frac)
        pop_mult = 0.25 + 6.0 * min(1.0, vis_pop / 60000.0)
        score = sharp * pop_mult * ear * body
        if best is None or score > best[0]:
            best = (score, y, {"score": round(score, 3), "crop_y": y, "eye_sharpness": round(sharp, 3),
                               "visible_pop_px": int(vis_pop), "top_cut_ratio": round(cut_top, 4),
                               "ear_intact_factor": round(ear, 3), "body_kept_factor": round(body, 3)})
    return best


def atomic_promote(staged_pairs, require_all=False):
    if require_all:
        missing = [src for src, _ in staged_pairs if not os.path.exists(src)]
        if missing:
            raise RuntimeError(f"[DELIVERY-ABORT] Incomplete deliverable set, nothing promoted. Missing: {missing}")
    for src, dst in staged_pairs:
        if not os.path.exists(src):
            continue
        tmp_dst = f"{dst}.tmp.{os.getpid()}"
        shutil.copy2(src, tmp_dst)
        os.replace(tmp_dst, dst)
