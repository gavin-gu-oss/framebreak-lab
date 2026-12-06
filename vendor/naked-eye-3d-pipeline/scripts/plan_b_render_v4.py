#!/usr/bin/env python3
"""
Plan B v4.9.0 Formal Production Naked-Eye 3D Renderer (NVIDIA L4 minimum; A100 fallback; T4 banned)

v4.9.0 = Formal direct-delivery production policy (2026-11-30): CLI defaults to direct finished-video output
         (--no-export-review-sheets); full-frame numbered review sheets & suspect triptychs are generated on demand
         (--export-review-sheets) only when a finished video fails visual review.

v4.7.0 = 6-module pipeline/ architecture + standard/premium profiles + BiRefNet full-frame independent cross-check
         (Stage 3.5) + torchvision native RAFT optical-flow temporal audit + 12D S/A/B/C/D veto-first scorecard +
         --auto-repair closed loop with rollback & SAM2 lazy anomaly relocator + on-demand depth + pop_region.
v4.6.0 = Technique consolidation (A / F1 / F2 only) + 100% all-frame QC & numbered review sheets + frame-indexed
         targeted repair (frame_fixes.json / --patch-frames / --export-review-cache) + -16 LUFS audio loudnorm.
v4.5.0 = Stage-isolated subprocess architecture + streaming disk-cached matte + Colab Python 3.13 root-cause fixes:
  1. Colab Python 3.13 dependency fixes (real root cause of v4.4.0 Stage 3 failures):
     - ensure_dependencies checks packages via importlib.util.find_spec (no premature __import__ into sys.modules)
       and installs missing packages together, eliminating the omegaconf 2.4.0 (in-memory) vs 2.3.0 (on-disk)
       ModuleNotFoundError (`omegaconf.vendor.antlr4.LL1Analyzer`) when hydra-core downgrades omegaconf.
     - Clones pinned MatAnyone2 (0079197) and MatAnyone (e5ddc53) pure-Python repos directly and adds them to
       sys.path / PYTHONPATH (bypassing fragile pip --no-deps / hatchling builds); preserves both install and
       import tracebacks separately.
     - Verifies OmegaConf `${...}` interpolation in a fresh subprocess and auto-repairs if broken.
  2. Stage-level subprocess isolation + streaming disk-cached lossless PNG matte (zero quality loss, O(1) RAM/VRAM):
     - Stage 1 (prepare / batched RealESRGAN_x2plus FP16), Stage 2 (BiRefNet 1024 FP16), Stage 3 (full-clip
       continuous streaming MatAnyone2/1 writing lossless pha/00000.png.. directly to disk with zero full-clip RAM
       buffer), Stage 4 (Video-Depth-Anything at max_res=960 computing only compact stage4_depth.json curves), and
       Stage 5 (lightweight 1-frame-at-a-time 1080P compositing, audio mix, cover scoring, hard QC, atomic delivery)
       each run in an isolated child subprocess so the OS reclaims 100% of RAM, VRAM and allocator fragmentation
       between stages while preserving full-clip temporal continuity (no 50-frame chunk seams).
     - Silent fallback to memory-heavy upstream MatAnyone.process_video is disabled by default (opt-in via
       --allow-upstream-matting-fallback).
     - Stage-level disk cache ({cache_dir}/{ep}/) keyed by source SHA-256 and stage inputs enables fast resume on
       failure without re-running completed GPU stages; cleaned on success unless --keep-cache is passed.
  3. Observability:
     - Live unbuffered subprocess output streaming (no swallowed Colab logs) + built-in 5-second ResourceMonitor
       logging RAM, GPU VRAM/util and disk headroom to resource_monitor.txt and recording peaks in the manifest.

v4.4.0: real-clip preflight, real frame-count & pop-out QC, complete audio graph, one-layer RGBA overlays,
        streaming MatAnyone, dynamic 3:4 cover scoring, batch resilience & render-key reuse.
v4.3.0: lossless matte, foreground decontamination, gentle matte refinement, pop hysteresis, SR shimmer control.
v4.1.x / v4.2.0: aligned mattes, hard QC + atomic delivery, source revision resolve, cover scoring, pinned deps.
"""
import argparse
import datetime
import gc
import glob
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.request
from fractions import Fraction

import cv2
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipeline.config import (  # noqa: E402
    DEFAULT_DIMENSION_WEIGHTS,
    DEFAULT_GRADE_THRESHOLDS,
    DEFAULT_POP_TRIGGER,
    DEFAULT_VETO_THRESHOLDS,
    DEFAULT_Z_BY_TECH,
    KNOWN_PRESETS,
    PIPELINE_VERSION,
    POP_TRIGGERS,
    RUN_MODES,
    TARGET_H,
    TARGET_W,
    VALID_POP_REGIONS,
    VALID_TECHS,
    load_model_lock,
    load_profile,
    resolve_pinned_deps,
    should_skip_depth_stage,
    verify_file_sha256,
)
from pipeline.delivery import (  # noqa: E402
    BGM_GAIN_DB,
    COVER_H,
    COVER_OFFSETS,
    LIMITER_DB,
    MAX_TRUE_PEAK_DBTP,
    TARGET_LRA,
    TARGET_LUFS,
    TARGET_TP_DB,
    atomic_promote,
    build_audio_args,
    build_cover_windows,
    pick_bgm_track,
    score_cover_crops,
)
from pipeline.matting import (  # noqa: E402
    BIREFNET_VERIFY_BATCH,
    SAM2_DEFAULT_MODEL,
    compare_matte_vs_reference,
    sam2_relocate_frame,
    stage35_birefnet_verify,
    unload_repair_models,
)
from pipeline.overlays import (  # noqa: E402
    F1_SCREEN,
    F2_WINDOW,
    build_pop_region_mask,
    build_static_overlay,
    composite_depth_3d,
    estimate_foreground,
    get_frame_border_mask,
    make_phone_bezel_overlay,
    make_viewfinder_overlay,
    overlay_for_frame,
)
from pipeline.qc import (  # noqa: E402
    FLOW_H,
    FLOW_W,
    FRAME_QC_THRESHOLDS,
    MAX_SUSPECT_TRIPTYCHS,
    REVIEW_SHEET_COLS,
    REVIEW_SHEET_ROWS,
    REVIEW_THUMB_H,
    REVIEW_THUMB_W,
    OpticalFlowEngine,
    analyze_frame_qc,
    build_all_frame_review_sheets,
    export_suspect_triptych,
    score_frame_12d,
    summarize_frame_qc,
)
from pipeline.repair import (  # noqa: E402
    GPU_FIX_ACTIONS,
    REVIEW_CACHE_DIRNAME,
    VALID_FIX_ACTIONS,
    append_repair_history,
    apply_frame_comp_fixes,
    evaluate_repair_acceptance,
    export_review_cache,
    load_frame_fixes,
    merge_anomaly_spans,
    parse_frame_spec,
    plan_auto_repair_actions,
)
from pipeline import repair as _repair_mod  # noqa: E402

DEFAULT_BASE_DIR = "/content/drive/MyDrive/小红书视频工作流/裸眼3D大系列-第一批25条"
DEFAULT_BGM_DIR = "/content/drive/MyDrive/小红书视频工作流/_BGM库"
WORK_DIR = "/content/planb_work"
CACHE_ROOT_DIR = None             # defaults to os.path.join(WORK_DIR, "cache")
VDA_DIR = "/content/Video-Depth-Anything"
MATANYONE2_DIR = os.environ.get("PLANB_MATANYONE2_DIR", "/content/MatAnyone2")
MATANYONE1_DIR = os.environ.get("PLANB_MATANYONE1_DIR", "/content/MatAnyone")
WEIGHTS_DIR = "/content/weights"
LOGS_SUBDIR = "_logs"
BATCH_STATE_FILE = "_planb_batch_state.json"
VDA_MAX_RES = 960                 # exact half-res 540x960 for 9:16 portrait (short side >= 518 ViT input, ~44% less RAM than 1280)
SR_BATCH_SIZE = 4                 # batched Real-ESRGAN FP16 inference on L4/A100 (falls back to 1 on OOM)

# ---- render tunables (planb_config.json keys in brackets) -------------------------------------------------
DEFAULT_SR_STRENGTH = 0.70        # [sr_strength] 0 = no Real-ESRGAN at all, 1 = raw Real-ESRGAN
POP_ON_MARGIN = 0.02              # pop out when subject depth >= z_frame + margin
POP_OFF_MARGIN = 0.05             # retreat (only if allowed) when depth <= z_frame - margin ...
POP_RETREAT_HOLD_SEC = 1.0        # ... for at least this long
POP_MIN_DWELL_SEC = 0.5           # minimum time between two state changes
POP_RAMP_SEC = 0.12               # [pop_ramp_sec] fade length; short so the frame line barely shows through
BORDER_TOUCH_PX = 800             # subject pixels on the frame that count as "touching" (border_touch trigger)
MAX_POP_TRANSITIONS = 2           # hard QC: pop out once, optionally retreat once
QC_POP_FRAME_PX = 1500            # [qc_min_pop_frame_px] subject pixels over the frame for a frame to count
QC_MIN_POP_PEAK_PX = 4000         # [qc_min_pop_px] peak visible pop-out area
QC_MIN_POP_SEC = 0.5              # [qc_min_pop_sec] longest continuous visible pop-out
N_WARMUP = 10                     # MatAnyone defaults (process_video): n_warmup, r_erode, r_dilate
R_ERODE = 10
R_DILATE = 10

# P1-5: pinned upstream commits / tags. Hugging Face weight refs are env-pinnable; the resolved commit is
# always written to the manifest so an unpinned "main" can be locked from a verified run.
MODEL_LOCK = load_model_lock()
PINNED_DEPS = resolve_pinned_deps(MODEL_LOCK)

# Single source of truth for pip pins (requirements.txt mirrors this list).
PINNED_PIP_PKGS = [
    ("spandrel", "spandrel>=0.3.4,<0.5.0"),
    ("timm", "timm>=0.9.16,<1.1.0"),
    ("kornia", "kornia>=0.7.2,<0.9.0"),
    ("transformers", "transformers>=4.40.0,<5.0.0"),
    ("einops", "einops>=0.7.0,<0.9.0"),
    ("omegaconf", "omegaconf>=2.3.0,<2.4.0"),
    ("hydra", "hydra-core>=1.3.2,<1.4.0"),
    ("imageio", "imageio>=2.31.0,<3.0.0"),
    ("imageio_ffmpeg", "imageio-ffmpeg>=0.4.9,<1.0.0"),
    ("huggingface_hub", "huggingface-hub>=0.23.0,<2.0.0"),
    ("safetensors", "safetensors>=0.4.0,<1.0.0"),
    ("tqdm", "tqdm>=4.65.0,<5.0.0"),
    ("scipy", "scipy>=1.10.0,<2.0.0"),
    ("matplotlib", "matplotlib>=3.7.0,<4.0.0"),
]

ESRGAN_PATH = os.path.join(WEIGHTS_DIR, "RealESRGAN_x2plus.pth")

GPU_NAME = "UNINITIALIZED"
VRAM_GB = 0.0
DEVICE = None

_ELLIPSE = {k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)) for k in (7, 21, 31)}


# =========================================================================================================
# Environment
# =========================================================================================================
def _get_host_ram_gb():
    try:
        return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
    except Exception:
        return None


def verify_gpu_runtime():
    """Enforce CUDA GPU presence and L4/A100 class VRAM & RAM (T4 16GB/12.7GB RAM banned due to OOM)."""
    global GPU_NAME, VRAM_GB, DEVICE
    import torch

    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    assert torch.cuda.is_available(), "ABORT: No CUDA GPU detected! Silent CPU downgrade is strictly forbidden."
    GPU_NAME = torch.cuda.get_device_name(0)
    VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    ram_gb = _get_host_ram_gb()
    ram_info = f", {ram_gb:.1f} GB Host RAM" if ram_gb is not None else ""
    print(f"[PROOF][GPU] {GPU_NAME} ({VRAM_GB:.1f} GB VRAM{ram_info})", flush=True)
    assert "T4" not in GPU_NAME.upper() and VRAM_GB >= 22.0, (
        f"ABORT: Unsupported GPU {GPU_NAME} ({VRAM_GB:.1f} GB VRAM). NVIDIA L4 is the minimum; "
        "Colab T4 (16GB VRAM / 12.7GB RAM) is banned. Use A100 ONLY after verifying L4 is unavailable twice."
    )
    if ram_gb is not None:
        assert ram_gb >= 20.0, f"ABORT: Insufficient Host RAM ({ram_gb:.1f} GB < 20 GB). Use Colab L4 (53GB RAM)."
    DEVICE = torch.device("cuda")
    return GPU_NAME, VRAM_GB


def free_vram():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass


def sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_git_head_sha(repo_dir):
    try:
        return subprocess.check_output(["git", "-C", repo_dir, "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def get_ffmpeg_version():
    try:
        out = subprocess.check_output(["ffmpeg", "-version"], text=True, stderr=subprocess.DEVNULL)
        return out.splitlines()[0].strip() if out else None
    except Exception:
        return None


def run_cmd(cmd, cwd=None, env=None):
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def run_cmd_stream(cmd, cwd=None, env=None):
    """Run subprocess streaming merged stdout/stderr line by line to sys.stdout (never swallowed in Colab)."""
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
    finally:
        proc.stdout.close()
    rc = proc.wait()
    if rc != 0:
        if rc < 0 or rc == 137:
            sig = -rc if rc < 0 else 9
            print(f"[ERROR][SUBPROCESS-KILLED] Process killed by signal {sig} (rc={rc}; possible OS OOM killer — check resource_monitor.txt).", flush=True)
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


def _sample_resources(work_dir=WORK_DIR):
    """Sample host RAM (MB), GPU VRAM/util (MB/%), and disk headroom (GB). Best-effort, never raises."""
    ram_used = ram_avail = ram_total = None
    try:
        if os.path.exists("/proc/meminfo"):
            mi = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        mi[parts[0].rstrip(":")] = int(parts[1])
            if "MemTotal" in mi:
                ram_total = round(mi["MemTotal"] / 1024.0, 1)
                avail_kb = mi.get("MemAvailable", mi.get("MemFree", 0))
                ram_avail = round(avail_kb / 1024.0, 1)
                ram_used = round((mi["MemTotal"] - avail_kb) / 1024.0, 1)
    except Exception:
        pass
    vram_used = vram_total = gpu_util = None
    try:
        if shutil.which("nvidia-smi"):
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, text=True, timeout=3,
            ).strip().splitlines()[0]
            parts = [p.strip() for p in out.split(",")]
            if len(parts) >= 3:
                vram_used, vram_total, gpu_util = float(parts[0]), float(parts[1]), float(parts[2])
    except Exception:
        pass
    disk_avail_gb = None
    try:
        check_path = work_dir if os.path.exists(work_dir) else os.path.dirname(work_dir) or "/"
        if os.path.exists(check_path):
            du = shutil.disk_usage(check_path)
            disk_avail_gb = round(du.free / (1024 ** 3), 2)
    except Exception:
        pass
    return {
        "ram_used_mb": ram_used,
        "ram_avail_mb": ram_avail,
        "ram_total_mb": ram_total,
        "vram_used_mb": vram_used,
        "vram_total_mb": vram_total,
        "gpu_util_pct": gpu_util,
        "disk_avail_gb": disk_avail_gb,
    }


class ResourceMonitor:
    """Background probe writing RAM / VRAM / Disk watermarks every interval_sec to resource_monitor.txt."""

    def __init__(self, log_path=None, interval_sec=5.0, work_dir=WORK_DIR):
        self.log_path = log_path
        self.interval_sec = float(interval_sec)
        self.work_dir = work_dir
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._stage = "init"
        self._thread = None
        self.peak_ram_used_mb = None
        self.peak_vram_used_mb = None
        self.samples = 0

    def set_stage(self, label):
        with self._lock:
            self._stage = str(label)

    def _record_once(self):
        s = _sample_resources(self.work_dir)
        with self._lock:
            stage = self._stage
            if s["ram_used_mb"] is not None:
                self.peak_ram_used_mb = max(self.peak_ram_used_mb or 0.0, s["ram_used_mb"])
            if s["vram_used_mb"] is not None:
                self.peak_vram_used_mb = max(self.peak_vram_used_mb or 0.0, s["vram_used_mb"])
            self.samples += 1
        if self.log_path:
            ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            ram_s = (f"RAM used={s['ram_used_mb']:.0f}MB avail={s['ram_avail_mb']:.0f}MB/{s['ram_total_mb']:.0f}MB"
                     if s["ram_used_mb"] is not None else "RAM=n/a")
            gpu_s = (f"GPU util={s['gpu_util_pct']:.0f}% vram={s['vram_used_mb']:.0f}/{s['vram_total_mb']:.0f}MB"
                     if s["vram_used_mb"] is not None else "GPU=n/a")
            disk_s = f"DISK avail={s['disk_avail_gb']:.2f}GB" if s["disk_avail_gb"] is not None else "DISK=n/a"
            line = f"{ts} | stage={stage} | {ram_s} | {gpu_s} | {disk_s}\n"
            try:
                os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(line)
                    f.flush()
                    os.fsync(f.fileno())
            except Exception:
                pass
        return s

    def start(self):
        if self._thread is not None:
            return self
        self._stop.clear()
        self._record_once()

        def _loop():
            while not self._stop.wait(self.interval_sec):
                self._record_once()

        self._thread = threading.Thread(target=_loop, name="planb-resource-monitor", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_sec))
            self._thread = None
        self._record_once()

    def summary(self):
        return {
            "peak_ram_used_mb": round(self.peak_ram_used_mb, 1) if self.peak_ram_used_mb is not None else None,
            "peak_vram_used_mb": round(self.peak_vram_used_mb, 1) if self.peak_vram_used_mb is not None else None,
            "samples": self.samples,
            "monitor_log": self.log_path,
        }


def hf_resolved_sha(repo_id, revision="main"):
    """Commit sha a Hugging Face ref resolves to (recorded in the manifest); None when offline."""
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(repo_id, revision=revision).sha
    except Exception:
        return None


def _cv2_read_video_compat(
    filename,
    start_pts=0,
    end_pts=None,
    pts_unit="pts",
    output_format="THWC",
    **kwargs,
):
    """
    Drop-in replacement for torchvision.io.read_video (removed in torchvision >= 0.24/0.26).
    Uses OpenCV to decode RGB uint8 frames without downgrading Colab's preinstalled PyTorch/CUDA stack.
    Returns (vframes, aframes, info) matching torchvision.io.read_video.
    """
    import torch

    cap = cv2.VideoCapture(str(filename))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video via OpenCV read_video shim: {filename}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0.0:
        fps = 24.0
    start_val = float(start_pts) if start_pts is not None else 0.0
    end_val = float(end_pts) if end_pts is not None else None

    frames = []
    idx = 0
    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        pos = (idx / fps) if pts_unit == "sec" else float(idx)
        if pos >= start_val and (end_val is None or pos <= end_val):
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        idx += 1
        if end_val is not None and pos > end_val:
            break
    cap.release()

    if frames:
        arr = np.stack(frames, axis=0)
        del frames
        vframes = torch.from_numpy(arr)
    else:
        vframes = torch.empty((0, 0, 0, 3), dtype=torch.uint8)

    fmt = str(output_format or "THWC").upper()
    if fmt == "TCHW":
        vframes = vframes.permute(0, 3, 1, 2)
    elif fmt != "THWC":
        raise ValueError(f"Unsupported output_format: {output_format!r} (expected 'THWC' or 'TCHW')")
    aframes = torch.empty((0, 0), dtype=torch.float32)
    return vframes, aframes, {"video_fps": fps}


def ensure_torchvision_read_video_compat(tv_io_module=None):
    """Install the OpenCV read_video shim if torchvision.io.read_video is missing. Returns True if patched."""
    if tv_io_module is None:
        import torchvision
        import torchvision.io as _tv_io
        tv_io_module = _tv_io
        tv_ver = getattr(torchvision, "__version__", "unknown")
    else:
        tv_ver = "injected"
    if hasattr(tv_io_module, "read_video") and callable(getattr(tv_io_module, "read_video")):
        return False
    setattr(tv_io_module, "read_video", _cv2_read_video_compat)
    print(f"[PROOF][COMPAT] Patched missing torchvision.io.read_video with OpenCV shim (torchvision={tv_ver}).", flush=True)
    return True


def _import_check(module_name):
    """Returns (ok, traceback_text)."""
    try:
        __import__(module_name)
        return True, None
    except Exception:
        return False, traceback.format_exc()


def _spec_exists(module_name):
    """Check if module exists on disk WITHOUT importing it into sys.modules."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:
        return False


def _installed_dist_version(dist_name):
    try:
        return importlib.metadata.version(dist_name)
    except Exception:
        return None


def _purge_modules(prefixes):
    for name in list(sys.modules.keys()):
        if any(name == p or name.startswith(p + ".") for p in prefixes):
            sys.modules.pop(name, None)
    importlib.invalidate_caches()


def _extra_python_paths():
    paths = []
    for d, pkg in ((MATANYONE2_DIR, "matanyone2"), (MATANYONE1_DIR, "matanyone")):
        if d and os.path.isdir(os.path.join(d, pkg)):
            paths.append(d)
    return paths


def configure_matanyone_paths():
    """Ensure cloned MatAnyone2 / MatAnyone pure-Python repos are importable without hatchling wheel builds."""
    added = []
    for d in reversed(_extra_python_paths()):
        if d not in sys.path:
            sys.path.insert(0, d)
            added.append(d)
    return added


def _subprocess_env_with_repos():
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    extra = _extra_python_paths()
    if extra:
        prev = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join(extra + ([prev] if prev else []))
    return env


def _ensure_git_repo(repo_url, ref, target_dir):
    """Clone (if missing) and checkout an exact pinned commit SHA or tag."""
    if not os.path.isdir(os.path.join(target_dir, ".git")):
        if os.path.exists(target_dir):
            shutil.rmtree(target_dir)
        run_cmd(["git", "clone", repo_url, target_dir])
    else:
        subprocess.run(["git", "-C", target_dir, "fetch", "--all", "--tags"], check=False)
    run_cmd(["git", "-C", target_dir, "checkout", ref])


def _subprocess_import_check(module_name, extra_code=""):
    """Verify import (and optional smoke snippet) in a fresh Python subprocess so sys.modules never lies."""
    code = f"import {module_name}\n{extra_code}"
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=_subprocess_env_with_repos(),
        text=True,
        capture_output=True,
        check=False,
    )
    if res.returncode == 0:
        return True, None
    err = (res.stderr or res.stdout or f"exit_code={res.returncode}").strip()
    return False, err


def verify_omegaconf_interpolation():
    """Check OmegaConf `${...}` interpolation works in a fresh process (catches Colab Python 3.13 antlr4 mismatch)."""
    return _subprocess_import_check(
        "omegaconf",
        "from omegaconf import OmegaConf; c = OmegaConf.create({'a': 256, 'b': '${a}'}); assert c.b == 256",
    )


INSTALL_LOG = {}


def ensure_dependencies(matting_engine="matanyone2"):
    # v4.5: Check installed packages via find_spec (WITHOUT importing them into sys.modules!) and install all
    # missing specs in ONE pip invocation. This fixes the Colab Python 3.13 crash where importing preinstalled
    # omegaconf 2.4.0 before `pip install hydra-core` downgraded omegaconf to 2.3.0 on disk while leaving 2.4.0
    # in memory (ModuleNotFoundError: No module named 'omegaconf.vendor.antlr4.LL1Analyzer').
    missing_specs = []
    for mod, spec in PINNED_PIP_PKGS:
        if not _spec_exists(mod):
            missing_specs.append(spec)
    oc_ver = _installed_dist_version("omegaconf")
    if oc_ver and oc_ver.startswith("2.4") and any("hydra-core" in s for s in missing_specs):
        # Keep omegaconf & hydra-core aligned in a single pip resolution pass
        oc_spec = next(spec for mod, spec in PINNED_PIP_PKGS if mod == "omegaconf")
        if oc_spec not in missing_specs:
            missing_specs.append(oc_spec)
    if missing_specs:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", *missing_specs])
        _purge_modules(["omegaconf", "hydra", "antlr4"])

    # Verify OmegaConf interpolation in a clean subprocess; auto-repair if Colab's wheel is broken.
    oc_ok, oc_err = verify_omegaconf_interpolation()
    if not oc_ok:
        print(f"[WARN][DEPS] OmegaConf interpolation check failed ({oc_err}); reinstalling omegaconf + antlr4...", flush=True)
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall",
                 "omegaconf>=2.3.0,<2.4.0", "antlr4-python3-runtime==4.9.3"])
        _purge_modules(["omegaconf", "hydra", "antlr4"])
        oc_ok, oc_err = verify_omegaconf_interpolation()
    INSTALL_LOG["omegaconf_interpolation"] = {"import_ok": oc_ok, "traceback": oc_err}
    print(f"[PROOF][DEPS] omegaconf interpolation: {'OK' if oc_ok else 'FAILED'}", flush=True)
    if not oc_ok:
        raise RuntimeError(f"OmegaConf interpolation broken even after reinstall:\n{oc_err}")

    # MatAnyone2 / MatAnyone are 100% pure Python. Clone pinned commits directly into MATANYONE2_DIR /
    # MATANYONE1_DIR and add to sys.path / PYTHONPATH, avoiding hatchling/pip --no-deps failures on Python 3.13.
    ensure_torchvision_read_video_compat()
    repos = [("matanyone", "matanyone1", MATANYONE1_DIR)]
    if matting_engine == "matanyone2":
        repos.insert(0, ("matanyone2", "matanyone2", MATANYONE2_DIR))
    for mod, key, target_dir in repos:
        clone_err = None
        pinned_ref = PINNED_DEPS[key + "_ref"]
        cur_sha = get_git_head_sha(target_dir) if os.path.isdir(os.path.join(target_dir, ".git")) else None
        if not os.path.isdir(os.path.join(target_dir, mod)) or not (cur_sha and cur_sha.startswith(pinned_ref)):
            try:
                _ensure_git_repo(PINNED_DEPS[key + "_repo"], pinned_ref, target_dir)
            except Exception:
                clone_err = traceback.format_exc()
        configure_matanyone_paths()
        ok, import_err = _subprocess_import_check(mod)
        if not ok and clone_err is None:
            # Last-resort fallback to pip --no-deps if git tree layout ever differed
            try:
                run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                         f"git+{PINNED_DEPS[key + '_repo']}@{PINNED_DEPS[key + '_ref']}"])
                ok, import_err = _subprocess_import_check(mod)
            except Exception:
                clone_err = traceback.format_exc()
        combined_err = "\n\n".join(x for x in (clone_err, import_err) if x) or None
        INSTALL_LOG[mod] = {
            "import_ok": ok,
            "repo_dir": target_dir if os.path.isdir(os.path.join(target_dir, mod)) else None,
            "git_sha": get_git_head_sha(target_dir) if os.path.isdir(target_dir) else None,
            "clone_error": clone_err,
            "import_error": import_err,
            "traceback": combined_err,
        }
        print(f"[PROOF][DEPS] import {mod}: {'OK' if ok else 'FAILED'} (dir={INSTALL_LOG[mod]['repo_dir']})", flush=True)
        if not ok:
            print(combined_err, flush=True)

    if not os.path.exists(VDA_DIR):
        run_cmd(["git", "clone", "--depth", "1", "--branch", PINNED_DEPS["vda_ref"], PINNED_DEPS["vda_repo"], VDA_DIR])
    else:
        subprocess.run(["git", "-C", VDA_DIR, "fetch", "--tags", "--depth", "1", "origin", PINNED_DEPS["vda_ref"]], check=False)
        subprocess.run(["git", "-C", VDA_DIR, "checkout", PINNED_DEPS["vda_ref"]], check=False)
    vda_ckpt_dir = os.path.join(VDA_DIR, "checkpoints")
    os.makedirs(vda_ckpt_dir, exist_ok=True)
    vda_ckpt = os.path.join(vda_ckpt_dir, "video_depth_anything_vits.pth")
    if not os.path.exists(vda_ckpt):
        url = f"https://huggingface.co/{PINNED_DEPS['vda_hf']}/resolve/{PINNED_DEPS['vda_hf_rev']}/video_depth_anything_vits.pth"
        print("[INFO] Downloading Video-Depth-Anything-Small weights...", flush=True)
        urllib.request.urlretrieve(url, vda_ckpt)


# =========================================================================================================
# Source preflight
# =========================================================================================================
def _parse_rate(rate_str):
    if not rate_str or rate_str in ("0/0", "N/A"):
        return None
    try:
        return float(Fraction(rate_str))
    except Exception:
        try:
            return float(rate_str)
        except Exception:
            return None


def probe_video(path, count_frames=True):
    """ffprobe facts of a clip: width, height, fps, frames (counted packets), duration, audio, rotation."""
    entries = "format=duration:stream=index,codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,pix_fmt,sample_rate,channels:stream_tags=rotate:stream_side_data=rotation"
    cmd = ["ffprobe", "-v", "error"]
    if count_frames:
        cmd += ["-count_packets"]
        entries = entries.replace("stream=index", "stream=index,nb_read_packets")
    cmd += ["-show_entries", entries, "-of", "json", path]
    probe = json.loads(subprocess.check_output(cmd).decode())
    streams = probe.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    rotation = 0
    if v:
        rotation = int(float((v.get("tags") or {}).get("rotate", 0) or 0))
        for sd in v.get("side_data_list", []) or []:
            if "rotation" in sd:
                rotation = int(float(sd["rotation"]))
    fps = (_parse_rate(v.get("avg_frame_rate")) or _parse_rate(v.get("r_frame_rate"))) if v else None
    return {
        "has_video": v is not None,
        "codec": v.get("codec_name") if v else None,
        "width": v.get("width") if v else None,
        "height": v.get("height") if v else None,
        "pix_fmt": v.get("pix_fmt") if v else None,
        "fps": round(fps, 4) if fps else None,
        "r_fps": _parse_rate(v.get("r_frame_rate")) if v else None,
        "frames": int(v["nb_read_packets"]) if v and v.get("nb_read_packets") not in (None, "N/A") else None,
        "duration_sec": float(probe.get("format", {}).get("duration")) if probe.get("format", {}).get("duration") else None,
        "has_audio": a is not None,
        "audio_sample_rate": int(a["sample_rate"]) if a and a.get("sample_rate") else None,
        "audio_channels": int(a["channels"]) if a and a.get("channels") else None,
        "rotation": rotation,
    }


def decode_check(path, n_frames):
    """Decodes the first and the last frame. Returns (ok, message)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return False, "cannot open"
    ok0, f0 = cap.read()
    if not ok0 or f0 is None:
        cap.release()
        return False, "first frame unreadable"
    if n_frames and n_frames > 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, n_frames - 1)
        ok1, f1 = cap.read()
        if not ok1 or f1 is None:
            cap.release()
            return False, "last frame unreadable"
    cap.release()
    return True, "ok"


def check_source_against_config(probe, cfg):
    """Pure (unit-tested). Returns (errors, warnings) for the real clip vs planb_config.json target specs."""
    errors, warnings = [], []
    if not probe.get("has_video"):
        errors.append("no_video_stream")
        return errors, warnings
    if not probe.get("frames"):
        errors.append("frame_count_unreadable")
    if not probe.get("fps"):
        errors.append("fps_unreadable")
    if probe.get("r_fps") and probe.get("fps") and abs(probe["r_fps"] - probe["fps"]) > 0.05:
        warnings.append(f"variable_frame_rate:avg={probe['fps']}_r={probe['r_fps']}")
    if probe.get("rotation"):
        warnings.append(f"rotation_metadata:{probe['rotation']}")
    w, h = probe.get("width"), probe.get("height")
    if w and h and w > h * 0.9:
        errors.append(f"not_portrait:{w}x{h}")
    exp_dur = cfg.get("expected_duration_sec")
    if exp_dur is not None and probe.get("frames") and probe.get("fps"):
        real = probe["frames"] / probe["fps"]
        if abs(real - float(exp_dur)) > 0.25:
            errors.append(f"config_duration_conflict:config={exp_dur}s_source={real:.2f}s")
    exp_fps = cfg.get("expected_fps")
    if exp_fps is not None and probe.get("fps") and abs(float(exp_fps) - probe["fps"]) > 0.05:
        errors.append(f"config_fps_conflict:config={exp_fps}_source={probe['fps']}")
    if not probe.get("has_audio"):
        warnings.append("no_source_audio(BGM-only or silent mix)")
    return errors, warnings


# =========================================================================================================
# Episode discovery / config
# =========================================================================================================
def discover_episode_dir(base_dir, ep):
    exact = os.path.join(base_dir, ep)
    if os.path.isdir(exact):
        return exact
    for m in sorted(glob.glob(os.path.join(base_dir, f"{ep}-*"))):
        if os.path.isdir(m):
            return m
    raise FileNotFoundError(f"No folder found for episode '{ep}' under '{base_dir}'")


def _revision_sort_key(filename):
    """Sort approved raw clip candidates: highest -R<N> first, then unversioned 初版成片.mp4."""
    m = re.search(r"-R(\d+)\.mp4$", filename, re.IGNORECASE)
    if m:
        return (1, int(m.group(1)), filename)
    return (0, 0, filename)


def resolve_source_video(ep, fdir, cfg=None, cli_source_override=None):
    """
    P0-3: Deterministically resolve the approved raw source video.
    Priority: CLI --source-video > planb_config.json `source_video` > `source_revision` (e.g. "R5")
              > highest `{ep}-初版成片-R*.mp4` > `{ep}-初版成片.mp4`.
    Returns (abs_path, selection_reason, all_candidates_basenames).
    """
    raw_pattern = re.compile(rf"^{re.escape(ep)}-初版成片(?:-R\d+)?\.mp4$", re.IGNORECASE)
    candidates = sorted([fn for fn in os.listdir(fdir) if raw_pattern.match(fn)], key=_revision_sort_key, reverse=True)

    if cli_source_override:
        p = cli_source_override if os.path.isabs(cli_source_override) else os.path.join(fdir, cli_source_override)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"[{ep}] CLI --source-video not found: {p}")
        return p, "cli_override", candidates

    if cfg and cfg.get("source_video"):
        sv = cfg["source_video"]
        p = sv if os.path.isabs(sv) else os.path.join(fdir, sv)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"[{ep}] planb_config.json source_video not found: {p} (available raw clips: {candidates})")
        return p, "planb_config.json", candidates

    if cfg and cfg.get("source_revision"):
        rev = str(cfg["source_revision"]).upper().lstrip("-")
        fn = f"{ep}-初版成片.mp4" if rev in ("R0", "BASE", "") else f"{ep}-初版成片-{rev}.mp4"
        p = os.path.join(fdir, fn)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"[{ep}] planb_config.json source_revision={rev} not found: {fn} (available: {candidates})")
        return p, f"planb_config.json:{rev}", candidates

    if candidates:
        chosen = os.path.join(fdir, candidates[0])
        reason = "auto_highest_revision" if re.search(r"-R\d+\.mp4$", candidates[0], re.IGNORECASE) else "auto_default_raw"
        return chosen, reason, candidates

    raise FileNotFoundError(f"[{ep}] No approved raw clip found matching '{ep}-初版成片[-R*].mp4' in '{fdir}'.")


def _doc_tech_hint(fdir):
    """Reads production notes ONLY to warn about conflicts among active v4.6.0 techs (A/F1/F2)."""
    for doc_p in sorted(glob.glob(os.path.join(fdir, "*.md")) + glob.glob(os.path.join(fdir, "*.txt"))):
        try:
            with open(doc_p, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
        except Exception:
            continue
        for pat, tech in ((r"手法\s*F2|四角取景框", "F2"), (r"手法\s*F1|手法\s*F\b|手机圆角框", "F1"),
                          (r"手法\s*A\b|上下纯黑", "A")):
            if re.search(pat, txt):
                return tech, os.path.basename(doc_p)
    return None, None


def resolve_episode_spec(ep, fdir, cli_source_override=None):
    """
    Episode spec from planb_config.json > built-in presets. Production notes (.md/.txt) are NOT parsed for
    parameters any more (they caused e.g. 10 s clips to be checked as 20 s); a differing tech in the notes is only
    reported as a warning. expected_duration_sec / expected_fps default to the real clip at preflight.
    """
    cfg_path = os.path.join(fdir, "planb_config.json")
    cfg = {}
    config_source = "preset_or_default"
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        config_source = "planb_config.json"

    preset_tech, preset_z, preset_cover_t, _ = KNOWN_PRESETS.get(ep, ("A", 0.50, 8.2, 10.0))
    tech = str(cfg.get("tech") or preset_tech).upper()
    if tech not in VALID_TECHS:
        raise ValueError(f"[{ep}] Unknown tech '{tech}' (valid: {VALID_TECHS})")
    warnings = []
    doc_tech, doc_name = _doc_tech_hint(fdir)
    if doc_tech and doc_tech != tech:
        warnings.append(f"notes_tech_conflict:{doc_name}_says_{doc_tech}_render_uses_{tech}")

    pop_t = float(cfg["pop_t"]) if cfg.get("pop_t") is not None else None
    pop_frame_start = int(cfg["pop_frame_start"]) if cfg.get("pop_frame_start") is not None else None
    pop_frame_end = int(cfg["pop_frame_end"]) if cfg.get("pop_frame_end") is not None else None
    if pop_frame_start is not None:
        trigger = "frame_range"
    elif pop_t is not None:
        trigger = "manual"
    else:
        trigger = str(cfg.get("pop_trigger", DEFAULT_POP_TRIGGER))
    if trigger not in POP_TRIGGERS + ("manual",):
        raise ValueError(f"[{ep}] Unknown pop_trigger '{trigger}' (valid: {POP_TRIGGERS} or pop_t)")
    pop_region = str(cfg.get("pop_region", "all")).strip().lower()
    if pop_region not in VALID_POP_REGIONS:
        raise ValueError(f"[{ep}] Unknown pop_region '{pop_region}' (valid: {VALID_POP_REGIONS})")

    source_video, source_reason, source_candidates = resolve_source_video(ep, fdir, cfg=cfg, cli_source_override=cli_source_override)
    if len(source_candidates) > 1 and source_reason.startswith("auto"):
        warnings.append(f"multiple_revisions_auto_selected:{os.path.basename(source_video)}(set source_revision)")

    return {
        "episode": ep,
        "folder": fdir,
        "config": cfg,
        "config_source": config_source,
        "tech": tech,
        "manual_z": float(cfg["z_thresh"]) if cfg.get("z_thresh") is not None else None,
        "default_z": DEFAULT_Z_BY_TECH.get(tech, preset_z),
        "cover_t": float(cfg["cover_t"]) if cfg.get("cover_t") is not None else (preset_cover_t if ep in KNOWN_PRESETS else None),
        "cover_window": cfg.get("cover_window"),
        "expected_duration_sec": float(cfg["expected_duration_sec"]) if cfg.get("expected_duration_sec") is not None else None,
        "expected_fps": float(cfg["expected_fps"]) if cfg.get("expected_fps") is not None else None,
        "source_video": source_video,
        "source_reason": source_reason,
        "source_candidates": source_candidates,
        "pop_t": pop_t,
        "pop_end_t": float(cfg["pop_end_t"]) if cfg.get("pop_end_t") is not None else None,
        "pop_frame_start": pop_frame_start,
        "pop_frame_end": pop_frame_end,
        "pop_region": pop_region,
        "pop_trigger": trigger,
        "pop_allow_retreat": bool(cfg.get("pop_allow_retreat", False)),
        "pop_ramp_sec": float(cfg.get("pop_ramp_sec", POP_RAMP_SEC)),
        "sr_strength": float(cfg.get("sr_strength", DEFAULT_SR_STRENGTH)),
        "composite_linear": bool(cfg.get("composite_linear", False)),
        "qc_min_pop_px": int(cfg.get("qc_min_pop_px", QC_MIN_POP_PEAK_PX)),
        "qc_min_pop_frame_px": int(cfg.get("qc_min_pop_frame_px", QC_POP_FRAME_PX)),
        "qc_min_pop_sec": float(cfg.get("qc_min_pop_sec", QC_MIN_POP_SEC)),
        "loudnorm_enabled": bool(cfg.get("loudnorm_enabled", True)),
        "target_lufs": float(cfg.get("target_lufs", TARGET_LUFS)),
        "warnings": warnings,
    }


# =========================================================================================================
# Matte: alignment, integrity, refinement, stabilisation, decontamination
# =========================================================================================================
def align_alpha_frame(alpha_gray, target_w=TARGET_W, target_h=TARGET_H):
    """Align a (possibly macroblock-padded, e.g. 1088x1920) matte back to target size. Returns (aligned, resized)."""
    if alpha_gray.ndim == 3:
        alpha_gray = cv2.cvtColor(alpha_gray, cv2.COLOR_BGR2GRAY)
    h, w = alpha_gray.shape[:2]
    if (h, w) == (target_h, target_w):
        return alpha_gray, False
    src_ar = w / float(h)
    tgt_ar = target_w / float(target_h)
    if abs(src_ar - tgt_ar) / tgt_ar > 0.05:
        raise ValueError(f"Matte resolution {w}x{h} has incompatible aspect ratio vs target {target_w}x{target_h}!")
    return cv2.resize(alpha_gray, (target_w, target_h), interpolation=cv2.INTER_LINEAR), True


class MatteCache:
    """All alpha frames of one episode as uint8 (N, H, W), validated once and shared by every stage."""

    def __init__(self, frames_u8, kind, info=None):
        self.frames = frames_u8
        self.kind = kind
        self.info = dict(info or {})
        self.info.update({"alpha_source": kind, "matte_frame_count": int(len(frames_u8)),
                          "target_resolution": f"{TARGET_W}x{TARGET_H}"})

    def __len__(self):
        return len(self.frames)

    def frame_u8(self, i):
        return self.frames[i]

    def alpha(self, i):
        return self.frames[i].astype(np.float32) / 255.0

    def __iter__(self):
        for i in range(len(self.frames)):
            yield self.alpha(i)


class DiskMatteSource:
    """
    v4.5 O(1)-RAM lossless matte source backed by per-frame PNGs on disk (00000.png .. N-1.png).
    Never holds the full (N, 1920, 1080) clip in host RAM; decodes 1 frame on demand.
    """

    def __init__(self, png_paths, kind="disk_png_sequence", info=None):
        self.paths = list(png_paths)
        self.kind = kind
        self.info = dict(info or {})
        self.info.update({"alpha_source": kind, "matte_frame_count": len(self.paths),
                          "target_resolution": f"{TARGET_W}x{TARGET_H}"})

    def __len__(self):
        return len(self.paths)

    def frame_u8(self, i):
        g = cv2.imread(self.paths[i], cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise ValueError(f"PNG matte frame {i} is not decodable: {self.paths[i]}")
        aligned, _ = align_alpha_frame(g)
        return aligned

    def alpha(self, i):
        return self.frame_u8(i).astype(np.float32) / 255.0

    def __iter__(self):
        for i in range(len(self.paths)):
            yield self.alpha(i)


def validate_png_matte_dir(pha_dir, n_frames, verify_decode=True):
    """
    v4.5 strict O(1)-RAM PNG matte validator: checks exact 0..N-1 numbering and (when verify_decode=True)
    decodes each PNG one at a time without accumulating frames in RAM. Returns DiskMatteSource.
    """
    items = {}
    for p in glob.glob(os.path.join(pha_dir, "*.png")):
        stem = os.path.splitext(os.path.basename(p))[0]
        if not re.fullmatch(r"\d+", stem):
            raise ValueError(f"Unexpected matte file name: {os.path.basename(p)}")
        items[int(stem)] = p
    if sorted(items) != list(range(n_frames)):
        missing = sorted(set(range(n_frames)) - set(items))[:10]
        extra = sorted(set(items) - set(range(n_frames)))[:10]
        raise ValueError(f"PNG matte numbering broken in {pha_dir}: missing={missing} extra={extra} (need 0..{n_frames - 1})")
    ordered = [items[i] for i in range(n_frames)]
    raw_res = None
    resized = False
    if verify_decode:
        for i, p in enumerate(ordered):
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g is None:
                raise ValueError(f"PNG matte frame {i} is not decodable: {p}")
            raw_res = raw_res or f"{g.shape[1]}x{g.shape[0]}"
            _, r = align_alpha_frame(g)
            resized |= r
    return DiskMatteSource(
        ordered,
        kind="disk_png_sequence",
        info={"raw_resolution": raw_res or f"{TARGET_W}x{TARGET_H}",
              "aligned_via_resize": resized, "pha_dir": pha_dir},
    )


def load_png_matte(pha_dir, n_frames):
    """Strict PNG matte loader (in-memory MatteCache, kept for API compatibility): frames 0..N-1."""
    src = validate_png_matte_dir(pha_dir, n_frames, verify_decode=False)
    frames = np.empty((n_frames, TARGET_H, TARGET_W), dtype=np.uint8)
    resized = False
    raw_res = None
    for i, p in enumerate(src.paths):
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise ValueError(f"PNG matte frame {i} is not decodable: {p}")
        raw_res = raw_res or f"{g.shape[1]}x{g.shape[0]}"
        frames[i], r = align_alpha_frame(g)
        resized |= r
    return MatteCache(frames, "png_sequence", {"raw_resolution": raw_res, "aligned_via_resize": resized})


def load_mp4_matte(pha_path, n_frames):
    """Lossy MP4 fallback (loud). Requires exactly N decodable frames."""
    print(f"[WARN][MATTE] Using LOSSY MP4 matte fallback: {pha_path}", flush=True)
    cap = cv2.VideoCapture(pha_path)
    frames = np.empty((n_frames, TARGET_H, TARGET_W), dtype=np.uint8)
    raw_res, resized, i = None, False, 0
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        if i >= n_frames:
            i += 1
            break
        raw_res = raw_res or f"{fr.shape[1]}x{fr.shape[0]}"
        frames[i], r = align_alpha_frame(fr)
        resized |= r
        i += 1
    cap.release()
    if i != n_frames:
        raise ValueError(f"MP4 matte frame count mismatch: got {i}{'+' if i > n_frames else ''}, need {n_frames}")
    return MatteCache(frames, "mp4_fallback", {"raw_resolution": raw_res, "aligned_via_resize": resized})


def fill_small_holes(alpha_f, max_hole_frac=0.002):
    """Fills small enclosed holes inside the subject (not gaps touching the outside, e.g. between legs)."""
    body = (alpha_f > 0.5).astype(np.uint8)
    area = int(body.sum())
    if area == 0:
        return alpha_f
    inv = (1 - body).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if n <= 2:
        return alpha_f
    h, w = body.shape
    max_px = max(30, int(area * max_hole_frac))
    x, y, bw, bh, a = (stats[:, k] for k in range(5))
    small = (a <= max_px) & (x > 0) & (y > 0) & (x + bw < w) & (y + bh < h)
    small[0] = False
    if not small.any():
        return alpha_f
    holes = small[labels]
    out = alpha_f.copy()
    out[holes] = np.maximum(out[holes], 1.0)
    return out


KEEP_HISTORY_FRAMES = 8


def refine_alpha(alpha_f, prev_keep=None):
    """
    Gentle matte refinement. alpha_f float32 [0,1]. prev_keep: uint8 "frames left" map from the previous frame.
    Returns (alpha_refined, keep_map_u8).
      - Main body + components >= 8% of it are kept and refreshed to KEEP_HISTORY_FRAMES.
      - A smaller component touching last frame's kept area survives on history only, decaying by 1 per frame,
        so a paw/tail tip never blinks out but a stray fragment cannot persist forever.
      - Feathered keep mask; solid interior core; soft silhouette edge (fur / whiskers) untouched; small holes filled.
    """
    alpha_f = alpha_f.astype(np.float32)
    bin_mask = (alpha_f > 0.20).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    life = np.zeros(num_labels, dtype=np.int16)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        min_keep = max(400, int(int(areas.max()) * 0.08))
        life[1:][areas >= min_keep] = KEEP_HISTORY_FRAMES
        if prev_keep is not None and np.any(prev_keep):
            prev_d = cv2.dilate(prev_keep, _ELLIPSE[31])
            prev_life = np.zeros(num_labels, dtype=np.int16)
            np.maximum.at(prev_life, labels.ravel(), prev_d.ravel().astype(np.int16))
            hist = (life == 0) & (prev_life > 0) & (stats[:, cv2.CC_STAT_AREA] >= 40)
            hist[0] = False
            life[hist] = prev_life[hist] - 1
    keep_map = life[labels].clip(0, 255).astype(np.uint8)
    keep = (keep_map > 0).astype(np.uint8)
    keep_soft = cv2.GaussianBlur(cv2.dilate(keep, _ELLIPSE[21]).astype(np.float32), (0, 0), 4.0)
    a = alpha_f * np.clip(keep_soft, 0.0, 1.0)
    a = fill_small_holes(a)
    core = cv2.erode((a > 0.85).astype(np.uint8), _ELLIPSE[7])
    core_soft = cv2.GaussianBlur(core.astype(np.float32), (0, 0), 1.5)
    a = np.maximum(a, core_soft * (a > 0.5))
    a[a < 0.02] = 0.0
    return np.clip(a, 0.0, 1.0).astype(np.float32), keep_map


def clean_cat_alpha(alpha_u8):
    """Backward-compatible wrapper (single frame, no temporal history)."""
    if alpha_u8.ndim == 3:
        alpha_u8 = cv2.cvtColor(alpha_u8, cv2.COLOR_BGR2GRAY)
    return refine_alpha(alpha_u8.astype(np.float32) / 255.0)[0]


def motion_signature(frame_bgr):
    """Small blurred colour image used for the static-pixel test (colour-aware, not grey-only)."""
    return cv2.GaussianBlur(frame_bgr, (5, 5), 0).astype(np.int16)


def stabilize_alpha(alpha, prev_alpha, sig, prev_sig, static_delta=6.0, max_jump=0.20, weight_prev=0.45):
    """Causal EMA on pixels whose COLOUR did not change (a cat and a background of equal brightness still count as
    motion), removing residual matte shimmer without motion trails. sig = motion_signature(frame) (H,W,3) or grey."""
    if prev_alpha is None or prev_sig is None:
        return alpha
    d = np.abs(sig.astype(np.int16) - prev_sig.astype(np.int16))
    if d.ndim == 3:
        d = d.max(axis=2)
    static = (d < static_delta) & (np.abs(alpha - prev_alpha) < max_jump)
    out = alpha.copy()
    out[static] = alpha[static] * (1.0 - weight_prev) + prev_alpha[static] * weight_prev
    return out


# Overlays, foreground decontamination & 3:4 cover selection live in pipeline/overlays.py & pipeline/delivery.py


# =========================================================================================================
# QC
# =========================================================================================================
def summarize_pop_visibility(overlap_px_per_frame, fps, frame_px=QC_POP_FRAME_PX):
    """Pure. Peak visible pop-out area and the longest continuous visible run (seconds)."""
    ov = np.asarray(overlap_px_per_frame, dtype=np.int64)
    vis = ov >= frame_px
    longest = run = 0
    for v in vis:
        run = run + 1 if v else 0
        longest = max(longest, run)
    return {"peak_pop_px": int(ov.max()) if len(ov) else 0, "visible_frames": int(vis.sum()),
            "longest_visible_sec": round(longest / float(fps), 3) if fps else 0.0, "frame_px_threshold": frame_px}


def evaluate_qc_metrics(
    probe,
    true_peak_dbtp,
    expected_duration_sec,
    expected_fps=24.0,
    require_audio=True,
    max_true_peak_dbtp=MAX_TRUE_PEAK_DBTP,
    expected_frames=None,
    matte_frames=None,
    tech="A",
    pop_transitions=None,
    video_frames=None,
    pop_visibility=None,
    min_pop_px=QC_MIN_POP_PEAK_PX,
    min_pop_sec=QC_MIN_POP_SEC,
):
    """Pure hard-QC evaluator. Returns report dict with `passed` and itemised `failures`."""
    failures = []
    streams = probe.get("streams", [])
    fmt = probe.get("format", {})
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    width = vstream.get("width") if vstream else None
    height = vstream.get("height") if vstream else None
    pix_fmt = vstream.get("pix_fmt") if vstream else None
    actual_fps = (_parse_rate(vstream.get("avg_frame_rate")) or _parse_rate(vstream.get("r_frame_rate"))) if vstream else None
    duration_sec = float(fmt["duration"]) if fmt.get("duration") is not None else None

    if vstream is None:
        failures.append("missing_video_stream")
    else:
        if width != TARGET_W or height != TARGET_H:
            failures.append(f"wrong_resolution:{width}x{height}!=1080x1920")
        if pix_fmt and pix_fmt != "yuv420p":
            failures.append(f"wrong_pix_fmt:{pix_fmt}!=yuv420p")
        if actual_fps is None or abs(actual_fps - expected_fps) > 0.25:
            failures.append(f"wrong_fps:{actual_fps} (expected {expected_fps}+/-0.25)")

    tol = 0.25
    if duration_sec is None or abs(duration_sec - expected_duration_sec) > tol:
        failures.append(f"wrong_duration:{duration_sec}s (expected {expected_duration_sec:.3f}+/-{tol}s)")
    if expected_frames is not None and video_frames is not None and int(video_frames) != int(expected_frames):
        failures.append(f"video_frame_count_mismatch:{video_frames}!={expected_frames}")
    if expected_frames is not None and matte_frames is not None and matte_frames != expected_frames:
        failures.append(f"matte_frame_mismatch:{matte_frames}!={expected_frames}")
    if pop_transitions is not None and pop_transitions > MAX_POP_TRANSITIONS:
        failures.append(f"pop_flicker:{pop_transitions}_transitions>{MAX_POP_TRANSITIONS}")
    if pop_visibility is not None:
        if pop_visibility["peak_pop_px"] < min_pop_px:
            failures.append(f"no_real_pop_out:peak={pop_visibility['peak_pop_px']}px<{min_pop_px}px")
        if pop_visibility["longest_visible_sec"] < min_pop_sec:
            failures.append(f"pop_out_too_brief:{pop_visibility['longest_visible_sec']}s<{min_pop_sec}s")

    audio_sr = astream.get("sample_rate") if astream else None
    audio_ch = astream.get("channels") if astream else None
    if require_audio:
        if astream is None:
            failures.append("missing_audio_stream")
        else:
            if audio_sr is not None and int(audio_sr) != 48000:
                failures.append(f"wrong_audio_sample_rate:{audio_sr}!=48000")
            if audio_ch is not None and int(audio_ch) != 2:
                failures.append(f"wrong_audio_channels:{audio_ch}!=2")
        if true_peak_dbtp is None:
            failures.append("missing_true_peak_measurement")
        elif true_peak_dbtp > max_true_peak_dbtp:
            failures.append(f"true_peak_exceeded:{true_peak_dbtp:.2f}dBTP>{max_true_peak_dbtp:.2f}dBTP")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "width": width,
        "height": height,
        "pix_fmt": pix_fmt,
        "fps": round(actual_fps, 4) if actual_fps is not None else None,
        "duration_sec": round(duration_sec, 4) if duration_sec is not None else None,
        "video_frames": video_frames,
        "expected_frames": expected_frames,
        "has_audio": astream is not None,
        "audio_sample_rate": int(audio_sr) if audio_sr is not None else None,
        "audio_channels": int(audio_ch) if audio_ch is not None else None,
        "true_peak_dbtp": true_peak_dbtp,
        "expected_duration_sec": expected_duration_sec,
        "expected_fps": expected_fps,
        "max_true_peak_dbtp": max_true_peak_dbtp,
        "pop_transitions": pop_transitions,
        "max_pop_transitions": MAX_POP_TRANSITIONS,
        "pop_visibility": pop_visibility,
    }


def parse_ebur128_true_peak(stderr_text):
    """Final summary True Peak from ffmpeg ebur128=peak=true stderr (digital silence -> -inf)."""
    if not stderr_text:
        return None
    summary_idx = stderr_text.rfind("True peak:")
    zone = stderr_text[summary_idx:] if summary_idx != -1 else stderr_text
    matches = re.findall(r"Peak:\s*(-?inf|-?\d+(?:\.\d+)?)\s*dBFS", zone)
    if not matches:
        return None
    return float("-inf") if "inf" in matches[-1] else float(matches[-1])


def qc_grid_fps(duration_sec, tiles=20):
    return max(0.25, round(tiles / max(1.0, duration_sec), 3))


def run_automated_qc(
    ep,
    stage_mp4,
    stage_qc_grid_jpg,
    expected_duration_sec,
    expected_fps=24.0,
    require_audio=True,
    max_true_peak_dbtp=MAX_TRUE_PEAK_DBTP,
    expected_frames=None,
    matte_frames=None,
    tech="A",
    pop_transitions=None,
    pop_visibility=None,
    min_pop_px=QC_MIN_POP_PEAK_PX,
    min_pop_sec=QC_MIN_POP_SEC,
    extra_metrics=None,
):
    """Hard machine QC on the staged output (after AAC encode) BEFORE promoting anything to Drive."""
    probe_raw = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_entries",
        "format=duration,size,bit_rate:stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,pix_fmt,sample_rate,channels",
        "-of", "json", stage_mp4,
    ]).decode()
    probe = json.loads(probe_raw)
    video_frames = probe_video(stage_mp4, count_frames=True)["frames"]
    ebur = subprocess.run(["ffmpeg", "-i", stage_mp4, "-af", "ebur128=peak=true", "-f", "null", "-"],
                          text=True, capture_output=True, check=False)
    true_peak = parse_ebur128_true_peak(ebur.stderr)
    qc_report = evaluate_qc_metrics(
        probe=probe, true_peak_dbtp=true_peak, expected_duration_sec=expected_duration_sec, expected_fps=expected_fps,
        require_audio=require_audio, max_true_peak_dbtp=max_true_peak_dbtp, expected_frames=expected_frames,
        matte_frames=matte_frames, tech=tech, pop_transitions=pop_transitions, video_frames=video_frames,
        pop_visibility=pop_visibility, min_pop_px=min_pop_px, min_pop_sec=min_pop_sec,
    )
    if qc_report["true_peak_dbtp"] == float("-inf"):
        qc_report["true_peak_dbtp"] = None
        qc_report["true_peak_note"] = "digital_silence"
    if extra_metrics:
        qc_report.update(extra_metrics)
    print(f"[PROOF][QC] {ep}: passed={qc_report['passed']} | {qc_report['width']}x{qc_report['height']} @ {qc_report['fps']}fps "
          f"| frames={video_frames}/{expected_frames} | dur={qc_report['duration_sec']}s | TruePeak={true_peak} dBTP "
          f"| pop_transitions={pop_transitions} | pop={pop_visibility} | failures={qc_report['failures']}", flush=True)
    grid = qc_grid_fps(expected_duration_sec)
    subprocess.run(["ffmpeg", "-y", "-v", "warning", "-i", stage_mp4, "-vf", f"fps={grid},scale=270:480,tile=5x4",
                    "-frames:v", "1", "-update", "1", stage_qc_grid_jpg], check=True)
    return qc_report


# Audio, Delivery, 12D QC & Repair core implementations live in pipeline/delivery.py, pipeline/qc.py, pipeline/repair.py.


def _segment_single_frame_birefnet(frame_bgr, cache_holder):
    """Lazily loads locked BiRefNet FP16 once per process (unloads co-resident SAM2 to cap VRAM)."""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation

    if "model" not in cache_holder:
        verify_gpu_runtime()
        if "sam2_model" in cache_holder:
            unload_repair_models(cache_holder, keep_keys=("birefnet_resolved_rev", "sam2_resolved_rev"))
        cache_holder["tf"] = transforms.Compose([
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        cache_holder["model"] = AutoModelForImageSegmentation.from_pretrained(
            PINNED_DEPS["birefnet_repo"], revision=PINNED_DEPS["birefnet_rev"], trust_remote_code=True,
        ).to(DEVICE).eval().half()
        cache_holder["birefnet_resolved_rev"] = (
            getattr(getattr(cache_holder["model"], "config", None), "_commit_hash", None)
            or PINNED_DEPS["birefnet_rev"]
        )
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    with torch.no_grad():
        inp = cache_holder["tf"](Image.fromarray(rgb)).unsqueeze(0).half().to(DEVICE)
        pred = cache_holder["model"](inp)[-1].sigmoid().float()
        pred = F.interpolate(pred, size=(TARGET_H, TARGET_W), mode="bilinear", align_corners=False)
        return pred[0, 0].cpu().numpy().astype(np.float32)


def apply_frame_alpha_fixes(idx, alpha_f32, frame_bgr, rules, matte, fdir, n_frames,
                            biref_cache=None, allow_gpu=True, flow_engine=None, frame_reader_fn=None):
    """Compat wrapper delegating to pipeline.repair.apply_frame_alpha_fixes with locked model refs."""
    return _repair_mod.apply_frame_alpha_fixes(
        idx, alpha_f32, frame_bgr, rules, matte, fdir, n_frames,
        biref_cache=biref_cache,
        align_fn=align_alpha_frame,
        fill_holes_fn=fill_small_holes,
        biref_fn=_segment_single_frame_birefnet,
        allow_gpu=allow_gpu,
        sam2_repo=PINNED_DEPS.get("sam2_repo", SAM2_DEFAULT_MODEL),
        sam2_rev=PINNED_DEPS.get("sam2_rev", "main"),
        flow_engine=flow_engine,
        frame_reader_fn=frame_reader_fn,
    )


def restore_review_cache(src_dir, cache_dir):
    """Compat wrapper delegating to pipeline.repair.restore_review_cache."""
    return _repair_mod.restore_review_cache(src_dir, cache_dir, _done_path)


# =========================================================================================================
# Stage 1: working video (reuse / resize / Real-ESRGAN)
# =========================================================================================================
def cover_crop_resize(img, w=TARGET_W, h=TARGET_H):
    ih, iw = img.shape[:2]
    scale = max(w / iw, h / ih)
    nw, nh = int(round(iw * scale)), int(round(ih * scale))
    if (nw, nh) != (iw, ih):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    y0, x0 = (nh - h) // 2, (nw - w) // 2
    return img[y0:y0 + h, x0:x0 + w]


def needs_super_resolution(src_w, src_h):
    """Native ~1080p (or larger) sources skip Real-ESRGAN: per-frame SR there only adds fur shimmer."""
    return not (src_w >= TARGET_W * 0.92 and src_h >= TARGET_H * 0.92)


def blend_sr_with_bicubic(sr, bic, strength):
    s = float(np.clip(strength, 0.0, 1.0))
    return sr * s + bic * (1.0 - s)


def plan_stage1(probe, sr_strength):
    """Pure (unit-tested): 'reuse' | 'resize' | 'realesrgan'."""
    if (probe.get("width"), probe.get("height")) == (TARGET_W, TARGET_H) and not probe.get("rotation") and \
            probe.get("codec") in ("h264", "hevc", "mpeg4", "vp9", "av1", "prores"):
        return "reuse"
    if sr_strength <= 0.0 or not needs_super_resolution(probe.get("width") or 0, probe.get("height") or 0):
        return "resize"
    return "realesrgan"


def stage1_prepare_video(in_mp4, out_1080_mp4, probe, sr_strength=DEFAULT_SR_STRENGTH, sr_batch_size=SR_BATCH_SIZE):
    """Returns (working_video_path, fps, frames, first_bgr, sr_info)."""
    mode = plan_stage1(probe, sr_strength)
    fps = probe["fps"] or 24.0
    os.makedirs(os.path.dirname(os.path.abspath(out_1080_mp4)), exist_ok=True)
    if mode == "reuse":
        local = os.path.join(os.path.dirname(out_1080_mp4), "source_reuse" + os.path.splitext(in_mp4)[1])
        if os.path.abspath(in_mp4) != os.path.abspath(local):
            shutil.copy2(in_mp4, local)      # read 3x later (matting, depth, composite): keep it off Drive FUSE
        in_mp4 = local
        cap = cv2.VideoCapture(in_mp4)
        ok, first = cap.read()
        cap.release()
        assert ok, "Cannot decode first frame of source"
        print(f"[PROOF][STAGE1] Source already {TARGET_W}x{TARGET_H} -> reused as-is (no re-encode).", flush=True)
        return in_mp4, fps, int(probe["frames"]), first, {"mode": "reuse_source", "strength": 0.0,
                                                          "source_resolution": f"{probe['width']}x{probe['height']}"}
    import torch
    import torch.nn.functional as F

    sr_model = None
    if mode == "realesrgan":
        import spandrel
        if not os.path.exists(ESRGAN_PATH):
            urllib.request.urlretrieve(PINNED_DEPS["esrgan_url"], ESRGAN_PATH)
        expected_sha = PINNED_DEPS.get("esrgan_sha256")
        ok_sha, actual_sha = verify_file_sha256(ESRGAN_PATH, expected_sha)
        if not ok_sha:
            raise ValueError(f"Real-ESRGAN SHA256 mismatch: expected={expected_sha}, actual={actual_sha}")
        sr_model = spandrel.ModelLoader(device=DEVICE).load_from_file(ESRGAN_PATH)
        sr_model.eval()
        sr_model.model.half()
        print(f"[PROOF][STAGE1] {probe['width']}x{probe['height']} -> RealESRGAN_x2plus FP16 + bicubic blend "
              f"(strength={sr_strength:.2f}, batch={sr_batch_size}), anti-aliased downscale.", flush=True)
    else:
        print(f"[PROOF][STAGE1] {probe['width']}x{probe['height']} -> resize/crop only (sr_strength={sr_strength}).", flush=True)

    ff = subprocess.Popen([
        "ffmpeg", "-y", "-v", "warning", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{TARGET_W}x{TARGET_H}", "-pix_fmt", "bgr24", "-r", f"{fps:.6f}", "-i", "-",
        "-c:v", "libx264", "-crf", "6", "-preset", "fast", "-pix_fmt", "yuv420p", out_1080_mp4,
    ], stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(in_mp4)
    first_bgr, idx = None, 0
    t_sr = 0.0
    batch_sz = max(1, int(sr_batch_size))

    def _run_sr_batch(bgr_batch):
        nonlocal batch_sz
        rgbs = [cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) for fr in bgr_batch]
        t = torch.from_numpy(np.stack(rgbs, axis=0)).permute(0, 3, 1, 2).half().to(DEVICE) / 255.0
        sr = sr_model(t).float().clamp(0, 1)
        _, _, oh, ow = sr.shape
        scale = max(TARGET_W / ow, TARGET_H / oh)
        nw, nh = int(round(ow * scale)), int(round(oh * scale))
        sr = F.interpolate(sr, size=(nh, nw), mode="bicubic", align_corners=False, antialias=scale < 1.0)
        bic = F.interpolate(t.float(), size=(nh, nw), mode="bicubic", align_corners=False)
        out = blend_sr_with_bicubic(sr, bic, sr_strength).clamp(0, 1)
        y0, x0 = (nh - TARGET_H) // 2, (nw - TARGET_W) // 2
        out = out[:, :, y0:y0 + TARGET_H, x0:x0 + TARGET_W]
        out_np = (out.permute(0, 2, 3, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        del t, sr, bic, out
        return [cv2.cvtColor(out_np[k], cv2.COLOR_RGB2BGR) for k in range(out_np.shape[0])]

    try:
        with torch.no_grad():
            pending = []
            while True:
                ret, frame = cap.read()
                if ret:
                    if sr_model is not None:
                        pending.append(frame)
                        if len(pending) < batch_sz:
                            continue
                    else:
                        bgr = cover_crop_resize(frame)
                        if first_bgr is None:
                            first_bgr = bgr.copy()
                        ff.stdin.write(np.ascontiguousarray(bgr).tobytes())
                        idx += 1
                        if idx % 48 == 0:
                            print(f"  [HEARTBEAT][STAGE1] {idx}/{probe.get('frames')} frames...", flush=True)
                        continue
                if not pending:
                    break
                t0 = time.time()
                try:
                    outs = _run_sr_batch(pending)
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() and len(pending) > 1:
                        print(f"[WARN][STAGE1] CUDA OOM at batch={len(pending)}; falling back to batch=1.", flush=True)
                        batch_sz = 1
                        free_vram()
                        outs = []
                        for one in pending:
                            outs.extend(_run_sr_batch([one]))
                    else:
                        raise
                t_sr += time.time() - t0
                for bgr in outs:
                    if first_bgr is None:
                        first_bgr = bgr.copy()
                    ff.stdin.write(np.ascontiguousarray(bgr).tobytes())
                    idx += 1
                    if idx % 48 == 0:
                        print(f"  [HEARTBEAT][STAGE1] {idx}/{probe.get('frames')} frames...", flush=True)
                pending.clear()
                if not ret:
                    break
    finally:
        cap.release()
        ff.stdin.close()
        ff.wait()
    assert ff.returncode == 0, "ffmpeg failed during Stage 1"
    if sr_model is not None:
        del sr_model
    free_vram()
    info = {"mode": "realesrgan_x2_bicubic_blend" if mode == "realesrgan" else "resize_only",
            "strength": round(float(sr_strength), 3) if mode == "realesrgan" else 0.0,
            "source_resolution": f"{probe['width']}x{probe['height']}",
            "sr_ms_per_frame": round(1000 * t_sr / max(1, idx), 1) if mode == "realesrgan" else None}
    return out_1080_mp4, fps, idx, first_bgr, info


# =========================================================================================================
# Stage 2 / 3: first-frame mask + streaming temporal matting
# =========================================================================================================
def stage2_birefnet_first_mask(first_bgr, mask_png_path):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation

    biref_tf = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    birefnet = AutoModelForImageSegmentation.from_pretrained(
        PINNED_DEPS["birefnet_repo"], revision=PINNED_DEPS["birefnet_rev"], trust_remote_code=True,
    ).to(DEVICE).eval().half()
    resolved_rev = getattr(birefnet.config, "_commit_hash", None) or PINNED_DEPS["birefnet_rev"]
    print(f"[PROOF][STAGE2] BiRefNet 1024x1024 FP16 loaded (rev={resolved_rev}).", flush=True)
    rgb = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB)
    with torch.no_grad():
        inp = biref_tf(Image.fromarray(rgb)).unsqueeze(0).half().to(DEVICE)
        pred = birefnet(inp)[-1].sigmoid().float()
        pred = F.interpolate(pred, size=(TARGET_H, TARGET_W), mode="bilinear", align_corners=False)
        cv2.imwrite(mask_png_path, (pred[0, 0].cpu().numpy() > 0.5).astype(np.uint8) * 255)
    del birefnet, inp, pred
    free_vram()
    return mask_png_path, resolved_rev


def _load_matanyone(engine):
    """Returns (InferenceCore, module_prefix, engine_label, ref, hf_id, hf_rev)."""
    configure_matanyone_paths()
    if engine == "matanyone2":
        from matanyone2 import InferenceCore, MatAnyone2
        hf, rev = PINNED_DEPS["matanyone2_hf"], PINNED_DEPS["matanyone2_hf_rev"]
        model = MatAnyone2.from_pretrained(hf, revision=rev)
        return InferenceCore(model, device="cuda:0"), "matanyone2", "MatAnyone2", PINNED_DEPS["matanyone2_ref"], hf, rev
    from matanyone import InferenceCore, MatAnyone
    hf, rev = PINNED_DEPS["matanyone1_hf"], PINNED_DEPS["matanyone1_hf_rev"]
    model = MatAnyone.from_pretrained(hf, revision=rev)
    return InferenceCore(model, device="cuda:0"), "matanyone", "MatAnyone1", PINNED_DEPS["matanyone1_ref"], hf, rev


def matanyone_streaming(proc, module_prefix, video_path, mask_png, n_frames, limit=None, out_pha_dir=None):
    """
    Streaming re-implementation of upstream InferenceCore.process_video (MatAnyone2 0079197 / MatAnyone e5ddc53):
    same mask dilate/erode, same n_warmup repetitions of frame 0 with first_frame_pred, same per-frame step() and
    output_prob_to_mask, same uint8 truncation — but frames are decoded one by one and only alpha is produced
    (no full-clip float32 tensor, no fgr PNGs, no MP4s).
    v4.5: when out_pha_dir is provided, each aligned uint8 alpha frame is written directly to disk as lossless
    00000.png.. (O(1) host RAM, zero full-clip array); returns (DiskMatteSource, raw_res, resized).
    When out_pha_dir is None, returns uint8 (N, H, W) for backward compatibility (e.g. verify_streaming_matting).
    """
    import torch
    from PIL import Image
    utils = importlib.import_module(f"{module_prefix}.utils.inference_utils")
    device_mod = importlib.import_module(f"{module_prefix}.utils.device")

    n = n_frames if limit is None else min(limit, n_frames)
    mask = np.array(Image.open(mask_png).convert("L"))
    if R_DILATE > 0:
        mask = utils.gen_dilate(mask, R_DILATE, R_DILATE)
    if R_ERODE > 0:
        mask = utils.gen_erosion(mask, R_ERODE, R_ERODE)
    if out_pha_dir is not None:
        if os.path.exists(out_pha_dir):
            shutil.rmtree(out_pha_dir)
        os.makedirs(out_pha_dir, exist_ok=True)
    out = None
    written_paths = []
    raw_res = None
    resized = False
    cap = cv2.VideoCapture(video_path)
    ok, f0 = cap.read()
    assert ok, "Cannot decode first frame for matting"

    def to_tensor(bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return (torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0).to(proc.device)

    try:
        with torch.inference_mode(), device_mod.safe_autocast():
            mask_t = torch.from_numpy(mask).float().to(proc.device)
            img0 = to_tensor(f0)
            pending = f0
            for ti in range(n + N_WARMUP):
                if ti < N_WARMUP:
                    image = img0
                else:
                    if ti > N_WARMUP:
                        ok, pending = cap.read()
                        assert ok, f"Video ended early at frame {ti - N_WARMUP}/{n}"
                    image = img0 if ti == N_WARMUP else to_tensor(pending)
                if ti == 0:
                    proc.step(image, mask_t, objects=[1])
                    output_prob = proc.step(image, first_frame_pred=True)
                elif ti <= N_WARMUP:
                    output_prob = proc.step(image, first_frame_pred=True)
                else:
                    output_prob = proc.step(image)
                pha = proc.output_prob_to_mask(output_prob)
                if ti >= N_WARMUP:
                    frame_idx = ti - N_WARMUP
                    a = (pha.cpu().numpy() * 255).astype(np.uint8)   # identical to upstream truncation
                    raw_res = raw_res or f"{a.shape[1]}x{a.shape[0]}"
                    if out_pha_dir is not None:
                        aligned_a, r_flag = align_alpha_frame(a)
                        resized |= r_flag
                        p = os.path.join(out_pha_dir, f"{frame_idx:05d}.png")
                        ok_w = cv2.imwrite(p, aligned_a, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
                        assert ok_w, f"Failed writing matte PNG {p}"
                        written_paths.append(p)
                    else:
                        if out is None:
                            out = np.empty((n,) + a.shape, dtype=np.uint8)
                        out[frame_idx] = a
                if ti % 48 == 0:
                    print(f"  [HEARTBEAT][MATTING] {max(0, ti - N_WARMUP)}/{n} frames...", flush=True)
    finally:
        cap.release()
    if out_pha_dir is not None:
        src = DiskMatteSource(
            written_paths,
            kind="disk_png_sequence",
            info={"raw_resolution": raw_res or f"{TARGET_W}x{TARGET_H}",
                  "aligned_via_resize": resized, "pha_dir": out_pha_dir},
        )
        return src, raw_res or f"{TARGET_W}x{TARGET_H}", resized
    return out


def stage3_temporal_matting(work_video, mask_png, mat_out, n_frames, engine="matanyone2",
                            out_pha_dir=None, allow_upstream_fallback=False):
    """
    Returns (DiskMatteSource | MatteCache, matting_info).
    v4.5: streams lossless PNGs directly to out_pha_dir (O(1) RAM) when out_pha_dir is given.
    Silent fallback to memory-heavy upstream process_video is OFF by default (opt-in via allow_upstream_fallback)
    so an import/config error never silently allocates a 26 GB full-clip float32 tensor.
    """
    ensure_torchvision_read_video_compat()
    configure_matanyone_paths()
    attempts = []
    engines = [engine] + (["matanyone1"] if engine == "matanyone2" else [])
    for eng in engines:
        mod_name = "matanyone2" if eng == "matanyone2" else "matanyone"
        if not INSTALL_LOG.get(mod_name, {"import_ok": True})["import_ok"]:
            attempts.append({"engine": eng, "mode": "import", "error": INSTALL_LOG[mod_name]["traceback"]})
            continue
        proc = None
        try:
            t0 = time.time()
            proc, prefix, label, ref, hf, rev = _load_matanyone(eng)
            mode_tag = "streaming_disk_png" if out_pha_dir is not None else "streaming"
            print(f"[PROOF][STAGE3] {label} loaded (code {ref}, weights {hf}@{rev}); {mode_tag} alpha-only inference.", flush=True)
            if out_pha_dir is not None:
                matte_src, raw_res, resized = matanyone_streaming(
                    proc, prefix, work_video, mask_png, n_frames, out_pha_dir=out_pha_dir
                )
                del proc
                free_vram()
                info = {"engine": label, "code_ref": ref, "weights": hf, "weights_rev": rev,
                        "weights_resolved_sha": hf_resolved_sha(hf, rev), "mode": mode_tag,
                        "elapsed_sec": round(time.time() - t0, 1), "attempts": attempts}
                return matte_src, info
            frames = matanyone_streaming(proc, prefix, work_video, mask_png, n_frames)
            raw_res = f"{frames.shape[2]}x{frames.shape[1]}"
            aligned = np.empty((n_frames, TARGET_H, TARGET_W), dtype=np.uint8)
            resized = False
            for i in range(n_frames):
                aligned[i], r = align_alpha_frame(frames[i])
                resized |= r
            del proc, frames
            free_vram()
            info = {"engine": label, "code_ref": ref, "weights": hf, "weights_rev": rev,
                    "weights_resolved_sha": hf_resolved_sha(hf, rev), "mode": "streaming",
                    "elapsed_sec": round(time.time() - t0, 1), "attempts": attempts}
            return MatteCache(aligned, "streaming_lossless", {"raw_resolution": raw_res, "aligned_via_resize": resized}), info
        except Exception:
            attempts.append({"engine": eng, "mode": "streaming", "error": traceback.format_exc()})
            print(f"[WARN][STAGE3] {eng} streaming failed:\n{attempts[-1]['error']}", flush=True)
            proc = None
            free_vram()

    if allow_upstream_fallback:
        print("[WARN][STAGE3] Opt-in upstream process_video fallback enabled (high RAM usage).", flush=True)
        for eng in engines:
            try:
                proc, prefix, label, ref, hf, rev = _load_matanyone(eng)
                _, pha_mp4 = proc.process_video(input_path=work_video, mask_path=mask_png, output_path=mat_out, save_image=True)
                del proc
                free_vram()
                info = {"engine": label, "code_ref": ref, "weights": hf, "weights_rev": rev,
                        "weights_resolved_sha": hf_resolved_sha(hf, rev), "mode": "upstream_process_video", "attempts": attempts}
                pha_dirs = sorted(glob.glob(os.path.join(mat_out, "*", "pha")))
                try:
                    if out_pha_dir is not None:
                        if os.path.exists(out_pha_dir):
                            shutil.rmtree(out_pha_dir)
                        shutil.copytree(pha_dirs[0], out_pha_dir)
                        return validate_png_matte_dir(out_pha_dir, n_frames, verify_decode=True), info
                    return load_png_matte(pha_dirs[0], n_frames), info
                except Exception:
                    attempts.append({"engine": eng, "mode": "png_validate", "error": traceback.format_exc()})
                    return load_mp4_matte(pha_mp4, n_frames), info
            except Exception:
                attempts.append({"engine": eng, "mode": "upstream", "error": traceback.format_exc()})
                free_vram()
    raise RuntimeError("All matting paths failed:\n" + "\n".join(a["error"] for a in attempts))


def verify_streaming_matting(work_video, mask_png, scratch_dir, engine="matanyone2", n=36):
    """L4 acceptance helper: streaming vs upstream process_video on the first n frames. Returns diff stats."""
    os.makedirs(scratch_dir, exist_ok=True)
    clip = os.path.join(scratch_dir, "equiv_clip.mkv")
    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", work_video, "-frames:v", str(n), "-c:v", "ffv1", clip])
    proc, prefix, label, *_ = _load_matanyone(engine)
    a = matanyone_streaming(proc, prefix, clip, mask_png, n)
    del proc
    free_vram()
    proc, prefix, *_ = _load_matanyone(engine)
    proc.process_video(input_path=clip, mask_path=mask_png, output_path=os.path.join(scratch_dir, "ref"), save_image=True)
    ref = load_png_matte(sorted(glob.glob(os.path.join(scratch_dir, "ref", "*", "pha")))[0], n)
    del proc
    free_vram()
    aligned = np.stack([align_alpha_frame(f)[0] for f in a])
    d = np.abs(aligned.astype(np.int16) - ref.frames.astype(np.int16))
    stats = {"engine": label, "frames": n, "mean_abs_diff": round(float(d.mean()), 4), "max_abs_diff": int(d.max()),
             "equivalent": bool(d.max() <= 2)}
    print(f"[PROOF][MATTING-EQUIV] {stats}", flush=True)
    return stats


# =========================================================================================================
# Stage 4: depth + pop-out schedule
# =========================================================================================================
_VDA_SCRIPT = r"""
import sys, numpy as np, torch
sys.path.insert(0, sys.argv[1])
from video_depth_anything.video_depth import VideoDepthAnything
from utils.dc_utils import read_video_frames
max_res = int(sys.argv[5]) if len(sys.argv) > 5 else 960
m = VideoDepthAnything(encoder='vits', features=64, out_channels=[48, 96, 192, 384], metric=False)
m.load_state_dict(torch.load(sys.argv[2], map_location='cpu'), strict=True)
m = m.to('cuda').eval()
frames, fps = read_video_frames(sys.argv[3], -1, -1, max_res)
depths, _ = m.infer_video_depth(frames, fps, input_size=518, device='cuda', fp32=False)
np.save(sys.argv[4], np.asarray(depths, dtype=np.float16))
"""


def stage4_video_depth_anything(work_video, depth_out_dir, max_res=VDA_MAX_RES):
    """VDA v1.3.1 through its Python API in a subprocess: depth array only (max_res=960 -> 540x960, no _src/_vis videos)."""
    os.makedirs(depth_out_dir, exist_ok=True)
    out_npy = os.path.join(depth_out_dir, "depths.npy")
    ckpt = os.path.join(VDA_DIR, "checkpoints", "video_depth_anything_vits.pth")
    run_cmd_stream([sys.executable, "-u", "-c", _VDA_SCRIPT, VDA_DIR, ckpt, work_video, out_npy, str(int(max_res))], cwd=VDA_DIR)
    depths = np.load(out_npy).astype(np.float32)
    d_min, d_max = float(np.percentile(depths, 2)), float(np.percentile(depths, 98))
    return np.clip((depths - d_min) / max(1e-5, d_max - d_min), 0.0, 1.0)


def measure_subject_depth_both(matte_iter, depths_norm, n_frames):
    """Single-pass per-frame median and 90th-percentile subject depth (streams matte once, O(1) RAM)."""
    z_med = np.zeros(n_frames, dtype=np.float32)
    z_p90 = np.zeros(n_frames, dtype=np.float32)
    last_med, last_p90, count = 0.25, 0.25, 0
    for i, a in enumerate(matte_iter):
        if i >= n_frames:
            break
        d = depths_norm[min(i, len(depths_norm) - 1)]
        dh, dw = d.shape
        fg = d[cv2.resize(a, (dw, dh), interpolation=cv2.INTER_AREA) > 0.55]
        if fg.size > 100:
            last_med = float(np.median(fg))
            last_p90 = float(np.percentile(fg, 90))
        z_med[i] = last_med
        z_p90[i] = last_p90
        count += 1
    assert count == n_frames, f"ABORT: Matte frame count mismatch (matte={count}, source={n_frames})."
    return z_med, z_p90


def measure_subject_depth(matte_iter, depths_norm, n_frames, percentile=None):
    """Per-frame subject depth: median (default) or a high percentile (head / paws first). Holds the last value."""
    z = np.zeros(n_frames, dtype=np.float32)
    last_val, count = 0.25, 0
    for i, a in enumerate(matte_iter):
        if i >= n_frames:
            break
        d = depths_norm[min(i, len(depths_norm) - 1)]
        dh, dw = d.shape
        fg = d[cv2.resize(a, (dw, dh), interpolation=cv2.INTER_AREA) > 0.55]
        if fg.size > 100:
            last_val = float(np.median(fg) if percentile is None else np.percentile(fg, percentile))
        z[i] = last_val
        count += 1
    assert count == n_frames, f"ABORT: Matte frame count mismatch (matte={count}, source={n_frames})."
    return z


def subject_border_overlap(matte, border_mask, s=4):
    """Per-frame subject pixels inside the virtual-frame area (before compositing), quarter resolution."""
    bm = cv2.resize(border_mask.astype(np.uint8), (TARGET_W // s, TARGET_H // s), interpolation=cv2.INTER_NEAREST) > 0
    out = np.zeros(len(matte), dtype=np.int64)
    for i in range(len(matte)):
        fr_u8 = matte.frame_u8(i) if hasattr(matte, "frame_u8") else matte.frames[i]
        small = cv2.resize(fr_u8, (TARGET_W // s, TARGET_H // s), interpolation=cv2.INTER_AREA)
        out[i] = int(np.sum((small > 127) & bm)) * s * s
    return out


def smooth_depth_curve(z, median_win=9, mean_win=7):
    """Robust temporal smoothing: centred median (kills spikes from licks / head turns), then moving average."""
    z = np.asarray(z, dtype=np.float32)
    if len(z) == 0:
        return z
    hm, ha = median_win // 2, mean_win // 2
    zm = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(z, (hm, hm), mode="edge"), median_win), axis=1)
    return np.convolve(np.pad(zm, (ha, ha), mode="edge"), np.ones(mean_win, dtype=np.float32) / mean_win,
                       mode="valid").astype(np.float32)


def calibrate_z_frame(z_smooth, manual_z, default_z, auto_depth, quiet=False):
    """Returns (z_frame, mode). Auto: z_frame = 0.58 * z_start + 0.42 * z_end when the subject clearly approaches."""
    n = len(z_smooth)
    if manual_z is not None:
        return float(manual_z), "manual"
    if not auto_depth or n < 8:
        return float(default_z), "default"
    early_end = max(3, int(n * 0.16))
    late_start = int(n * 0.70)
    late_end = max(late_start + 3, int(n * 0.94))
    z_start = float(np.median(z_smooth[:early_end]))
    z_end = float(np.median(z_smooth[late_start:late_end]))
    if not quiet:
        print(f"[PROOF][OBJ-DEPTH] z_start={z_start:.3f}, z_end={z_end:.3f}", flush=True)
    if z_end > z_start + 0.06:
        return float(np.clip(0.58 * z_start + 0.42 * z_end, 0.35, 0.72)), "auto"
    return float(default_z), "default_flat_motion"


def schmitt_pop_target(z_smooth, fps, z_frame, on_margin=POP_ON_MARGIN, off_margin=POP_OFF_MARGIN,
                       min_dwell_sec=POP_MIN_DWELL_SEC, retreat_hold_sec=POP_RETREAT_HOLD_SEC, allow_retreat=True):
    """Hysteresis: pop at depth >= z_frame+on; retreat (if allowed) only after depth <= z_frame-off for retreat_hold_sec."""
    n = len(z_smooth)
    dwell = int(round(min_dwell_sec * fps))
    hold = int(round(retreat_hold_sec * fps))
    target = np.zeros(n, dtype=np.int8)
    state, last_change, below = 0, -10 ** 9, 0
    for i in range(n):
        z = z_smooth[i]
        if state == 0:
            if z >= z_frame + on_margin and i - last_change >= dwell:
                state, last_change = 1, i
        elif allow_retreat:
            below = below + 1 if z <= z_frame - off_margin else 0
            if below >= hold and i - last_change >= dwell:
                state, last_change, below = 0, i, 0
        target[i] = state
    return target


def timed_pop_target(n_frames, fps, pop_t, pop_end_t=None):
    t = np.arange(n_frames) / float(fps)
    target = (t >= float(pop_t)).astype(np.int8)
    if pop_end_t is not None:
        target[t >= float(pop_end_t)] = 0
    return target


def border_touch_target(overlap_px, z_smooth, fps, z_frame, ramp_sec=POP_RAMP_SEC, touch_px=BORDER_TOUCH_PX):
    """Pops so the fade completes as the subject first touches the frame while approaching (no line showing through)."""
    n = len(overlap_px)
    target = np.zeros(n, dtype=np.int8)
    ramp = int(round(ramp_sec * fps))
    for i in range(n):
        if overlap_px[i] >= touch_px and (z_smooth is None or z_smooth[i] >= z_frame - POP_OFF_MARGIN):
            target[max(0, i - ramp):] = 1
            break
    return target


def target_to_eased_pop(target, fps, ramp_sec=POP_RAMP_SEC):
    """0/1 pop-state sequence -> eased opacity ramp (smoothstep). ramp_sec=0 -> instant switch."""
    if ramp_sec <= 0:
        return np.asarray(target, dtype=np.float32)
    step = 1.0 / max(1.0, ramp_sec * fps)
    p, lin = 0.0, np.zeros(len(target), dtype=np.float32)
    for i, t in enumerate(target):
        if t > p:
            p = min(1.0, p + step)
        elif t < p:
            p = max(0.0, p - step)
        lin[i] = p
    return (lin * lin * (3.0 - 2.0 * lin)).astype(np.float32)


def count_transitions(target):
    t = np.asarray(target).astype(np.int8)
    return int(np.sum(t[1:] != t[:-1])) if len(t) > 1 else 0


def _first_on_sec(target, fps):
    return round(int(np.argmax(target > 0)) / fps, 3) if np.any(target > 0) else None


def frame_range_pop_target(n_frames, start_frame, end_frame=None):
    target = np.zeros(n_frames, dtype=np.int8)
    s = max(0, int(start_frame))
    e = n_frames if end_frame is None else min(n_frames, int(end_frame) + 1)
    if s < e:
        target[s:e] = 1
    return target


def build_pop_schedule(z_cat, fps, manual_z, default_z, auto_depth, pop_t=None, pop_end_t=None, ramp_sec=POP_RAMP_SEC,
                       allow_retreat=False, trigger=DEFAULT_POP_TRIGGER, z_p90=None, overlap_px=None,
                       pop_frame_start=None, pop_frame_end=None):
    """
    Pure (unit-tested). Returns (obj_pop float32[N], z_frame, info). Every available trigger's start time is reported
    in info["candidates"] so the most natural one can be chosen on real footage (planb_config pop_trigger / pop_t / pop_frame_start).
    """
    n = len(z_cat) if z_cat is not None else len(overlap_px)
    candidates, z_frame, z_mode = {}, float(manual_z if manual_z is not None else default_z), "manual_or_default"
    z_med_s = None
    if z_cat is not None:
        z_med_s = smooth_depth_curve(z_cat)
        z_frame, z_mode = calibrate_z_frame(z_med_s, manual_z, default_z, auto_depth)
        candidates["median"] = schmitt_pop_target(z_med_s, fps, z_frame, allow_retreat=allow_retreat)
        if z_p90 is not None:
            z90_s = smooth_depth_curve(z_p90)
            zf90, _ = calibrate_z_frame(z90_s, manual_z, default_z, auto_depth, quiet=True)
            candidates["p90"] = schmitt_pop_target(z90_s, fps, zf90, allow_retreat=allow_retreat)
    if overlap_px is not None:
        candidates["border_touch"] = border_touch_target(overlap_px, z_med_s, fps, z_frame, ramp_sec)
    if pop_frame_start is not None:
        candidates["frame_range"] = frame_range_pop_target(n, pop_frame_start, pop_frame_end)
        trigger = "frame_range"
    elif pop_t is not None:
        candidates["manual"] = timed_pop_target(n, fps, pop_t, pop_end_t)
        trigger = "manual"
    if trigger not in candidates:
        fallback = "median" if "median" in candidates else next(iter(candidates))
        print(f"[WARN][POP] trigger '{trigger}' unavailable -> using '{fallback}'", flush=True)
        trigger = fallback
    target = candidates[trigger]
    pop = target_to_eased_pop(target, fps, ramp_sec)
    info = {
        "pop_mode": trigger,
        "z_frame": round(float(z_frame), 4),
        "z_frame_mode": z_mode,
        "pop_transitions": count_transitions(target),
        "pop_start_sec": _first_on_sec(target, fps),
        "ramp_sec": ramp_sec,
        "allow_retreat": allow_retreat,
        "candidates_start_sec": {k: _first_on_sec(v, fps) for k, v in candidates.items()},
    }
    print(f"[PROOF][POP] trigger={trigger} z_frame={z_frame:.3f} transitions={info['pop_transitions']} "
          f"start={info['pop_start_sec']}s | candidates={info['candidates_start_sec']}", flush=True)
    return pop, z_frame, info


# =========================================================================================================
# Stage-level disk cache & subprocess isolation (v4.5.0)
# =========================================================================================================
_ORIG_STAGE_FUNCS = (stage2_birefnet_first_mask, stage3_temporal_matting, stage4_video_depth_anything)


def _stages_are_monkeypatched():
    return (stage2_birefnet_first_mask, stage3_temporal_matting, stage4_video_depth_anything) != _ORIG_STAGE_FUNCS


def episode_cache_dir(ep, cache_root=None):
    root = cache_root or CACHE_ROOT_DIR or os.path.join(WORK_DIR, "cache")
    return os.path.join(root, ep)


def _hash_dict(d):
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def stage_cache_keys(spec, matting_engine):
    """
    Per-stage cache fingerprints. Downstream keys chain upstream keys so:
      - Changing pop_t / pop_trigger / tech / BGM / cover_t reuses Stages 1-4 immediately (0 GPU work).
      - Changing source_video invalidates Stages 1-4 automatically.
      - Changing sr_strength invalidates Stages 1-4; changing matting_engine invalidates Stages 3/3.5/4 only.
    """
    probe = spec.get("probe") or {}
    s1 = _hash_dict({
        "v": "4.9.0",
        "source_sha256": spec.get("source_sha256"),
        "sr_strength": round(float(spec.get("sr_strength", DEFAULT_SR_STRENGTH)), 4),
        "stage1_mode": plan_stage1(probe, spec.get("sr_strength", DEFAULT_SR_STRENGTH)) if probe else "unknown",
        "esrgan_url": PINNED_DEPS["esrgan_url"],
        "esrgan_sha256": PINNED_DEPS.get("esrgan_sha256"),
    })
    s2 = _hash_dict({
        "stage1": s1,
        "birefnet_repo": PINNED_DEPS["birefnet_repo"],
        "birefnet_rev": PINNED_DEPS["birefnet_rev"],
    })
    s3 = _hash_dict({
        "stage2": s2,
        "matting_engine": matting_engine,
        "matanyone2_ref": PINNED_DEPS["matanyone2_ref"],
        "matanyone1_ref": PINNED_DEPS["matanyone1_ref"],
        "matanyone2_hf": PINNED_DEPS["matanyone2_hf"],
        "matanyone2_hf_rev": PINNED_DEPS["matanyone2_hf_rev"],
        "matanyone1_hf": PINNED_DEPS["matanyone1_hf"],
        "matanyone1_hf_rev": PINNED_DEPS["matanyone1_hf_rev"],
        "warmup": N_WARMUP,
        "r_erode": R_ERODE,
        "r_dilate": R_DILATE,
    })
    s35 = _hash_dict({
        "stage3": s3,
        "birefnet_repo": PINNED_DEPS["birefnet_repo"],
        "birefnet_rev": PINNED_DEPS["birefnet_rev"],
        "tech": spec.get("tech"),
    })
    s4 = _hash_dict({
        "stage3": s3,
        "vda_ref": PINNED_DEPS["vda_ref"],
        "vda_hf": PINNED_DEPS["vda_hf"],
        "vda_hf_rev": PINNED_DEPS["vda_hf_rev"],
        "vda_max_res": VDA_MAX_RES,
    })
    return {"stage1": s1, "stage2": s2, "stage3": s3, "stage35": s35, "stage4": s4}


def _done_path(cache_dir, stage_name):
    return os.path.join(cache_dir, f"{stage_name}.done.json")


def _read_stage_done(cache_dir, stage_name, expected_key):
    p = _done_path(cache_dir, stage_name)
    if not os.path.isfile(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("cache_key") != expected_key:
            return None
        return data
    except Exception:
        return None


def _write_stage_done(cache_dir, stage_name, payload):
    os.makedirs(cache_dir, exist_ok=True)
    p = _done_path(cache_dir, stage_name)
    tmp = f"{p}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, p)


def _exec_stage1(job):
    cache_dir = job["cache_dir"]
    spec = job["spec"]
    probe = spec["probe"]
    key = job["cache_keys"]["stage1"]
    first_png = os.path.join(cache_dir, "first_frame.png")
    cached = _read_stage_done(cache_dir, "stage1", key)
    if cached and os.path.isfile(cached.get("work_video", "")) and os.path.isfile(first_png):
        print(f"[PROOF][CACHE-HIT] {spec['episode']} stage1 -> {os.path.basename(cached['work_video'])}", flush=True)
        return cached, True
    os.makedirs(cache_dir, exist_ok=True)
    ts = time.time()
    out_mp4 = os.path.join(cache_dir, "stage1_1080.mp4")
    work_video, fps, n_frames, first_bgr, sr_info = stage1_prepare_video(
        spec["source_video"], out_mp4, probe, spec["sr_strength"]
    )
    assert n_frames == probe["frames"], f"ABORT: Stage 1 produced {n_frames} frames, source has {probe['frames']}."
    ok_w = cv2.imwrite(first_png, first_bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    assert ok_w, f"Failed writing {first_png}"
    data = {
        "cache_key": key,
        "work_video": work_video,
        "first_frame_png": first_png,
        "fps": float(fps),
        "n_frames": int(n_frames),
        "sr_info": sr_info,
        "elapsed_sec": round(time.time() - ts, 1),
    }
    _write_stage_done(cache_dir, "stage1", data)
    return data, False


def _exec_stage2(job, s1):
    cache_dir = job["cache_dir"]
    spec = job["spec"]
    key = job["cache_keys"]["stage2"]
    mask_png = os.path.join(cache_dir, "first_mask.png")
    cached = _read_stage_done(cache_dir, "stage2", key)
    if cached and os.path.isfile(mask_png):
        print(f"[PROOF][CACHE-HIT] {spec['episode']} stage2 -> first_mask.png", flush=True)
        return cached, True
    first_bgr = cv2.imread(s1["first_frame_png"], cv2.IMREAD_COLOR)
    assert first_bgr is not None, f"Cannot read cached first frame: {s1['first_frame_png']}"
    ts = time.time()
    _, birefnet_rev = stage2_birefnet_first_mask(first_bgr, mask_png)
    data = {
        "cache_key": key,
        "mask_png": mask_png,
        "birefnet_rev": birefnet_rev,
        "elapsed_sec": round(time.time() - ts, 1),
    }
    _write_stage_done(cache_dir, "stage2", data)
    return data, False


def _exec_stage3(job, s1, s2):
    cache_dir = job["cache_dir"]
    spec = job["spec"]
    key = job["cache_keys"]["stage3"]
    n_frames = int(s1["n_frames"])
    pha_dir = os.path.join(cache_dir, "pha")
    cached = _read_stage_done(cache_dir, "stage3", key)
    if cached and os.path.isdir(pha_dir):
        try:
            matte_src = validate_png_matte_dir(pha_dir, n_frames, verify_decode=True)
            print(f"[PROOF][CACHE-HIT] {spec['episode']} stage3 -> {n_frames} lossless PNGs in pha/", flush=True)
            return cached, matte_src, True
        except Exception as e:
            print(f"[WARN][CACHE] {spec['episode']} stage3 cache invalid ({e}); re-running matting.", flush=True)
    ts = time.time()
    mat_out = os.path.join(cache_dir, "mat_out")
    if stage3_temporal_matting is _ORIG_STAGE_FUNCS[1]:
        matte_src, matting_info = stage3_temporal_matting(
            s1["work_video"], s2["mask_png"], mat_out, n_frames,
            engine=job["matting_engine"],
            out_pha_dir=pha_dir,
            allow_upstream_fallback=bool(job.get("allow_upstream_matting_fallback", False)),
        )
    else:
        # Monkeypatched test hook (keeps exact 5-arg v4.4 signature)
        matte_src, matting_info = stage3_temporal_matting(
            s1["work_video"], s2["mask_png"], mat_out, n_frames, job["matting_engine"]
        )
    assert len(matte_src) == n_frames, f"ABORT: matte has {len(matte_src)} frames, video has {n_frames}."
    has_disk_pha = isinstance(matte_src, DiskMatteSource)
    data = {
        "cache_key": key,
        "pha_dir": pha_dir if has_disk_pha else None,
        "n_frames": n_frames,
        "matte_info": matte_src.info,
        "matting_info": matting_info,
        "elapsed_sec": round(time.time() - ts, 1),
    }
    if has_disk_pha:
        _write_stage_done(cache_dir, "stage3", data)
    print(f"[PROOF][MATTE] source={matte_src.kind} frames={len(matte_src)} engine={matting_info['engine']} mode={matting_info['mode']}", flush=True)
    return data, matte_src, False


def _exec_stage35(job, s1, s3, matte_src=None):
    """v4.7.0 Stage 3.5: Independent BiRefNet full-frame cross-verification (production vs verification separated)."""
    cache_dir = job["cache_dir"]
    spec = job["spec"]
    key = job["cache_keys"]["stage35"]
    n_frames = int(s1["n_frames"])
    verify_json = os.path.join(cache_dir, "stage35_birefnet_verify.json")
    ref_pha_dir = os.path.join(cache_dir, "ref_pha")
    cached = _read_stage_done(cache_dir, "stage35", key)
    if cached and os.path.isfile(verify_json):
        print(f"[PROOF][CACHE-HIT] {spec['episode']} stage35 -> stage35_birefnet_verify.json", flush=True)
        return cached, True
    if matte_src is None:
        matte_src = validate_png_matte_dir(s3["pha_dir"], n_frames, verify_decode=False)
    border_mask = get_frame_border_mask(spec["tech"])
    ts = time.time()
    payload = stage35_birefnet_verify(
        s1["work_video"], matte_src, verify_json,
        ref_pha_dir=ref_pha_dir,
        border_mask=border_mask,
        birefnet_repo=PINNED_DEPS["birefnet_repo"],
        birefnet_rev=PINNED_DEPS["birefnet_rev"],
    )
    data = {
        "cache_key": key,
        "verify_json": verify_json,
        "ref_pha_dir": ref_pha_dir,
        "verifier_repo": payload.get("verifier_repo", PINNED_DEPS["birefnet_repo"]),
        "verifier_rev_requested": payload.get("verifier_rev_requested", PINNED_DEPS["birefnet_rev"]),
        "verifier_rev_resolved": payload.get("verifier_rev_resolved"),
        "coverage_ratio": payload.get("coverage_ratio"),
        "total_frames": payload["total_frames"],
        "saved_ref_count": len(payload.get("saved_ref_frames", [])),
        "elapsed_sec": round(time.time() - ts, 1),
    }
    _write_stage_done(cache_dir, "stage35", data)
    return data, False


def _exec_stage4(job, s1, s3, matte_src=None):
    cache_dir = job["cache_dir"]
    spec = job["spec"]
    key = job["cache_keys"]["stage4"]
    n_frames = int(s1["n_frames"])
    depth_json = os.path.join(cache_dir, "stage4_depth.json")
    cached = _read_stage_done(cache_dir, "stage4", key)
    if cached and os.path.isfile(depth_json):
        print(f"[PROOF][CACHE-HIT] {spec['episode']} stage4 -> stage4_depth.json", flush=True)
        return cached, True
    if matte_src is None:
        matte_src = validate_png_matte_dir(s3["pha_dir"], n_frames, verify_decode=False)
    ts = time.time()
    vda_out = os.path.join(cache_dir, "vda_out")
    if stage4_video_depth_anything is _ORIG_STAGE_FUNCS[2]:
        depths_norm = stage4_video_depth_anything(s1["work_video"], vda_out, max_res=VDA_MAX_RES)
    else:
        depths_norm = stage4_video_depth_anything(s1["work_video"], vda_out)
    assert len(depths_norm) == n_frames, f"ABORT: depth has {len(depths_norm)} frames, video has {n_frames}."
    z_med, z_p90 = measure_subject_depth_both(iter(matte_src), depths_norm, n_frames)
    del depths_norm
    shutil.rmtree(vda_out, ignore_errors=True)      # discard raw depths.npy immediately (only curves are needed)
    gc.collect()
    vda_ckpt_path = os.path.join(VDA_DIR, "checkpoints", "video_depth_anything_vits.pth")
    curves = {
        "z_med": [round(float(x), 6) for x in z_med],
        "z_p90": [round(float(x), 6) for x in z_p90],
        "depth_frames": n_frames,
    }
    tmp = f"{depth_json}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(curves, f)
    os.replace(tmp, depth_json)
    data = {
        "cache_key": key,
        "depth_json": depth_json,
        "depth_frames": n_frames,
        "vda_max_res": VDA_MAX_RES,
        "vda_git_sha": get_git_head_sha(VDA_DIR),
        "vda_ckpt_sha256": sha256_file(vda_ckpt_path) if os.path.exists(vda_ckpt_path) else None,
        "elapsed_sec": round(time.time() - ts, 1),
    }
    _write_stage_done(cache_dir, "stage4", data)
    return data, False


class _OverlayMatteSource:
    """Thin O(1)-RAM wrapper returning accepted repaired alpha PNG if present, otherwise base matte."""

    def __init__(self, base_matte, override_dir):
        self.base = base_matte
        self.override_dir = override_dir
        self.kind = base_matte.kind
        self.info = dict(base_matte.info)

    def __len__(self):
        return len(self.base)

    def has_override(self, i):
        return os.path.isfile(os.path.join(self.override_dir, f"{i:05d}.png"))

    def frame_u8(self, i):
        p = os.path.join(self.override_dir, f"{i:05d}.png")
        if os.path.isfile(p):
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g is not None:
                return align_alpha_frame(g)[0]
        return self.base.frame_u8(i)

    def alpha(self, i):
        return self.frame_u8(i).astype(np.float32) / 255.0

    def __iter__(self):
        for i in range(len(self.base)):
            yield self.alpha(i)


def _export_suspect_triptychs_from_files(work_video, out_mp4, matte, suspect_details, out_dir,
                                         max_triptychs=MAX_SUSPECT_TRIPTYCHS):
    """Export full-res [Raw | Alpha | Composited] triptychs only for flagged suspect frame indices (O(1) RAM)."""
    if not suspect_details:
        return []
    selected = suspect_details[:max_triptychs]
    cap_raw = cv2.VideoCapture(work_video)
    cap_cmp = cv2.VideoCapture(out_mp4)
    paths = []
    try:
        for item in selected:
            idx = int(item["frame"])
            cap_raw.set(cv2.CAP_PROP_POS_FRAMES, idx)
            cap_cmp.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok_r, raw_fr = cap_raw.read()
            ok_c, cmp_fr = cap_cmp.read()
            if not ok_r or not ok_c:
                continue
            alp = matte.alpha(idx)
            paths.append(export_suspect_triptych(idx, raw_fr, alp, cmp_fr, item["reasons"], out_dir))
    finally:
        cap_raw.release()
        cap_cmp.release()
    return paths


def _exec_stage5(job, s1, s2, s3, s4, matte_src=None, s35=None):
    """
    v4.7.0 Stage 5: O(1)-RAM 1080P compositing + RAFT/DIS optical-flow temporal audit + 12D S/A/B/C/D veto-first
    scorecard + optional --auto-repair closed loop with rollback + 100% numbered review sheets + audio loudnorm + atomic delivery.
    """
    t_stage5 = time.time()
    spec = job["spec"]
    ep, fdir, tech, in_mp4 = spec["episode"], spec["folder"], spec["tech"], spec["source_video"]
    probe = spec["probe"]
    cache_dir = job["cache_dir"]
    bgm_dir = job["bgm_dir"]
    matting_engine = job["matting_engine"]
    auto_depth = bool(job["auto_depth"])
    render_key_value = job.get("render_key")
    env_meta = job.get("env_meta") or {}
    timings = dict(job.get("timings") or {})
    profile_name = job.get("profile", "standard")
    profile = load_profile(profile_name)
    run_mode = job.get("run_mode") or ("cpu_patch" if job.get("patch_frames") else "full_render")
    allow_gpu_repair = bool(job.get("allow_gpu_repair", run_mode != "cpu_patch"))
    use_optical_flow = bool(job.get("optical_flow", True))
    auto_repair_on = bool(job.get("auto_repair", False))
    max_repair_rounds = int(job.get("max_repair_rounds") or profile.get("max_repair_rounds", 3))
    enable_sam2 = bool(job.get("enable_sam2", False)) and allow_gpu_repair
    export_review_sheets_on = bool(job.get("export_review_sheets", True))

    m_num = re.search(r"(\d+)$", ep)
    ep_seed = int(m_num.group(1)) if m_num else sum(ord(c) for c in ep)
    finals = deliverable_paths(fdir, ep, spec["expected_duration_sec"])
    review_final_dir = os.path.join(fdir, f"{ep}-全帧复核")
    repair_history_final = os.path.join(fdir, f"{ep}-repair-history.jsonl")
    quality_summary_final = os.path.join(fdir, f"{ep}-quality-summary.json")
    stage_dir = os.path.join(cache_dir, "stage")
    if os.path.exists(stage_dir):
        shutil.rmtree(stage_dir)
    os.makedirs(stage_dir, exist_ok=True)
    stage = {k: os.path.join(stage_dir, os.path.basename(v)) for k, v in finals.items()}
    stage_review_dir = os.path.join(stage_dir, f"{ep}-全帧复核")
    stage_repair_history = os.path.join(stage_dir, f"{ep}-repair-history.jsonl")
    stage_quality_summary = os.path.join(stage_dir, f"{ep}-quality-summary.json")

    work_video = s1["work_video"]
    fps = float(s1["fps"])
    n_frames = int(s1["n_frames"])
    sr_info = s1["sr_info"]
    dur_sec = n_frames / fps

    border_mask = get_frame_border_mask(tech)
    pop_region_mask = build_pop_region_mask(spec.get("pop_region", "all"))
    z_thresh = spec["manual_z"] if spec["manual_z"] is not None else spec["default_z"]
    matte = matte_src
    birefnet_rev = s2["birefnet_rev"] if s2 else None
    matting_info = s3["matting_info"] if s3 else None

    if matte is None:
        assert s3 and s3.get("pha_dir"), f"Missing cached PNG matte directory for {ep}"
        matte = validate_png_matte_dir(s3["pha_dir"], n_frames, verify_decode=True)

    # Load Stage 3.5 BiRefNet independent verification metrics if available
    birefnet_verify_map = {}
    ref_pha_dir = None
    if s35 and os.path.isfile(s35.get("verify_json", "")):
        with open(s35["verify_json"], "r", encoding="utf-8") as f:
            vdata = json.load(f)
        for item in vdata.get("frames", []):
            f_i = int(item["frame"])
            birefnet_verify_map[f_i] = {k: v for k, v in item.items() if k != "frame"}
        if s35.get("ref_pha_dir") and os.path.isdir(s35["ref_pha_dir"]):
            ref_pha_dir = s35["ref_pha_dir"]

    overlap_pre = subject_border_overlap(matte, border_mask)
    z_med = z_p90 = None
    skip_depth_s5, _ = should_skip_depth_stage(spec, profile)
    if not skip_depth_s5 and s4 and os.path.isfile(s4.get("depth_json", "")):
        with open(s4["depth_json"], "r", encoding="utf-8") as f:
            curves = json.load(f)
        z_med = np.asarray(curves["z_med"], dtype=np.float32)
        z_p90 = np.asarray(curves["z_p90"], dtype=np.float32)
    obj_pop, z_thresh, pop_info = build_pop_schedule(
        z_med, fps, spec["manual_z"], spec["default_z"], auto_depth,
        pop_t=spec["pop_t"], pop_end_t=spec["pop_end_t"],
        pop_frame_start=spec.get("pop_frame_start"), pop_frame_end=spec.get("pop_frame_end"),
        ramp_sec=spec["pop_ramp_sec"], allow_retreat=spec["pop_allow_retreat"],
        trigger=spec["pop_trigger"], z_p90=z_p90, overlap_px=overlap_pre)

    fixes_by_frame, fixes_meta = load_frame_fixes(fdir, n_frames, explicit_path=job.get("frame_fixes_path"))
    if fixes_meta["fixed_frames"]:
        print(f"[PROOF][FRAME-FIXES] {ep}: loaded {fixes_meta['rule_count']} rule(s) covering "
              f"{len(fixes_meta['fixed_frames'])} frame(s): {fixes_meta['fixed_frames'][:20]}", flush=True)

    # ---- encode graph ------------------------------------------------------------------------------------
    bgm_path = pick_bgm_track(bgm_dir, ep, ep_seed)
    loudnorm_on = bool(spec.get("loudnorm_enabled", True))
    target_lufs = float(spec.get("target_lufs", TARGET_LUFS))
    a_inputs, a_filter, a_map = build_audio_args(
        in_mp4, probe["has_audio"], bgm_path, dur_sec, loudnorm=loudnorm_on, target_lufs=target_lufs
    )
    ff_cmd = ["ffmpeg", "-y", "-v", "warning", "-f", "rawvideo", "-vcodec", "rawvideo",
              "-s", f"{TARGET_W}x{TARGET_H}", "-pix_fmt", "bgr24", "-r", f"{fps:.6f}", "-i", "-"]
    ff_cmd += a_inputs + a_filter + a_map
    ff_cmd += ["-c:v", "libx264", "-crf", "17", "-preset", "slow", "-g", "48", "-keyint_min", "24", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", stage["mp4"]]

    overlay = build_static_overlay(tech)
    open_window_mask = overlay["Fa"] <= 1e-3
    cover_windows = build_cover_windows(dur_sec, cover_t=spec["cover_t"], custom_window=spec["cover_window"])
    flow_engine = OpticalFlowEngine(prefer_raft=(run_mode != "cpu_patch")) if use_optical_flow else None
    biref_cache = {}

    def _run_composite_pass(active_matte, compute_flow=True, encode_mp4=True):
        best_win = [None, None, None]
        cap_up = cv2.VideoCapture(work_video)
        proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE) if encode_mp4 else None
        prev_keep = prev_alpha = prev_sig = prev_ov_px = prev_raw = None
        ej, ov_frames, qc_recs, thumbs = [], [], [], []
        applied_log = {}
        written_cnt = 0
        try:
            for i in range(n_frames):
                ret, fr = cap_up.read()
                assert ret, f"Working video ended early at frame {i}/{n_frames}"
                is_auto_overridden = isinstance(active_matte, _OverlayMatteSource) and active_matte.has_override(i)
                alpha_f32 = active_matte.alpha(i)
                if not is_auto_overridden:
                    alpha_f32, prev_keep = refine_alpha(alpha_f32, prev_keep)
                sig = motion_signature(fr)
                frame_rules = fixes_by_frame.get(i)
                pop_w = float(obj_pop[i])
                applied_a = []
                if frame_rules:
                    alpha_f32, pop_ovr, applied_a = apply_frame_alpha_fixes(
                        i, alpha_f32, fr, frame_rules, active_matte, fdir, n_frames,
                        biref_cache=biref_cache, allow_gpu=allow_gpu_repair, flow_engine=flow_engine,
                    )
                    if pop_ovr is not None:
                        pop_w = pop_ovr
                elif not is_auto_overridden:
                    alpha_f32 = stabilize_alpha(alpha_f32, prev_alpha, sig, prev_sig)
                if prev_alpha is not None and pop_w > 0.5:
                    band = (alpha_f32 > 0.05) & (alpha_f32 < 0.95)
                    if band.any():
                        ej.append(float(np.mean(np.abs(alpha_f32[band] - prev_alpha[band]))))
                comp, _, eff_a, ov_px = composite_depth_3d(
                    fr, alpha_f32, None, tech, z_thresh, border_mask=border_mask,
                    obj_pop_weight=pop_w, overlay=overlay, linear=spec["composite_linear"],
                    return_overlap_px=True, pop_region_mask=pop_region_mask)
                applied_c = []
                if frame_rules:
                    comp, applied_c = apply_frame_comp_fixes(i, comp, frame_rules, fdir)
                if applied_a or applied_c:
                    applied_log[str(i)] = applied_a + applied_c

                fw_mae = None
                fw_reliable = True
                fw_scene_cut = False
                if compute_flow and flow_engine is not None and prev_raw is not None and prev_alpha is not None:
                    fw_info = flow_engine.warp_alpha_error_detailed(prev_raw, fr, prev_alpha, alpha_f32)
                    fw_mae = fw_info["mae"]
                    fw_reliable = fw_info["flow_reliable"]
                    fw_scene_cut = fw_info["scene_cut"]

                b_metrics = birefnet_verify_map.get(i)
                if is_auto_overridden and ref_pha_dir:
                    rp = os.path.join(ref_pha_dir, f"{i:05d}.png")
                    if os.path.isfile(rp):
                        rg = cv2.imread(rp, cv2.IMREAD_GRAYSCALE)
                        if rg is not None:
                            b_metrics = compare_matte_vs_reference(alpha_f32, align_alpha_frame(rg)[0].astype(np.float32) / 255.0, border_mask)

                rec = analyze_frame_qc(
                    i, fps, alpha_f32, prev_alpha, eff_a, border_mask, ov_px, prev_ov_px, pop_w,
                    raw_bgr=fr, comp_bgr=comp, flow_warp_mae=fw_mae,
                    birefnet_metrics=b_metrics, open_window_mask=open_window_mask,
                    flow_reliable=fw_reliable, scene_cut=fw_scene_cut,
                )
                qc_recs.append(rec)
                thumbs.append(cv2.resize(comp, (REVIEW_THUMB_W, REVIEW_THUMB_H), interpolation=cv2.INTER_AREA))
                ov_frames.append(ov_px)
                prev_alpha, prev_sig, prev_ov_px, prev_raw = alpha_f32, sig, ov_px, fr

                if proc is not None:
                    proc.stdin.write(np.ascontiguousarray(comp).tobytes())
                written_cnt += 1

                t_sec = i / fps
                for wi, (ta, tb) in enumerate(cover_windows):
                    if ta <= t_sec < tb and (i % 3 == 0):
                        sc, crop_y, metrics = score_cover_crops(comp, alpha_f32, eff_a, border_mask, tech)
                        if best_win[wi] is None or sc > best_win[wi][0]:
                            best_win[wi] = (sc, t_sec, comp[crop_y:crop_y + COVER_H].copy(), metrics)
                if i % 48 == 0:
                    print(f"  [HEARTBEAT][COMPOSITE] {i}/{n_frames} frames...", flush=True)
        finally:
            cap_up.release()
            if proc is not None:
                proc.stdin.close()
                proc.wait()
        if proc is not None:
            assert proc.returncode == 0, f"ffmpeg failed on {ep}"
        assert written_cnt == n_frames, f"ABORT: wrote {written_cnt} frames, expected {n_frames}"
        return best_win, ej, ov_frames, qc_recs, thumbs, applied_log

    ts = time.time()
    defer_encode = bool(auto_repair_on and max_repair_rounds > 0)
    best_per_win, edge_jitter, overlap_px_frames, frame_qc_records, thumbs_bgr, applied_fixes_log = _run_composite_pass(
        matte, encode_mp4=not defer_encode
    )
    if defer_encode:
        timings["preview_audit_sec"] = round(time.time() - ts, 1)
    else:
        timings["composite_sec"] = round(time.time() - ts, 1)
        timings["composite_ms_per_frame"] = round(1000 * timings["composite_sec"] / max(1, n_frames), 1)

    frame_qc = summarize_frame_qc(ep, frame_qc_records, profile=profile, expected_frames=n_frames)
    initial_score_snapshot = {
        "overall_grade": frame_qc["overall_grade"],
        "avg_score_12d": frame_qc["avg_score_12d"],
        "min_score_12d": frame_qc["min_score_12d"],
        "grade_counts": dict(frame_qc["grade_counts"]),
        "suspect_count": frame_qc["suspect_count"],
    }
    working_matte = matte
    auto_repair_summary = {
        "enabled": auto_repair_on,
        "allow_gpu_repair": allow_gpu_repair,
        "rounds_executed": 0,
        "rollback_by_round": {},
        "accepted_frames": [],
        "rolled_back_frames": [],
        "initial_suspect_count": frame_qc["suspect_count"],
        "final_suspect_count": frame_qc["suspect_count"],
    }

    # ---- v4.7.6 --auto-repair closed loop: staged escalation + unified refine baseline + dual-neighbor guard ---
    if auto_repair_on and frame_qc["suspect_details"] and max_repair_rounds > 0:
        repaired_dir = os.path.join(cache_dir, "repaired_pha")
        if os.path.exists(repaired_dir):
            shutil.rmtree(repaired_dir)
        os.makedirs(repaired_dir, exist_ok=True)
        working_matte = _OverlayMatteSource(matte, repaired_dir)
        accepted_set, rolled_back_set = set(), set()

        def _std_alpha(idx_f):
            raw_a = working_matte.alpha(idx_f)
            if working_matte.has_override(idx_f):
                return raw_a
            return refine_alpha(raw_a)[0]

        for r_idx in range(1, max_repair_rounds + 1):
            plan = plan_auto_repair_actions(
                frame_qc["suspect_details"], n_frames,
                round_idx=r_idx, enable_sam2=enable_sam2, ref_pha_dir=ref_pha_dir,
                allow_gpu=allow_gpu_repair, use_flow_interp=(flow_engine is not None),
            )
            if not plan:
                break
            auto_repair_summary["rounds_executed"] = r_idx
            round_accepted = 0
            round_rolled_back = 0
            cap_rep = cv2.VideoCapture(work_video)

            def _read_video_frame(idx_q):
                if idx_q < 0 or idx_q >= n_frames:
                    return None
                cap_rep.set(cv2.CAP_PROP_POS_FRAMES, int(idx_q))
                ok_q, fr_q = cap_rep.read()
                return fr_q if ok_q else None

            try:
                for f_idx in sorted(plan.keys()):
                    rules = plan[f_idx]
                    raw_fr = _read_video_frame(f_idx)
                    if raw_fr is None:
                        continue
                    prev_fr = _read_video_frame(f_idx - 1) if f_idx > 0 else None
                    next_fr = _read_video_frame(f_idx + 1) if (f_idx + 1 < n_frames) else None

                    before_rec = frame_qc_records[f_idx]
                    before_sc = float(before_rec.get("score_12d", 0.0))
                    before_v = len(before_rec.get("vetoes", []))
                    cur_a = _std_alpha(f_idx)
                    prev_a = _std_alpha(f_idx - 1) if f_idx > 0 else None
                    pop_w_f = float(obj_pop[f_idx])
                    prev_ov = overlap_px_frames[f_idx - 1] if f_idx > 0 else None

                    cand_a, pop_ovr, applied = apply_frame_alpha_fixes(
                        f_idx, cur_a, raw_fr, rules, working_matte, fdir, n_frames,
                        biref_cache=biref_cache, allow_gpu=allow_gpu_repair,
                        flow_engine=flow_engine, frame_reader_fn=_read_video_frame,
                    )
                    if not any(rule["action"] == "replace_alpha" for rule in rules):
                        cand_a = refine_alpha(cand_a)[0]
                    if pop_ovr is not None:
                        pop_w_f = pop_ovr
                    cand_comp, _, cand_eff_a, cand_ov_px = composite_depth_3d(
                        raw_fr, cand_a, None, tech, z_thresh, border_mask=border_mask,
                        obj_pop_weight=pop_w_f, overlay=overlay, linear=spec["composite_linear"],
                        return_overlap_px=True, pop_region_mask=pop_region_mask,
                    )
                    cand_fw = None
                    cand_fw_rel = True
                    cand_fw_cut = False
                    if flow_engine is not None and prev_fr is not None and prev_a is not None:
                        fw_c = flow_engine.warp_alpha_error_detailed(prev_fr, raw_fr, prev_a, cand_a)
                        cand_fw, cand_fw_rel, cand_fw_cut = fw_c["mae"], fw_c["flow_reliable"], fw_c["scene_cut"]

                    used_biref_repair = any(
                        rule["action"] == "re_segment_birefnet" or rule.get("_from_birefnet_ref")
                        for rule in rules
                    )
                    cand_b = birefnet_verify_map.get(f_idx)
                    if ref_pha_dir:
                        rp = os.path.join(ref_pha_dir, f"{f_idx:05d}.png")
                        if os.path.isfile(rp):
                            rg = cv2.imread(rp, cv2.IMREAD_GRAYSCALE)
                            if rg is not None:
                                cand_b = compare_matte_vs_reference(
                                    cand_a, align_alpha_frame(rg)[0].astype(np.float32) / 255.0, border_mask
                                )

                    cand_rec = analyze_frame_qc(
                        f_idx, fps, cand_a, prev_a, cand_eff_a, border_mask, cand_ov_px, prev_ov, pop_w_f,
                        raw_bgr=raw_fr, comp_bgr=cand_comp, flow_warp_mae=cand_fw,
                        birefnet_metrics=cand_b, open_window_mask=open_window_mask,
                        flow_reliable=cand_fw_rel, scene_cut=cand_fw_cut,
                    )
                    cand_sc = score_frame_12d(cand_rec, profile=profile)

                    indep_ok = True
                    if used_biref_repair:
                        edge_ok = cand_rec["border_semi_alpha_ratio"] <= float(before_rec.get("border_semi_alpha_ratio", 0.0)) + 0.04
                        blob_ok = cand_rec["floating_blob_px"] <= int(before_rec.get("floating_blob_px", 0)) + 80
                        flow_ok = True
                        if cand_fw is not None and before_rec.get("flow_warp_mae") is not None:
                            flow_ok = cand_fw <= float(before_rec["flow_warp_mae"]) + 0.04
                        indep_ok = bool(edge_ok and blob_ok and flow_ok)

                    next_nbr_delta = 0.0
                    if f_idx + 1 < n_frames:
                        next_a = _std_alpha(f_idx + 1)
                        old_n_rec = frame_qc_records[f_idx + 1]
                        cand_n_rec = dict(old_n_rec)
                        inter = int(((next_a > 0.5) & (cand_a > 0.5)).sum())
                        union = int(((next_a > 0.5) | (cand_a > 0.5)).sum())
                        cand_n_rec["alpha_iou_prev"] = round(inter / float(max(1, union)), 4)
                        if flow_engine is not None and next_fr is not None:
                            fw_n = flow_engine.warp_alpha_error_detailed(raw_fr, next_fr, cand_a, next_a)
                            cand_n_rec["flow_warp_mae"] = round(float(fw_n["mae"]), 4)
                            cand_n_rec["flow_reliable"] = fw_n["flow_reliable"]
                        nbr_sc = score_frame_12d(cand_n_rec, profile=profile)
                        next_nbr_delta = nbr_sc["score"] - float(old_n_rec.get("score_12d", nbr_sc["score"]))

                    prev_nbr_delta = 0.0
                    if f_idx > 0 and prev_a is not None and before_rec.get("flow_warp_mae") is not None and cand_fw is not None:
                        prev_nbr_delta = min(0.0, (float(before_rec["flow_warp_mae"]) - cand_fw) * 10.0)

                    accepted, verdict = evaluate_repair_acceptance(
                        before_sc, cand_sc["score"], before_v, len(cand_sc["vetoes"]),
                        neighbor_score_delta=next_nbr_delta,
                        prev_neighbor_delta=prev_nbr_delta,
                        self_verify_biased=used_biref_repair,
                        independent_evidence_ok=indep_ok,
                    )
                    append_repair_history(stage_repair_history, {
                        "episode": ep,
                        "round": r_idx,
                        "frame": f_idx,
                        "actions": applied,
                        "before_score": before_sc,
                        "after_score": cand_sc["score"],
                        "before_vetoes": before_v,
                        "after_vetoes": len(cand_sc["vetoes"]),
                        "neighbor_delta": round(float(next_nbr_delta), 3),
                        "prev_neighbor_delta": round(float(prev_nbr_delta), 3),
                        "self_verify_biased": used_biref_repair,
                        "independent_evidence_ok": indep_ok,
                        "accepted": accepted,
                        "verdict": verdict,
                    })
                    if accepted:
                        cv2.imwrite(
                            os.path.join(repaired_dir, f"{f_idx:05d}.png"),
                            np.clip(cand_a * 255.0 + 0.5, 0, 255).astype(np.uint8),
                            [int(cv2.IMWRITE_PNG_COMPRESSION), 1],
                        )
                        frame_qc_records[f_idx] = cand_rec
                        overlap_px_frames[f_idx] = cand_ov_px
                        accepted_set.add(f_idx)
                        round_accepted += 1
                    else:
                        rolled_back_set.add(f_idx)
                        round_rolled_back += 1
            finally:
                cap_rep.release()

            auto_repair_summary["rollback_by_round"][str(r_idx)] = round_rolled_back
            frame_qc = summarize_frame_qc(ep, frame_qc_records, profile=profile, expected_frames=n_frames)
            print(f"[PROOF][AUTO-REPAIR] {ep} round {r_idx}: planned={len(plan)} accepted={round_accepted} "
                  f"rolled_back={round_rolled_back} remaining_suspects={frame_qc['suspect_count']} grade={frame_qc['overall_grade']}", flush=True)
            if frame_qc["suspect_count"] == 0:
                break
            if round_accepted == 0 and (r_idx >= 3 or not allow_gpu_repair):
                break

        auto_repair_summary["accepted_frames"] = sorted(accepted_set)
        auto_repair_summary["rolled_back_frames"] = sorted(rolled_back_set - accepted_set)
        auto_repair_summary["final_suspect_count"] = frame_qc["suspect_count"]
        unload_repair_models(biref_cache, keep_keys=("birefnet_resolved_rev", "sam2_resolved_rev"))

    if defer_encode:
        print(f"[PROOF][SINGLE-ENCODE] Encoding final MP4 once (accepted_repairs={len(auto_repair_summary['accepted_frames'])})...", flush=True)
        ts_enc = time.time()
        best_per_win, edge_jitter, overlap_px_frames, frame_qc_records, thumbs_bgr, applied_fixes_log = _run_composite_pass(
            working_matte, encode_mp4=True
        )
        timings["composite_sec"] = round(time.time() - ts_enc, 1)
        timings["composite_ms_per_frame"] = round(1000 * timings["composite_sec"] / max(1, n_frames), 1)
        frame_qc = summarize_frame_qc(ep, frame_qc_records, profile=profile, expected_frames=n_frames)
        auto_repair_summary["final_suspect_count"] = frame_qc["suspect_count"]

    flow_backend = flow_engine.backend if flow_engine is not None else "disabled"
    flow_weights = flow_engine.weights_info if flow_engine is not None else None
    stage5_biref_rev = biref_cache.get("birefnet_resolved_rev")
    stage5_sam2_rev = biref_cache.get("sam2_resolved_rev")
    if flow_engine is not None:
        flow_engine.close()
    if biref_cache:
        unload_repair_models(biref_cache)
        biref_cache.clear()
        free_vram()

    # ---- v4.9.0 full-frame QC report + on-demand numbered review sheets & suspect triptychs ----
    all_fixed_frames = sorted(set(fixes_meta["fixed_frames"]) | set(auto_repair_summary["accepted_frames"]))
    frame_grades = {int(r["frame"]): r.get("grade", "") for r in frame_qc["frames"]}
    if export_review_sheets_on:
        sheet_paths = build_all_frame_review_sheets(
            thumbs_bgr, stage_review_dir,
            suspect_set=frame_qc["suspect_frames"],
            fixed_set=all_fixed_frames,
            frame_grades=frame_grades,
        )
        del thumbs_bgr
        triptych_paths = _export_suspect_triptychs_from_files(
            work_video, stage["mp4"], working_matte, frame_qc["suspect_details"],
            os.path.join(stage_review_dir, "suspects"),
        )
    else:
        del thumbs_bgr
        sheet_paths = []
        triptych_paths = []
    frame_qc["profile"] = profile_name
    frame_qc["optical_flow_backend"] = flow_backend
    frame_qc["birefnet_verify_enabled"] = bool(birefnet_verify_map)
    frame_qc["auto_repair"] = auto_repair_summary
    frame_qc["review_sheets_exported"] = export_review_sheets_on
    frame_qc["review_sheets"] = [os.path.basename(p) for p in sheet_paths]
    frame_qc["suspect_triptychs"] = [os.path.basename(p) for p in triptych_paths]
    with open(stage["frame_qc"], "w", encoding="utf-8") as f:
        json.dump(frame_qc, f, ensure_ascii=False, indent=2)
    print(f"[PROOF][FRAME-QC] {ep}: audited {frame_qc['total_frames']}/{n_frames} frames (100%) | "
          f"grade={frame_qc['overall_grade']} avg12D={frame_qc['avg_score_12d']} min12D={frame_qc['min_score_12d']} | "
          f"grades={frame_qc['grade_counts']} | suspects={frame_qc['suspect_count']} {frame_qc['suspect_frames'][:15]} | "
          f"flow={flow_backend} | birefnet_verify={bool(birefnet_verify_map)} | "
          f"sheets={len(sheet_paths)} | triptychs={len(triptych_paths)}", flush=True)

    valid_cands = [c for c in best_per_win if c is not None]
    cover_cand_meta = []
    if valid_cands:
        best_overall = max(valid_cands, key=lambda x: x[0])
        cv2.imwrite(stage["cover"], best_overall[2], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        tiles = []
        for idx_c, (sc, ts_c, img34, metrics) in enumerate(valid_cands, 1):
            sm = cv2.resize(img34, (540, 720), interpolation=cv2.INTER_AREA)
            cv2.putText(sm, f"#{idx_c} t={ts_c:.2f}s pop={metrics['visible_pop_px']}px", (16, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(sm)
            cover_cand_meta.append({"index": idx_c, "time_sec": round(ts_c, 3), **metrics})
        cv2.imwrite(stage["cover3"], np.hstack(tiles), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    pop_vis = summarize_pop_visibility(overlap_px_frames, fps, spec["qc_min_pop_frame_px"])
    qc_report = run_automated_qc(
        ep=ep, stage_mp4=stage["mp4"], stage_qc_grid_jpg=stage["grid"],
        expected_duration_sec=spec["expected_duration_sec"], expected_fps=spec["expected_fps"],
        expected_frames=n_frames, matte_frames=len(working_matte), tech=tech,
        pop_transitions=pop_info.get("pop_transitions"), pop_visibility=pop_vis,
        min_pop_px=spec["qc_min_pop_px"], min_pop_sec=spec["qc_min_pop_sec"],
        extra_metrics={
            "edge_alpha_jitter_mean": round(float(np.mean(edge_jitter)), 5) if edge_jitter else 0.0,
            "edge_alpha_jitter_p95": round(float(np.percentile(edge_jitter, 95)), 5) if edge_jitter else 0.0,
            "occlusion_rule": "virtual_frame_pop_out",
            "scorecard_12d": {
                "profile": profile_name,
                "overall_grade": frame_qc["overall_grade"],
                "avg_score_12d": frame_qc["avg_score_12d"],
                "min_score_12d": frame_qc["min_score_12d"],
                "grade_counts": frame_qc["grade_counts"],
                "veto_frame_count": frame_qc["veto_frame_count"],
                "optical_flow_backend": flow_backend,
                "birefnet_verify_enabled": bool(birefnet_verify_map),
            },
            "all_frame_audit": {
                "total_frames": frame_qc["total_frames"],
                "suspect_count": frame_qc["suspect_count"],
                "suspect_frames": frame_qc["suspect_frames"],
                "review_sheets": frame_qc["review_sheets"],
                "suspect_triptychs": frame_qc["suspect_triptychs"],
            },
        },
    )

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    total_elapsed = round(time.time() - float(job.get("started_at", t_stage5)), 2)
    manifest = {
        "pipeline_version": PIPELINE_VERSION,
        "pipeline_git_sha": get_git_head_sha(repo_root),
        "profile": profile_name,
        "render_key": render_key_value,
        "rendered_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_sec": total_elapsed,
        "timings": timings,
        "environment": {
            "gpu_name": env_meta.get("gpu_name", GPU_NAME),
            "vram_gb": env_meta.get("vram_gb", round(VRAM_GB, 2)),
            "host_ram_gb": _get_host_ram_gb(),
            "python_version": sys.version.split()[0],
            "torch_version": env_meta.get("torch_version"),
            "cuda_version": env_meta.get("cuda_version"),
            "ffmpeg_version": get_ffmpeg_version(),
        },
        "cache": {
            "cache_dir": cache_dir,
            "stage_isolation": bool(job.get("stage_isolation", False)),
            "cache_hits": job.get("cache_hits", {}),
            "patch_frames_mode": bool(job.get("patch_frames", False)),
        },
        "resources": env_meta.get("resources"),
        "input": {"episode": ep, "folder": os.path.basename(fdir), "source_video": os.path.basename(in_mp4),
                  "source_reason": spec["source_reason"], "source_candidates": spec["source_candidates"],
                  "source_sha256": spec.get("source_sha256"), "source_size_bytes": os.path.getsize(in_mp4),
                  "source_probe": probe, "preflight_warnings": spec.get("warnings", [])},
        "config": {"config_source": spec["config_source"], "planb_config": spec.get("config"), "tech": tech,
                   "pop_region": spec.get("pop_region", "all"),
                   "z_thresh": round(float(z_thresh), 4), "auto_depth_enabled": bool(auto_depth and spec["manual_z"] is None),
                   "expected_duration_sec": spec["expected_duration_sec"], "expected_fps": spec["expected_fps"],
                   "cover_t": spec["cover_t"], "cover_windows": cover_windows, "composite_linear": spec["composite_linear"]},
        "super_resolution": sr_info,
        "pop": pop_info,
        "frame_fixes": {**fixes_meta, "applied": applied_fixes_log},
        "auto_repair": auto_repair_summary,
        "models": {"model_lock_path": MODEL_LOCK.get("lock_path"),
                   "esrgan_url": PINNED_DEPS["esrgan_url"],
                   "esrgan_sha256": sha256_file(ESRGAN_PATH) if sr_info["mode"].startswith("realesrgan") and os.path.exists(ESRGAN_PATH) else None,
                   "birefnet_repo": PINNED_DEPS["birefnet_repo"],
                   "birefnet_rev": birefnet_rev,
                   "stage35_birefnet_rev": s35.get("verifier_rev_resolved") if s35 else None,
                   "stage5_birefnet_rev": stage5_biref_rev,
                   "birefnet_verify": bool(birefnet_verify_map),
                   "optical_flow_backend": flow_backend,
                   "optical_flow_weights": flow_weights,
                   "sam2_enabled": enable_sam2,
                   "sam2_repo": PINNED_DEPS.get("sam2_repo"),
                   "stage5_sam2_rev": stage5_sam2_rev,
                   "matting_requested": matting_engine, "matting": matting_info,
                   "install_log": env_meta.get("install_log", INSTALL_LOG),
                   "vda_ref": PINNED_DEPS["vda_ref"],
                   "vda_max_res": s4.get("vda_max_res") if s4 else None,
                   "vda_git_sha": s4.get("vda_git_sha") if s4 else None,
                   "vda_ckpt_sha256": s4.get("vda_ckpt_sha256") if s4 else None},
        "matte": working_matte.info,
        "audio": {"source_audio": probe["has_audio"], "bgm": os.path.basename(bgm_path) if bgm_path else None,
                  "bgm_sha256": sha256_file(bgm_path) if bgm_path and os.path.exists(bgm_path) else None,
                  "bgm_gain_db": BGM_GAIN_DB, "loudnorm_enabled": loudnorm_on, "target_lufs": target_lufs,
                  "limiter_db": LIMITER_DB, "limiter_auto_level": False},
        "cover_candidates": cover_cand_meta,
        "qc": qc_report,
        "outputs": {**{k: os.path.basename(v) for k, v in finals.items()},
                    "review_dir": os.path.basename(review_final_dir) if export_review_sheets_on else None,
                    "quality_summary": os.path.basename(quality_summary_final),
                    "repair_history": os.path.basename(repair_history_final) if os.path.isfile(stage_repair_history) else None},
    }
    manifest["outputs"]["output_sha256"] = sha256_file(stage["mp4"]) if os.path.exists(stage["mp4"]) else None
    with open(stage["manifest"], "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    if not qc_report["passed"]:
        failed_manifest = os.path.join(fdir, f"{ep}-render-manifest-FAILED.json")
        shutil.copy2(stage["manifest"], failed_manifest)
        raise RuntimeError(f"[QC-ABORT] {ep} failed hard QC ({qc_report['failures']}). Existing deliverables left "
                           f"UNTOUCHED. Diagnostic manifest: {failed_manifest}")

    quality_summary = {
        "episode": ep,
        "pipeline_version": PIPELINE_VERSION,
        "pipeline_git_sha": manifest["pipeline_git_sha"],
        "profile": profile_name,
        "run_mode": run_mode,
        "source_video": os.path.basename(in_mp4),
        "source_sha256": spec.get("source_sha256"),
        "models": manifest["models"],
        "total_frames": n_frames,
        "initial_suspect_frames": initial_score_snapshot["suspect_count"],
        "repaired_accepted_frames": len(auto_repair_summary["accepted_frames"]),
        "remaining_suspect_frames": frame_qc["suspect_count"],
        "rollback_by_round": auto_repair_summary["rollback_by_round"],
        "initial_score": initial_score_snapshot,
        "final_score": {
            "overall_grade": frame_qc["overall_grade"],
            "avg_score_12d": frame_qc["avg_score_12d"],
            "min_score_12d": frame_qc["min_score_12d"],
            "grade_counts": frame_qc["grade_counts"],
            "target_average_score_met": frame_qc["target_average_score_met"],
            "target_frame_score_met": frame_qc["target_frame_score_met"],
            "visual_score_blocks_delivery": False,
        },
        "coverage": frame_qc["coverage"],
        "elapsed_sec": total_elapsed,
        "timings": timings,
        "resources": manifest["resources"],
        "human_review": {"status": "pending", "reviewed_frames": 0},
    }
    with open(stage_quality_summary, "w", encoding="utf-8") as f:
        json.dump(quality_summary, f, ensure_ascii=False, indent=2)

    atomic_promote([(stage[k], finals[k]) for k in ("mp4", "cover", "cover3", "grid", "frame_qc", "manifest")], require_all=True)
    atomic_promote([(stage_quality_summary, quality_summary_final)], require_all=False)
    if os.path.isfile(stage_repair_history):
        atomic_promote([(stage_repair_history, repair_history_final)], require_all=False)
    if export_review_sheets_on and os.path.isdir(stage_review_dir):
        if os.path.exists(review_final_dir):
            shutil.rmtree(review_final_dir)
        shutil.copytree(stage_review_dir, review_final_dir)
    stale = os.path.join(fdir, f"{ep}-render-manifest-FAILED.json")
    if os.path.exists(stale):
        os.remove(stale)
    print(f"[PROOF][DONE] {ep} | v{PIPELINE_VERSION} ({profile_name}) | GPU={env_meta.get('gpu_name', GPU_NAME)} | "
          f"grade={frame_qc['overall_grade']}({frame_qc['avg_score_12d']}) | matte={working_matte.kind} | "
          f"pop={pop_info.get('pop_mode')} x{pop_info.get('pop_transitions')} | suspects={frame_qc['suspect_count']} | "
          f"fixed={len(all_fixed_frames)} | elapsed={total_elapsed:.1f}s", flush=True)
    _write_stage_done(cache_dir, "stage5", {"cache_key": render_key_value or "stage5", "manifest_path": finals["manifest"]})
    return manifest


def _run_stage_worker(stage_name, job_path):
    """Entry point for `--run-stage`: executes one stage in an isolated subprocess, then exits so OS reclaims 100% RAM/VRAM."""
    with open(job_path, "r", encoding="utf-8") as f:
        job = json.load(f)
    cache_dir = job["cache_dir"]
    spec = job["spec"]
    keys = job["cache_keys"]
    if job.get("install_log"):
        INSTALL_LOG.update(job["install_log"])

    if stage_name == "stage1":
        if plan_stage1(spec["probe"], spec["sr_strength"]) == "realesrgan":
            verify_gpu_runtime()
        _exec_stage1(job)
        return 0
    if stage_name == "stage2":
        verify_gpu_runtime()
        s1 = _read_stage_done(cache_dir, "stage1", keys["stage1"])
        assert s1 is not None, "Stage 1 cache missing before Stage 2"
        _exec_stage2(job, s1)
        return 0
    if stage_name == "stage3":
        verify_gpu_runtime()
        configure_matanyone_paths()
        s1 = _read_stage_done(cache_dir, "stage1", keys["stage1"])
        s2 = _read_stage_done(cache_dir, "stage2", keys["stage2"])
        assert s1 is not None and s2 is not None, "Stage 1/2 cache missing before Stage 3"
        _exec_stage3(job, s1, s2)
        return 0
    if stage_name == "stage35":
        verify_gpu_runtime()
        s1 = _read_stage_done(cache_dir, "stage1", keys["stage1"])
        s3 = _read_stage_done(cache_dir, "stage3", keys["stage3"])
        assert s1 is not None and s3 is not None, "Stage 1/3 cache missing before Stage 3.5"
        _exec_stage35(job, s1, s3)
        return 0
    if stage_name == "stage4":
        s1 = _read_stage_done(cache_dir, "stage1", keys["stage1"])
        s3 = _read_stage_done(cache_dir, "stage3", keys["stage3"])
        assert s1 is not None and s3 is not None, "Stage 1/3 cache missing before Stage 4"
        _exec_stage4(job, s1, s3)
        return 0
    if stage_name == "stage5":
        s1 = _read_stage_done(cache_dir, "stage1", keys["stage1"])
        assert s1 is not None, "Stage 1 cache missing before Stage 5"
        s2 = _read_stage_done(cache_dir, "stage2", keys["stage2"])
        s3 = _read_stage_done(cache_dir, "stage3", keys["stage3"])
        s35 = _read_stage_done(cache_dir, "stage35", keys["stage35"]) if job.get("birefnet_verify") else None
        profile = load_profile(job.get("profile", "standard"))
        skip_d_w, _ = should_skip_depth_stage(spec, profile)
        s4 = _read_stage_done(cache_dir, "stage4", keys["stage4"]) if not skip_d_w else None
        _exec_stage5(job, s1, s2, s3, s4, s35=s35)
        return 0
    raise ValueError(f"Unknown stage: {stage_name}")


def _collect_env_meta(monitor=None):
    torch_ver = cuda_ver = None
    try:
        import torch
        torch_ver = getattr(torch, "__version__", None)
        cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
    except Exception:
        pass
    return {
        "gpu_name": GPU_NAME,
        "vram_gb": round(VRAM_GB, 2),
        "torch_version": torch_ver,
        "cuda_version": cuda_ver,
        "install_log": dict(INSTALL_LOG),
        "resources": monitor.summary() if monitor is not None else None,
    }


def _invoke_stage_subprocess(stage_name, job):
    cache_dir = job["cache_dir"]
    os.makedirs(cache_dir, exist_ok=True)
    job_path = os.path.join(cache_dir, f"_job_{stage_name}.json")
    with open(job_path, "w", encoding="utf-8") as f:
        json.dump(job, f, ensure_ascii=False)
    cmd = [sys.executable, "-u", os.path.abspath(__file__), "--run-stage", stage_name, "--stage-job", job_path]
    run_cmd_stream(cmd, env=_subprocess_env_with_repos())


# =========================================================================================================
# Episode render
# =========================================================================================================
def render_key(spec, bgm_path, matting_engine, auto_depth, repo_sha, frame_fixes_sha256=None,
               profile="standard", birefnet_verify=True, auto_repair=False):
    """Identity of a render: same key + passed QC + complete deliverables => reusable."""
    if frame_fixes_sha256 is None and spec.get("folder"):
        ff_p = os.path.join(spec["folder"], "frame_fixes.json")
        if os.path.isfile(ff_p):
            frame_fixes_sha256 = sha256_file(ff_p)
    payload = {
        "pipeline_version": PIPELINE_VERSION, "repo_sha": repo_sha, "source_sha256": spec.get("source_sha256"),
        "config": spec.get("config"), "tech": spec["tech"], "pop_region": spec.get("pop_region", "all"),
        "bgm": os.path.basename(bgm_path) if bgm_path else None,
        "bgm_sha256": sha256_file(bgm_path) if bgm_path and os.path.exists(bgm_path) else None,
        "deps": PINNED_DEPS, "matting_engine": matting_engine, "auto_depth": auto_depth,
        "loudnorm_enabled": bool(spec.get("loudnorm_enabled", True)),
        "target_lufs": float(spec.get("target_lufs", TARGET_LUFS)),
        "frame_fixes_sha256": frame_fixes_sha256,
        "profile": profile,
        "birefnet_verify": bool(birefnet_verify),
        "auto_repair": bool(auto_repair),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def deliverable_paths(fdir, ep, dur_sec):
    grid = qc_grid_fps(dur_sec)
    return {
        "mp4": os.path.join(fdir, f"{ep}-最终剪辑版-B块-PlanB.mp4"),
        "cover": os.path.join(fdir, f"{ep}-封面底图-PlanB.jpg"),
        "cover3": os.path.join(fdir, f"{ep}-封面3选1-PlanB.jpg"),
        "grid": os.path.join(fdir, f"{ep}-质检拼图-{grid:g}fps.jpg"),
        "frame_qc": os.path.join(fdir, f"{ep}-frame-qc.json"),
        "manifest": os.path.join(fdir, f"{ep}-render-manifest.json"),
    }


def is_reusable(spec, key):
    paths = deliverable_paths(spec["folder"], spec["episode"], spec["expected_duration_sec"])
    if not all(os.path.exists(p) for p in paths.values()):
        return False
    try:
        with open(paths["manifest"], "r", encoding="utf-8") as f:
            m = json.load(f)
        return m.get("render_key") == key and m.get("qc", {}).get("passed") is True and \
            m.get("outputs", {}).get("output_sha256") == sha256_file(paths["mp4"])
    except Exception:
        return False


def resolve_run_mode(patch_frames=False, allow_gpu_patch=False, frame_fixes_needs_gpu=False):
    """Explicit 3-mode separation: full_render | cpu_patch | gpu_patch."""
    if not patch_frames:
        return "full_render"
    if allow_gpu_patch or frame_fixes_needs_gpu:
        return "gpu_patch"
    return "cpu_patch"


def _cuda_available_quiet():
    try:
        import torch
        return bool(hasattr(torch, "cuda") and torch.cuda.is_available())
    except Exception:
        return False


def process_episode(
    spec,
    bgm_dir,
    window_rgba=None,
    matting_engine="matanyone2",
    auto_depth=True,
    render_key_value=None,
    isolated_stages=True,
    cache_root=None,
    keep_cache=False,
    clear_cache=False,
    monitor=None,
    allow_upstream_matting_fallback=False,
    export_review_cache_flag=False,
    patch_frames=False,
    frame_fixes_path=None,
    profile="standard",
    birefnet_verify=None,
    optical_flow=None,
    auto_repair=False,
    max_repair_rounds=None,
    enable_sam2=None,
    run_mode=None,
    allow_gpu_repair=None,
    export_review_sheets=True,
):
    t0 = time.time()
    ep, fdir, tech, in_mp4 = spec["episode"], spec["folder"], spec["tech"], spec["source_video"]
    prof_cfg = load_profile(profile)
    use_birefnet_verify = bool(prof_cfg.get("birefnet_verify", True)) if birefnet_verify is None else bool(birefnet_verify)
    use_optical_flow = bool(prof_cfg.get("optical_flow", True)) if optical_flow is None else bool(optical_flow)
    use_sam2 = bool(prof_cfg.get("enable_sam2", False)) if enable_sam2 is None else bool(enable_sam2)
    eff_max_rounds = int(max_repair_rounds) if max_repair_rounds is not None else int(prof_cfg.get("max_repair_rounds", 3))

    cache_dir = episode_cache_dir(ep, cache_root=cache_root)
    if clear_cache and not patch_frames and os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)

    # Use isolated child subprocesses in production; auto-fall back to in-process if unit tests monkeypatched stages.
    monkeypatched = _stages_are_monkeypatched()
    use_subproc = bool(isolated_stages) and not monkeypatched
    if monkeypatched and birefnet_verify is None:
        use_birefnet_verify = False

    n_probe_frames = int((spec.get("probe") or {}).get("frames") or 1)
    _, ff_meta = load_frame_fixes(fdir, n_probe_frames, explicit_path=frame_fixes_path)
    eff_run_mode = run_mode or resolve_run_mode(
        patch_frames=patch_frames,
        allow_gpu_patch=bool(allow_gpu_repair) if allow_gpu_repair is not None else False,
        frame_fixes_needs_gpu=ff_meta["needs_gpu"],
    )
    if eff_run_mode == "cpu_patch":
        eff_allow_gpu_repair = False
    elif allow_gpu_repair is not None:
        eff_allow_gpu_repair = bool(allow_gpu_repair)
    else:
        eff_allow_gpu_repair = _cuda_available_quiet()

    keys = stage_cache_keys(spec, matting_engine)
    timings = {}
    cache_hits = {}

    if patch_frames:
        s1_chk = _read_stage_done(cache_dir, "stage1", keys["stage1"])
        s3_chk = _read_stage_done(cache_dir, "stage3", keys["stage3"])
        if not (s1_chk and s3_chk and os.path.isdir(s3_chk.get("pha_dir", ""))):
            review_cache_src = os.path.join(fdir, REVIEW_CACHE_DIRNAME)
            print(f"[PROOF][PATCH-FRAMES] Restoring review cache from {review_cache_src} -> {cache_dir}", flush=True)
            restore_review_cache(review_cache_src, cache_dir)

    print(f"\n================ [PLAN B v{PIPELINE_VERSION} | {profile} | {GPU_NAME} | isolated={use_subproc} | patch={patch_frames}] {ep} "
          f"({os.path.basename(fdir)}, Tech={tech}, PopRegion={spec.get('pop_region', 'all')}, Source={os.path.basename(in_mp4)}) ================", flush=True)

    job = {
        "spec": spec,
        "bgm_dir": bgm_dir,
        "matting_engine": matting_engine,
        "auto_depth": auto_depth,
        "render_key": render_key_value,
        "cache_dir": cache_dir,
        "cache_keys": keys,
        "started_at": t0,
        "stage_isolation": use_subproc,
        "allow_upstream_matting_fallback": allow_upstream_matting_fallback,
        "install_log": dict(INSTALL_LOG),
        "patch_frames": bool(patch_frames),
        "run_mode": eff_run_mode,
        "allow_gpu_repair": eff_allow_gpu_repair,
        "frame_fixes_path": frame_fixes_path,
        "profile": profile,
        "birefnet_verify": use_birefnet_verify,
        "optical_flow": use_optical_flow,
        "auto_repair": bool(auto_repair),
        "max_repair_rounds": eff_max_rounds,
        "enable_sam2": use_sam2 and eff_allow_gpu_repair,
        "export_review_sheets": bool(export_review_sheets),
    }

    # ---- Stage 1 -----------------------------------------------------------------------------------------
    if monitor:
        monitor.set_stage(f"{ep}:stage1")
    s1 = _read_stage_done(cache_dir, "stage1", keys["stage1"])
    if s1 and os.path.isfile(s1.get("work_video", "")) and os.path.isfile(s1.get("first_frame_png", "")):
        print(f"[PROOF][CACHE-HIT] {ep} stage1 -> {os.path.basename(s1['work_video'])}", flush=True)
        cache_hits["stage1"] = True
        timings["stage1_sec"] = 0.0
    else:
        if patch_frames:
            raise FileNotFoundError(f"[PATCH-FRAMES] {ep} stage1 cache missing or stale in {cache_dir}.")
        cache_hits["stage1"] = False
        ts = time.time()
        if use_subproc:
            _invoke_stage_subprocess("stage1", job)
            s1 = _read_stage_done(cache_dir, "stage1", keys["stage1"])
            assert s1 is not None, f"Stage 1 subprocess did not write stage1.done.json for {ep}"
        else:
            s1, _ = _exec_stage1(job)
        timings["stage1_sec"] = round(time.time() - ts, 1)

    matte_src = None
    # ---- Stage 2 (BiRefNet first-frame mask) -------------------------------------------------------------
    if monitor:
        monitor.set_stage(f"{ep}:stage2")
    s2 = _read_stage_done(cache_dir, "stage2", keys["stage2"])
    if s2 and os.path.isfile(s2.get("mask_png", "")):
        print(f"[PROOF][CACHE-HIT] {ep} stage2 -> first_mask.png", flush=True)
        cache_hits["stage2"] = True
        timings["stage2_sec"] = 0.0
    else:
        if patch_frames:
            cache_hits["stage2"] = "skipped_patch_frames"
            timings["stage2_sec"] = 0.0
        else:
            cache_hits["stage2"] = False
            ts = time.time()
            if use_subproc:
                _invoke_stage_subprocess("stage2", job)
                s2 = _read_stage_done(cache_dir, "stage2", keys["stage2"])
                assert s2 is not None, f"Stage 2 subprocess did not write stage2.done.json for {ep}"
            else:
                s2, _ = _exec_stage2(job, s1)
            timings["stage2_sec"] = round(time.time() - ts, 1)

    # ---- Stage 3 (MatAnyone2/1 full-clip continuous streaming -> lossless PNGs on disk) ------------------
    if monitor:
        monitor.set_stage(f"{ep}:stage3")
    s3 = _read_stage_done(cache_dir, "stage3", keys["stage3"])
    s3_valid = False
    if s3 and s3.get("pha_dir") and os.path.isdir(s3["pha_dir"]):
        try:
            validate_png_matte_dir(s3["pha_dir"], int(s1["n_frames"]), verify_decode=False)
            s3_valid = True
        except Exception:
            s3_valid = False
    if s3_valid:
        print(f"[PROOF][CACHE-HIT] {ep} stage3 -> {s1['n_frames']} lossless PNGs in pha/", flush=True)
        cache_hits["stage3"] = True
        timings["matting_sec"] = 0.0
    else:
        if patch_frames:
            raise FileNotFoundError(f"[PATCH-FRAMES] {ep} stage3 matte PNG cache missing or stale in {cache_dir}.")
        cache_hits["stage3"] = False
        ts = time.time()
        if use_subproc:
            _invoke_stage_subprocess("stage3", job)
            s3 = _read_stage_done(cache_dir, "stage3", keys["stage3"])
            assert s3 is not None, f"Stage 3 subprocess did not write stage3.done.json for {ep}"
        else:
            s3, matte_src, _ = _exec_stage3(job, s1, s2)
        timings["matting_sec"] = round(time.time() - ts, 1)

    # ---- Stage 3.5 (v4.7.0 Independent BiRefNet Full-Frame Cross-Verification) ---------------------------
    s35 = None
    if use_birefnet_verify:
        if monitor:
            monitor.set_stage(f"{ep}:stage35")
        s35 = _read_stage_done(cache_dir, "stage35", keys["stage35"])
        if s35 and os.path.isfile(s35.get("verify_json", "")):
            print(f"[PROOF][CACHE-HIT] {ep} stage35 -> stage35_birefnet_verify.json", flush=True)
            cache_hits["stage35"] = True
            timings["birefnet_verify_sec"] = 0.0
        elif patch_frames:
            cache_hits["stage35"] = "skipped_patch_frames"
            timings["birefnet_verify_sec"] = 0.0
        else:
            cache_hits["stage35"] = False
            ts = time.time()
            if use_subproc:
                _invoke_stage_subprocess("stage35", job)
                s35 = _read_stage_done(cache_dir, "stage35", keys["stage35"])
                assert s35 is not None, f"Stage 3.5 subprocess did not write stage35.done.json for {ep}"
            else:
                s35, _ = _exec_stage35(job, s1, s3, matte_src=matte_src)
            timings["birefnet_verify_sec"] = round(time.time() - ts, 1)
    else:
        cache_hits["stage35"] = "disabled"

    # ---- Stage 4 (On-demand Video-Depth-Anything at max_res=960 -> compact stage4_depth.json) ------------
    s4 = None
    skip_depth, skip_reason = should_skip_depth_stage(spec, prof_cfg)
    if not skip_depth:
        if monitor:
            monitor.set_stage(f"{ep}:stage4")
        s4 = _read_stage_done(cache_dir, "stage4", keys["stage4"])
        if s4 and os.path.isfile(s4.get("depth_json", "")):
            print(f"[PROOF][CACHE-HIT] {ep} stage4 -> stage4_depth.json", flush=True)
            cache_hits["stage4"] = True
            timings["depth_sec"] = 0.0
        else:
            if patch_frames:
                raise FileNotFoundError(f"[PATCH-FRAMES] {ep} stage4 depth cache missing or stale in {cache_dir}.")
            cache_hits["stage4"] = False
            ts = time.time()
            if use_subproc:
                _invoke_stage_subprocess("stage4", job)
                s4 = _read_stage_done(cache_dir, "stage4", keys["stage4"])
                assert s4 is not None, f"Stage 4 subprocess did not write stage4.done.json for {ep}"
            else:
                s4, _ = _exec_stage4(job, s1, s3, matte_src=matte_src)
            timings["depth_sec"] = round(time.time() - ts, 1)
    else:
        print(f"[PROOF][STAGE4] Depth skipped on demand ({skip_reason}).", flush=True)
        cache_hits["stage4"] = f"skipped_on_demand({skip_reason})"

    # ---- Stage 5 (Lightweight 1-frame-at-a-time 1080P composite + 12D QC + auto-repair + promote) --------
    if monitor:
        monitor.set_stage(f"{ep}:stage5")
    job["timings"] = timings
    job["cache_hits"] = cache_hits
    job["env_meta"] = _collect_env_meta(monitor=monitor)
    if use_subproc:
        _invoke_stage_subprocess("stage5", job)
        finals = deliverable_paths(fdir, ep, spec["expected_duration_sec"])
        with open(finals["manifest"], "r", encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        manifest = _exec_stage5(job, s1, s2, s3, s4, matte_src=matte_src, s35=s35)

    if export_review_cache_flag:
        dst_rc = os.path.join(fdir, REVIEW_CACHE_DIRNAME)
        copied = export_review_cache(cache_dir, dst_rc)
        print(f"[PROOF][REVIEW-CACHE] Exported {len(copied)} item(s) -> {dst_rc}", flush=True)

    # On full success, clean up local episode cache unless --keep-cache was requested (on failure, cache is
    # deliberately preserved so --only-failed resumes without re-running completed GPU stages).
    if not keep_cache:
        shutil.rmtree(cache_dir, ignore_errors=True)
    return manifest


# =========================================================================================================
# Preflight / batch
# =========================================================================================================
def preflight_episodes(base_dir, episodes, cli_source_override=None, probe_sources=True):
    """
    Resolve specs and check every REAL source clip before any GPU work. Errors for one episode are collected and
    reported together; returns (specs_ok, failures_dict).
    """
    if cli_source_override and len(episodes) > 1:
        raise ValueError("--source-video can only be used when rendering a single episode.")
    specs, failures = [], {}
    print(f"\n[PLAN][PREFLIGHT] Plan B v{PIPELINE_VERSION} — validating {len(episodes)} episode(s):", flush=True)
    for ep in episodes:
        try:
            fdir = discover_episode_dir(base_dir, ep)
            spec = resolve_episode_spec(ep, fdir, cli_source_override=cli_source_override)
            if probe_sources:
                probe = probe_video(spec["source_video"])
                errors, warns = check_source_against_config(probe, spec["config"])
                ok, msg = decode_check(spec["source_video"], probe.get("frames"))
                if not ok:
                    errors.append(f"source_unreadable:{msg}")
                spec["warnings"] += warns
                if errors:
                    raise ValueError("; ".join(errors))
                spec["probe"] = probe
                if spec["expected_duration_sec"] is None:
                    spec["expected_duration_sec"] = round(probe["frames"] / probe["fps"], 4)
                if spec["expected_fps"] is None:
                    spec["expected_fps"] = probe["fps"]
                spec["source_sha256"] = sha256_file(spec["source_video"])
            print(f"  - {ep}: '{os.path.basename(fdir)}' | source='{os.path.basename(spec['source_video'])}' ({spec['source_reason']}) "
                  f"| {spec.get('probe', {}).get('width')}x{spec.get('probe', {}).get('height')} @ {spec['expected_fps']}fps "
                  f"| {spec.get('probe', {}).get('frames')} frames = {spec['expected_duration_sec']}s "
                  f"| audio={spec.get('probe', {}).get('has_audio')} | tech={spec['tech']} | pop_region={spec['pop_region']} "
                  f"| trigger={spec['pop_trigger']} | sr={spec['sr_strength']} | loudnorm={spec['loudnorm_enabled']}({spec['target_lufs']}LUFS)", flush=True)
            for w in spec["warnings"]:
                print(f"      [WARN] {w}", flush=True)
            specs.append(spec)
        except Exception as e:
            failures[ep] = f"preflight: {e}"
            print(f"  - {ep}: [PREFLIGHT-ERROR] {e}", flush=True)
    return specs, failures


def load_batch_state(base_dir):
    for p in (os.path.join(base_dir, LOGS_SUBDIR, BATCH_STATE_FILE), os.path.join(base_dir, BATCH_STATE_FILE)):
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
    return {"episodes": {}}


def save_batch_state(base_dir, state):
    logs_dir = os.path.join(base_dir, LOGS_SUBDIR)
    os.makedirs(logs_dir, exist_ok=True)
    p = os.path.join(logs_dir, BATCH_STATE_FILE)
    tmp = p + f".tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, p)


def main():
    parser = argparse.ArgumentParser(description=f"Plan B v{PIPELINE_VERSION} Naked-Eye 3D Renderer")
    parser.add_argument("--episodes", nargs="*", default=[])
    parser.add_argument("--base-dir", default=DEFAULT_BASE_DIR)
    parser.add_argument("--bgm-dir", default=DEFAULT_BGM_DIR)
    parser.add_argument("--matting-engine", choices=["matanyone2", "matanyone1"], default="matanyone2")
    parser.add_argument("--no-auto-depth", action="store_true")
    parser.add_argument("--source-video", default=None, help="Optional explicit raw clip (single-episode only)")
    parser.add_argument("--preflight-only", action="store_true", help="Check sources/specs and exit (no GPU)")
    parser.add_argument("--only-failed", action="store_true", help="Re-run only episodes that failed in the last batch")
    parser.add_argument("--force", action="store_true", help="Re-render even if an identical passed render exists")
    parser.add_argument("--check-streaming-matting", action="store_true",
                        help="Compare streaming vs upstream MatAnyone on the first 36 frames of the first episode, then exit")
    # v4.5 stage-cache, isolation & observability controls
    parser.add_argument("--cache-dir", default=None, help="Stage disk cache root (default: WORK_DIR/cache)")
    parser.add_argument("--keep-cache", action="store_true", help="Preserve per-stage disk cache after an episode passes")
    parser.add_argument("--clear-cache", action="store_true", help="Clear existing per-stage disk cache before rendering")
    parser.add_argument("--no-stage-isolation", action="store_true", help="Run all stages in-process instead of child subprocesses")
    parser.add_argument("--allow-upstream-matting-fallback", action="store_true",
                        help="Opt-in fallback to high-RAM upstream MatAnyone.process_video if streaming fails")
    parser.add_argument("--monitor-log", default=None, help="Write 5s RAM/VRAM/disk resource probe to this file")
    parser.add_argument("--monitor-interval", type=float, default=5.0, help="Resource probe interval in seconds (default 5.0)")
    # v4.6 frame-indexed review & repair controls
    parser.add_argument("--export-review-cache", action="store_true",
                        help="Persist Stage 1-4 cache into {ep_folder}/_review_cache for future fast --patch-frames")
    parser.add_argument("--export-review-sheets", dest="export_review_sheets", action="store_true", default=False,
                        help="Export 100% numbered all-frame review sheets ({ep}-全帧复核/) & suspect triptychs (on-demand for failed deliverables)")
    parser.add_argument("--no-export-review-sheets", dest="export_review_sheets", action="store_false",
                        help="Direct formal production mode (default): skip full-frame review sheet export and deliver finished MP4 directly")
    parser.add_argument("--patch-frames", action="store_true",
                        help="Fast frame-indexed repair mode: restore _review_cache, apply frame_fixes.json, re-composite Stage 5 only (CPU-only unless re_segment_birefnet/sam2_relocate is used)")
    parser.add_argument("--frame-fixes", default=None,
                        help="Optional explicit path to frame_fixes.json (single-episode only)")
    # v4.7 quality profile, BiRefNet independent cross-check, RAFT optical flow & auto-repair closed loop
    parser.add_argument("--profile", choices=["standard", "premium"], default="standard",
                        help="Quality profile (standard=10s / max 3 repair rounds; premium=20s / max 5 repair rounds)")
    parser.add_argument("--birefnet-verify", dest="birefnet_verify", action="store_true", default=None,
                        help="Enable Stage 3.5 BiRefNet independent full-frame cross-check (default from profile)")
    parser.add_argument("--no-birefnet-verify", dest="birefnet_verify", action="store_false",
                        help="Disable Stage 3.5 BiRefNet independent full-frame cross-check")
    parser.add_argument("--optical-flow", dest="optical_flow", action="store_true", default=None,
                        help="Enable RAFT/DIS optical-flow temporal audit (default from profile)")
    parser.add_argument("--no-optical-flow", dest="optical_flow", action="store_false",
                        help="Disable optical-flow temporal audit")
    parser.add_argument("--auto-repair", action="store_true",
                        help="Enable automatic multi-round suspect-frame repair with before/after rollback & repair-history.jsonl")
    parser.add_argument("--max-repair-rounds", type=int, default=None,
                        help="Override max auto-repair rounds (default from profile: standard=3, premium=5)")
    parser.add_argument("--enable-sam2", action="store_true", default=None,
                        help="Enable lazy SAM2 anomaly relocation for severe persistent misses (falls back to BiRefNet if unavailable)")
    parser.add_argument("--gpu-patch", action="store_true",
                        help="Explicitly allow GPU models (BiRefNet / SAM2) during --patch-frames (GPU Patch mode)")
    # Internal worker dispatch for isolated stage subprocesses
    parser.add_argument("--run-stage", choices=["stage1", "stage2", "stage3", "stage35", "stage4", "stage5"], default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--stage-job", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.run_stage:
        assert args.stage_job, "--run-stage requires --stage-job"
        return _run_stage_worker(args.run_stage, args.stage_job)

    state = load_batch_state(args.base_dir)
    episodes = list(args.episodes)
    if args.only_failed:
        failed_before = [ep for ep, st in state.get("episodes", {}).items() if st.get("status") != "passed"]
        episodes = [ep for ep in (episodes or failed_before) if ep in failed_before]
        print(f"[PLAN] --only-failed -> {episodes}", flush=True)
    if not episodes:
        print("[PLAN] Nothing to render.", flush=True)
        return 0
    if args.frame_fixes and len(episodes) > 1:
        raise ValueError("--frame-fixes can only be used when rendering a single episode.")

    specs, failures = preflight_episodes(args.base_dir, episodes, cli_source_override=args.source_video)
    if args.preflight_only:
        print(f"[PLAN][PREFLIGHT] {'OK' if not failures else 'FAILED: ' + json.dumps(failures, ensure_ascii=False)} "
              f"(preflight-only, no GPU run).", flush=True)
        return 1 if failures else 0

    prof_cfg = load_profile(args.profile)
    eff_biref = bool(prof_cfg.get("birefnet_verify", True)) if args.birefnet_verify is None else bool(args.birefnet_verify)

    # Determine explicit run mode (Full Render | CPU Patch | GPU Patch); CPU Patch NEVER loads GPU models silently
    any_fix_needs_gpu = False
    if args.patch_frames:
        for spec in specs:
            _, fm = load_frame_fixes(spec["folder"], int(spec["probe"]["frames"]), explicit_path=args.frame_fixes)
            if fm["needs_gpu"]:
                any_fix_needs_gpu = True
                break
    cli_run_mode = resolve_run_mode(
        patch_frames=args.patch_frames,
        allow_gpu_patch=args.gpu_patch,
        frame_fixes_needs_gpu=any_fix_needs_gpu,
    )
    needs_gpu = (cli_run_mode != "cpu_patch")

    monitor = ResourceMonitor(log_path=args.monitor_log, interval_sec=args.monitor_interval, work_dir=args.cache_dir or WORK_DIR)
    if args.monitor_log:
        monitor.start()
        print(f"[PROOF][MONITOR] Logging RAM/VRAM/Disk every {args.monitor_interval:g}s -> {args.monitor_log}", flush=True)

    try:
        if needs_gpu:
            monitor.set_stage("gpu_check_and_deps")
            verify_gpu_runtime()
            ensure_dependencies(args.matting_engine)
        else:
            print("[PROOF][PATCH-FRAMES] Pure CPU frame-indexed repair mode (0 GPU required).", flush=True)
        repo_sha = get_git_head_sha(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

        if args.check_streaming_matting and specs:
            spec = specs[0]
            work = os.path.join(WORK_DIR, "_equiv")
            os.makedirs(work, exist_ok=True)
            video, _, _, first, _ = stage1_prepare_video(spec["source_video"], os.path.join(work, "up1080.mp4"), spec["probe"], spec["sr_strength"])
            mask_png, _ = stage2_birefnet_first_mask(first, os.path.join(work, "mask.png"))
            stats = verify_streaming_matting(video, mask_png, work, args.matting_engine)
            return 0 if stats["equivalent"] else 1

        results = {ep: {"status": "failed", "error": err} for ep, err in failures.items()}
        for spec in specs:
            ep = spec["episode"]
            bgm = pick_bgm_track(args.bgm_dir, ep, int(re.search(r"(\d+)$", ep).group(1)) if re.search(r"(\d+)$", ep) else sum(ord(c) for c in ep))
            ff_sha = sha256_file(args.frame_fixes) if (args.frame_fixes and os.path.isfile(args.frame_fixes)) else None
            key = render_key(
                spec, bgm, args.matting_engine, not args.no_auto_depth, repo_sha,
                frame_fixes_sha256=ff_sha, profile=args.profile,
                birefnet_verify=eff_biref, auto_repair=args.auto_repair,
            )
            if not args.force and not args.patch_frames and is_reusable(spec, key):
                print(f"[PLAN] {ep}: identical passed render already delivered -> reused (use --force to re-render).", flush=True)
                results[ep] = {"status": "passed", "reused": True, "render_key": key}
                continue
            try:
                process_episode(
                    spec,
                    args.bgm_dir,
                    None,
                    args.matting_engine,
                    not args.no_auto_depth,
                    render_key_value=key,
                    isolated_stages=not args.no_stage_isolation,
                    cache_root=args.cache_dir,
                    keep_cache=args.keep_cache,
                    clear_cache=args.clear_cache,
                    monitor=monitor if args.monitor_log else None,
                    allow_upstream_matting_fallback=args.allow_upstream_matting_fallback,
                    export_review_cache_flag=args.export_review_cache,
                    patch_frames=args.patch_frames,
                    frame_fixes_path=args.frame_fixes,
                    profile=args.profile,
                    birefnet_verify=args.birefnet_verify,
                    optical_flow=args.optical_flow,
                    auto_repair=args.auto_repair,
                    max_repair_rounds=args.max_repair_rounds,
                    enable_sam2=args.enable_sam2,
                    run_mode=cli_run_mode,
                    allow_gpu_repair=(cli_run_mode != "cpu_patch"),
                    export_review_sheets=args.export_review_sheets,
                )
                results[ep] = {"status": "passed", "render_key": key}
            except Exception as e:
                results[ep] = {"status": "failed", "error": str(e), "traceback": traceback.format_exc()}
                print(f"[ERROR] {ep} failed (stage cache preserved for --only-failed resume):\n{traceback.format_exc()}", flush=True)
                free_vram()
            finally:
                state.setdefault("episodes", {})[ep] = {**results[ep], "pipeline_version": PIPELINE_VERSION,
                                                        "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
                save_batch_state(args.base_dir, state)

        print("\n[PROOF][BATCH-SUMMARY]", flush=True)
        for ep in episodes:
            r = results.get(ep, {"status": "skipped"})
            print(f"  {ep}: {r['status'].upper()}{' (reused)' if r.get('reused') else ''}{' - ' + r['error'].splitlines()[0] if r.get('error') else ''}", flush=True)
        if args.monitor_log:
            print(f"[PROOF][RESOURCES] {monitor.summary()}", flush=True)
        n_fail = sum(1 for r in results.values() if r["status"] != "passed")
        print(f"[PROOF][COMPLETE] Plan B v{PIPELINE_VERSION} on {GPU_NAME}: {len(results) - n_fail} passed, {n_fail} failed."
              + (" Re-run failures with --only-failed." if n_fail else ""), flush=True)
        return 1 if n_fail else 0
    finally:
        if args.monitor_log:
            monitor.stop()


if __name__ == "__main__":
    sys.exit(main())
