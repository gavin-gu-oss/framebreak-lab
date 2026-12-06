"""
Plan B v4.7.5 configuration, unified model_lock.json loader, quality profiles (standard/premium),
25-episode A/F presets, run-mode definitions, and pop-out trigger/region helpers.
"""
import hashlib
import json
import os

from . import PIPELINE_VERSION  # noqa: F401

TARGET_W, TARGET_H = 1080, 1920
DEFAULT_Z_BY_TECH = {"A": 0.50, "F1": 0.50, "F2": 0.52}
VALID_TECHS = ("A", "F1", "F2")
VALID_POP_REGIONS = ("all", "top_only", "bottom_only")
POP_TRIGGERS = ("median", "p90", "border_touch", "frame_range")
DEFAULT_POP_TRIGGER = "median"
RUN_MODES = ("full_render", "cpu_patch", "gpu_patch")

# (tech, default_z, cover_t, nominal_duration_sec) — v4.6.0+ 25-episode remap (A: 13, F1: 11, F2: 1).
KNOWN_PRESETS = {
    "3D-01": ("A", 0.50, 7.5, 9.0),
    "3D-02": ("F1", 0.50, 16.5, 20.0),
    "3D-03": ("A", 0.50, 8.2, 10.0),
    "3D-04": ("F1", 0.50, 8.2, 10.0),
    "3D-05": ("A", 0.50, 8.2, 10.0),
    "3D-06": ("A", 0.50, 7.2, 10.0),
    "3D-07": ("A", 0.50, 8.2, 10.0),
    "3D-08": ("F1", 0.50, 8.0, 10.0),
    "3D-09": ("F1", 0.50, 7.2, 10.0),
    "3D-10": ("A", 0.50, 8.5, 10.0),
    "3D-11": ("A", 0.50, 8.2, 10.0),
    "3D-12": ("A", 0.50, 8.0, 10.0),
    "3D-13": ("F1", 0.50, 8.2, 10.0),
    "3D-14": ("F1", 0.50, 8.2, 10.0),
    "3D-15": ("A", 0.50, 8.2, 10.0),
    "3D-16": ("F1", 0.50, 8.0, 10.0),
    "3D-17": ("F2", 0.52, 8.2, 10.0),
    "3D-18": ("A", 0.50, 8.2, 10.0),
    "3D-19": ("F1", 0.50, 8.2, 10.0),
    "3D-20": ("F1", 0.50, 8.2, 10.0),
    "3D-21": ("A", 0.50, 8.2, 10.0),
    "3D-22": ("F1", 0.50, 8.2, 10.0),
    "3D-23": ("A", 0.50, 8.2, 10.0),
    "3D-24": ("A", 0.50, 8.2, 10.0),
    "3D-25": ("F1", 0.50, 8.2, 10.0),
}

DEFAULT_DIMENSION_WEIGHTS = {
    "subject_completeness": 0.15,
    "background_false_positive": 0.10,
    "subject_miss": 0.10,
    "edge_precision": 0.10,
    "fur_detail": 0.10,
    "temporal_consistency": 0.15,
    "popout_accuracy": 0.10,
    "spatial_occlusion": 0.05,
    "source_fidelity": 0.05,
    "lighting_shadow": 0.03,
    "sharpness": 0.04,
    "composite_naturalness": 0.03,
}

DEFAULT_GRADE_THRESHOLDS = {"S": 9.5, "A": 9.0, "B": 8.5, "C": 7.5}

DEFAULT_VETO_THRESHOLDS = {
    "min_birefnet_recall": 0.72,
    "max_birefnet_fp_ratio": 0.35,
    "min_alpha_iou": 0.80,
    "max_flow_warp_mae": 0.18,
    "max_border_semi_alpha_ratio": 0.50,
}

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROFILES_DIR = os.path.join(_REPO_ROOT, "profiles")
DEFAULT_MODEL_LOCK_PATH = os.path.join(_REPO_ROOT, "models", "model_lock.json")


def load_model_lock(path=None):
    """Load unified model version lock file (models/model_lock.json) with safe defaults."""
    lock_path = path or os.environ.get("PLANB_MODEL_LOCK") or DEFAULT_MODEL_LOCK_PATH
    data = {}
    if lock_path and os.path.isfile(lock_path):
        with open(lock_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    m2 = data.get("matanyone2") or {}
    m1 = data.get("matanyone1") or {}
    bf = data.get("birefnet") or {}
    s2 = data.get("sam2") or {}
    vda = data.get("video_depth_anything") or {}
    raft = data.get("raft_small") or {}
    esr = data.get("realesrgan") or {}
    return {
        "schema_version": data.get("schema_version", "1.0"),
        "lock_path": lock_path if (lock_path and os.path.isfile(lock_path)) else None,
        "matanyone2": {
            "repository": m2.get("repository", "https://github.com/pq-yang/MatAnyone2.git"),
            "source_commit": os.environ.get("PLANB_MATANYONE2_REF", m2.get("source_commit", "0079197")),
            "hf_repository": m2.get("hf_repository", "PeiqingYang/MatAnyone2"),
            "weights_revision": os.environ.get("PLANB_MATANYONE2_HF_REV", m2.get("weights_revision", "main")),
        },
        "matanyone1": {
            "repository": m1.get("repository", "https://github.com/pq-yang/MatAnyone.git"),
            "source_commit": os.environ.get("PLANB_MATANYONE1_REF", m1.get("source_commit", "e5ddc53")),
            "hf_repository": m1.get("hf_repository", "PeiqingYang/MatAnyone"),
            "weights_revision": os.environ.get("PLANB_MATANYONE1_HF_REV", m1.get("weights_revision", "main")),
        },
        "birefnet": {
            "repository": bf.get("repository", "ZhengPeng7/BiRefNet"),
            "revision": os.environ.get("PLANB_BIREFNET_REV", bf.get("revision", "main")),
            "precision": bf.get("precision", "fp16"),
        },
        "sam2": {
            "repository": os.environ.get("PLANB_SAM2_REPO", s2.get("repository", "facebook/sam2.1-hiera-small")),
            "revision": os.environ.get("PLANB_SAM2_REV", s2.get("revision", "main")),
        },
        "video_depth_anything": {
            "repository": vda.get("repository", "https://github.com/DepthAnything/Video-Depth-Anything.git"),
            "source_ref": os.environ.get("PLANB_VDA_REF", vda.get("source_ref", "v1.3.1")),
            "hf_repository": vda.get("hf_repository", "depth-anything/Video-Depth-Anything-Small"),
            "weights_revision": os.environ.get("PLANB_VDA_HF_REV", vda.get("weights_revision", "main")),
        },
        "raft_small": {
            "weights_enum": raft.get("weights_enum", "Raft_Small_Weights.DEFAULT"),
            "torchvision_min_version": raft.get("torchvision_min_version", "0.15.0"),
        },
        "realesrgan": {
            "url": esr.get("url", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"),
            "sha256": os.environ.get("PLANB_ESRGAN_SHA256") or esr.get("sha256"),
        },
    }


def resolve_pinned_deps(model_lock=None):
    """Flatten unified model_lock into legacy PINNED_DEPS dict so all callers stay 100% consistent."""
    lk = model_lock or load_model_lock()
    return {
        "matanyone2_repo": lk["matanyone2"]["repository"],
        "matanyone2_ref": lk["matanyone2"]["source_commit"],
        "matanyone1_repo": lk["matanyone1"]["repository"],
        "matanyone1_ref": lk["matanyone1"]["source_commit"],
        "vda_repo": lk["video_depth_anything"]["repository"],
        "vda_ref": lk["video_depth_anything"]["source_ref"],
        "vda_hf": lk["video_depth_anything"]["hf_repository"],
        "vda_hf_rev": lk["video_depth_anything"]["weights_revision"],
        "esrgan_url": lk["realesrgan"]["url"],
        "esrgan_sha256": lk["realesrgan"]["sha256"],
        "birefnet_repo": lk["birefnet"]["repository"],
        "birefnet_rev": lk["birefnet"]["revision"],
        "matanyone2_hf": lk["matanyone2"]["hf_repository"],
        "matanyone2_hf_rev": lk["matanyone2"]["weights_revision"],
        "matanyone1_hf": lk["matanyone1"]["hf_repository"],
        "matanyone1_hf_rev": lk["matanyone1"]["weights_revision"],
        "sam2_repo": lk["sam2"]["repository"],
        "sam2_rev": lk["sam2"]["revision"],
        "raft_weights": lk["raft_small"]["weights_enum"],
    }


def verify_file_sha256(path, expected_sha256, chunk_size=1024 * 1024):
    """Verify file SHA-256 when expected_sha256 is locked; returns (ok, actual_sha256)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    actual = h.hexdigest()
    if expected_sha256:
        return actual.lower() == str(expected_sha256).strip().lower(), actual
    return True, actual


def load_profile(name="standard"):
    """Load standard.json or premium.json quality profile with safe defaults."""
    profile_name = str(name or "standard").strip().lower()
    p = os.path.join(_PROFILES_DIR, f"{profile_name}.json")
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
    elif os.path.isfile(str(name)):
        with open(str(name), "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {"profile": profile_name}
    target_avg = float(data.get("target_average_score", data.get("min_average_score", 9.0 if profile_name == "standard" else 9.5)))
    target_frm = float(data.get("target_frame_score", data.get("min_frame_score", 8.5 if profile_name == "standard" else 9.0)))
    out = {
        "name": data.get("profile", profile_name),
        "profile": data.get("profile", profile_name),
        "max_repair_rounds": int(data.get("max_repair_rounds", 3 if profile_name == "standard" else 5)),
        "birefnet_verify": bool(data.get("birefnet_verify", True)),
        "optical_flow": bool(data.get("optical_flow", True)),
        "enable_sam2": bool(data.get("enable_sam2", profile_name == "premium")),
        "auto_skip_depth_on_simple_triggers": bool(data.get("auto_skip_depth_on_simple_triggers", profile_name == "standard")),
        "target_lufs": float(data.get("target_lufs", -16.0)),
        "visual_score_blocks_delivery": False,  # v4.7.5 policy: 12D visual score NEVER blocks MP4 delivery
        "grade_thresholds": dict(DEFAULT_GRADE_THRESHOLDS, **(data.get("grade_thresholds") or {})),
        "target_average_score": target_avg,
        "target_frame_score": target_frm,
        "min_average_score": target_avg,
        "min_frame_score": target_frm,
        "dimension_weights": dict(DEFAULT_DIMENSION_WEIGHTS, **(data.get("dimension_weights") or {})),
        "veto_thresholds": dict(DEFAULT_VETO_THRESHOLDS, **(data.get("veto_thresholds") or {})),
    }
    return out


def should_skip_depth_stage(spec, profile=None):
    """
    v4.7.x: Depth estimation (Video-Depth-Anything) is on-demand, not mandatory.
    Skip Stage 4 when:
      - manual pop_t is configured, OR
      - pop_frame_start is configured (exact frame-index pop control), OR
      - pop_trigger == 'border_touch' (simple forward-approach shot needs only matte-border contact).
    Returns (skip: bool, reason: str).
    """
    if spec.get("pop_t") is not None:
        return True, "manual_pop_t"
    if spec.get("pop_frame_start") is not None:
        return True, "frame_range_control"
    if spec.get("pop_trigger") == "border_touch":
        if profile is None or profile.get("auto_skip_depth_on_simple_triggers", True):
            return True, "border_touch_no_depth_needed"
    return False, "depth_required"
