# naked-eye-3d-pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gavin-gu-oss/naked-eye-3d-pipeline/blob/main/notebooks/PlanB_Colab_Runner.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end **Naked-Eye 3D** pet short-video production skill and cinema-grade GPU post-production pipeline (**Plan B v4.9.0 Formal Production**). See [CHANGELOG.md](CHANGELOG.md) for release notes and [docs/UPDATE_LOG.md](docs/UPDATE_LOG.md) for per-push audit records.

## Formal Production & On-Demand Full-Frame QC Policy (v4.9.0, 2026-11-30)

- **Promoted to Formal Production**: Following full-frame verification across `3D-03` through `3D-07` (8/8 PASS across Colab L4 and Kaggle), Plan B v4.9.0 is the formal production pipeline.
- **Direct Finished-Video Output (Default)**: Routine batches directly output finished MP4 deliverables with BGM and 3:4 covers (`--no-export-review-sheets`, `EXPORT_REVIEW_SHEETS = False` in Colab), skipping full-frame visual sheet export.
- **On-Demand Full-Frame QC Only on Failures**: Only when a finished video fails visual review or shows noticeable anomalies, re-run with `--export-review-sheets` (`EXPORT_REVIEW_SHEETS = True`) to export the 6 numbered full-frame review sheets (`sheet_01`–`sheet_06`, `f000`–`f239`) and suspect triptychs for frame-indexed repair.
- **11-Item Visual QC Revision (2026-11-30)**: Inherent source-video defects are listed separately and do not act as sole veto items; Item 10 (face width `>=40%` and dual top/bottom pop-out) is recorded as a reference metric only, with final PASS/FAIL determined by the remaining 10 items.

## What Makes Plan B v4.9 Different

Most AI naked-eye 3D videos bake borders into the video generator prompt, causing warped bars, flickering fur, and blurry compression. Plan B strictly separates **clean borderless generation (Block A)** from **lossless GPU 3D compositing + 100% all-frame cross-verified QC & auto-repair (Block B)**. **NVIDIA L4 is the minimum** for full renders (pure CPU `--patch-frames` requires 0 GPU).

1. **6-Module `pipeline/` Architecture + Quality Profiles (v4.7)**:
   - Clean separation across `pipeline/config.py`, `pipeline/overlays.py`, `pipeline/matting.py`, `pipeline/qc.py`, `pipeline/repair.py`, and `pipeline/delivery.py` while keeping `scripts/plan_b_render_v4.py` 100% backward-compatible as unified CLI entry.
   - Externalized quality profiles: `profiles/standard.json` (10s, max 3 auto-repair rounds) and `profiles/premium.json` (20s, max 5 rounds, lazy SAM2 enabled).
2. **Stage-Isolated Subprocesses + O(1)-RAM Disk Cache (v4.5+)**:
   - Each heavy stage runs in its own child subprocess (`--run-stage stage1..stage5`), so the OS reclaims **100% of host RAM, GPU VRAM, and CUDA allocator fragmentation** between stages and across episodes without hard-splitting clips into 50-frame chunks.
   - Completed stages (`stage1`..`stage4`) are cached by input fingerprint under `{cache_dir}/{ep}/`. Failed episodes preserve their cache so `--only-failed` resumes immediately without re-running GPU stages.
   - **On-Demand Depth Skipping (v4.7)**: Automatically skips Stage 4 Video-Depth-Anything when `pop_t`, `pop_frame_start`, or `pop_trigger="border_touch"` is configured.
3. **Production vs. Verification Model Separation + RAFT Optical Flow (v4.7)**:
   - **Stage 3 (Production)**: [pq-yang/MatAnyone2](https://github.com/pq-yang/MatAnyone2) `0079197` streaming lossless PNG mattes (`DiskMatteSource`, O(1) RAM).
   - **Stage 3.5 (Independent Verification)**: [ZhengPeng7/BiRefNet](https://github.com/zhengpeng7/birefnet) `1024x1024` FP16 batched cross-check (`--birefnet-verify`, 0 new pip deps) catching persistent missing ears/paws & background false positives.
   - **Optical-Flow Temporal Audit**: `torchvision.models.optical_flow.raft_small` in native **FP32** on CUDA GPU (0 new pip deps, avoiding cuDNN `grid_sample` FP16/FP32 mismatch; CPU fallback: OpenCV `DISOpticalFlow`) with on-demand forward-backward occlusion & scene-cut verification.
4. **12-Dimension S/A/B/C/D Veto-First Scorecard & 100% Numbered Review Pack (v4.7)**:
   - Every frame (`#000`–`#N-1`) is scored across 12 interpretable dimensions with non-blocking severity flags (severe defects flag `D / FAIL` for repair priority without blocking final MP4 delivery), 4 explicit coverage metrics, `{ep}-frame-qc.json`, `{ep}-quality-summary.json`, 8×5 numbered review sheets (`{ep}-全帧复核/sheet_*.jpg`), and full-res `[Raw | Alpha | Composited]` suspect triptychs.
5. **Auto-Repair Closed Loop (`--auto-repair`) & Frame-Indexed Manual Patch (`--patch-frames`)**:
   - `--auto-repair` runs a fast in-memory preview audit first (no redundant intermediate MP4 encode), merges contiguous anomaly spans, escalates repairs across rounds (unified `refine_alpha` baseline, dual-neighbor optical-flow non-degradation + anti-BiRefNet self-verification rollback guard, optional lazy `--enable-sam2` with VRAM unloading), logs every attempt to `{ep}-repair-history.jsonl`, and **encodes the final MP4 only once**.
   - Manual `frame_fixes.json` + `--patch-frames` + `--export-review-cache` allows instant CPU-only targeted edits on exact frame indices without re-running Stage 1–4.
6. **Technique Consolidation (`A / F1 / F2`) + Localized `pop_region` + Unified `-16 LUFS` Audio**:
   - Crisp `1080x1920` overlays (`A`, `F1`, `F2`) with optional `pop_region` (`all` | `top_only` | `bottom_only`), `-16 LUFS` loudnorm + `-3 dB` hard limiter (`True Peak <= -1.0 dBTP` after AAC), and strict hard QC + atomic delivery.

### `planb_config.json` keys (all optional)

| Key | Meaning |
| --- | --- |
| `tech` | `A` `F1` `F2` (default: 25-episode preset) |
| `pop_region` | `all` (default), `top_only`, `bottom_only` (localized pop-out region) |
| `source_video` / `source_revision` | Exact source clip file name, or revision such as `"R5"` |
| `expected_duration_sec` / `expected_fps` | Target specs; must match the real clip (default: read from the clip) |
| `z_thresh` | Manual frame depth (skips auto calibration) |
| `pop_trigger` | `median` (default), `p90`, `border_touch`, `frame_range` |
| `pop_t` / `pop_end_t` | Manual pop-out start / optional retreat time in seconds (skips Stage 4 depth) |
| `pop_frame_start` / `pop_frame_end` | Exact frame-index pop-out window (skips Stage 4 depth) |
| `pop_allow_retreat` | Allow the subject to go back behind the frame (default `false`) |
| `pop_ramp_sec` | Pop transition length (default `0.12`; `0` = instant) |
| `sr_strength` | Real-ESRGAN vs bicubic blend `0`..`1` (default `0.7`; `0` = no SR model) |
| `loudnorm_enabled` / `target_lufs` | Unified loudness normalization (default `true` / `-16.0`) |
| `composite_linear` | Composite in linear light (default `false`, for A/B comparison) |
| `qc_min_pop_px` / `qc_min_pop_frame_px` / `qc_min_pop_sec` | Real pop-out thresholds (defaults `4000` / `1500` / `0.5`) |
| `cover_t` / `cover_window` | Preferred cover time / window |

### CLI

`--episodes ...`, `--profile standard|premium`, `--birefnet-verify` / `--no-birefnet-verify`, `--optical-flow` / `--no-optical-flow`, `--auto-repair`, `--max-repair-rounds`, `--enable-sam2`, `--export-review-cache`, `--export-review-sheets` / `--no-export-review-sheets` (default: off for formal direct delivery), `--patch-frames`, `--gpu-patch`, `--frame-fixes`, `--preflight-only`, `--only-failed`, `--force`, `--cache-dir`, `--keep-cache`, `--clear-cache`, `--no-stage-isolation`, `--monitor-log`, `--monitor-interval`, `--allow-upstream-matting-fallback`, `--check-streaming-matting`, `--source-video`, `--matting-engine`, `--no-auto-depth`.

## Repository Structure

```text
naked-eye-3d-pipeline/
├── CHANGELOG.md                              # Detailed release notes & root-cause history
├── SKILL.md                                  # Agent skill specification
├── README.md
├── LICENSE
├── requirements.txt                          # Mirrors PINNED_PIP_PKGS (tests enforce it)
├── .github/workflows/cpu-regression.yml      # CPU regression on every push
├── models/
│   └── model_lock.json                       # Unified model version lock & optional SHA256 checks
├── profiles/
│   ├── standard.json                         # 10s standard profile (12D weights/thresholds, max 3 repair rounds)
│   └── premium.json                          # 20s premium profile (stricter thresholds, max 5 rounds, lazy SAM2)
├── pipeline/
│   ├── config.py                             # Presets, profile loader & on-demand depth policy
│   ├── overlays.py                           # 3-layer RGBA overlays (A/F1/F2), pop_region & foreground decontamination
│   ├── matting.py                            # Stage 3.5 BiRefNet independent cross-check & lazy SAM2 anomaly relocator
│   ├── qc.py                                 # RAFT/DIS optical flow, 12D S/A/B/C/D veto-first scorecard & review sheets
│   ├── repair.py                             # Span merging, auto-repair planner, rollback guard & repair_history.jsonl
│   └── delivery.py                           # -16 LUFS audio graph, 3:4 cover scoring & atomic promotion
├── docs/
│   ├── UPDATE_LOG.md                         # Per-push GitHub update audit trail
│   ├── v4.5.0-usage-issues.md                # v4.5.0 run feedback log
│   └── v4.6.0-requirements.md                # v4.6.0 spec & frame-indexed repair design
├── notebooks/
│   └── PlanB_Colab_Runner.ipynb              # One-click Colab formal batch runner (v4.9.0 direct delivery & on-demand sheets)
├── scripts/
│   └── plan_b_render_v4.py                   # Plan B v4.9.0 unified CLI & backward-compatible facade
└── tests/
    ├── test_plan_b_v41.py                    # v4.1 API regression (P0-1 .. P1-5)
    ├── test_plan_b_v44.py                    # v4.4 audit regression + auto-imports v4.5/v4.6/v4.7 for CI
    ├── test_plan_b_v45.py                    # v4.5 DiskMatteSource, stage isolation, cache & monitor tests
    ├── test_plan_b_v46.py                    # v4.6 A/F consolidation, 100% frame audit, --patch-frames & loudnorm
    └── test_plan_b_v47.py                    # v4.7 6 modules, profiles, BiRefNet cross-check, RAFT/DIS, 12D & auto-repair
```

## Quick Start (Recommended: Official Colab Web Notebook)

1. Open `notebooks/PlanB_Colab_Runner.ipynb` in Google Colab.
2. Select **Runtime -> Change runtime type -> L4 GPU** (**T4 is banned** due to host RAM OOM; switch to **A100** only after verifying L4 is unavailable twice).
3. Enter episode IDs (e.g. `3D-08 3D-09 3D-10`), keep `EXPORT_REVIEW_SHEETS = False` (formal direct delivery) and `EXPORT_REVIEW_CACHE = True`, and run all cells to output finished MP4 deliverables and 3-in-1 cover candidates directly.
4. Only if a finished video fails visual review, enable `EXPORT_REVIEW_SHEETS = True` (or `--patch-frames --export-review-sheets`) to inspect the 6 numbered review sheets (`{ep}-全帧复核/`) and apply targeted fixes via `frame_fixes.json` without re-running Stage 1–4.
5. Click **Disconnect and delete runtime** as soon as the batch finishes.

## Supported 3D Framing Techniques (v4.6.0)

| Code | Technique | Visual Effect |
| --- | --- | --- |
| `A` | Top/Bottom `#000000` 21.8% Letterbox | Cinema widescreen dual pop-out (ears over top bar, paws over bottom bar) |
| `F1` | Minimalist Text-Free Rounded Phone Bezel | "Live wallpaper" cat stepping out of a clean phone screen |
| `F2` | Minimalist Text-Free 4-Corner Viewfinder | Candid street-camera frame break with subtle outer vignette |
