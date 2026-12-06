---
name: naked-eye-3d-pipeline
description: End-to-end formal production pipeline for Xiaohongshu Naked-Eye 3D pet short videos (Plan B v4.9.0). Use when planning or revising Naked-Eye 3D episodes, generating borderless 9:16 first-frame images, writing 10-second or 20-second clean Block A video prompts, running on-demand batch rendering in Google Colab Web Notebook (L4 primary, A100 fallback only after verifying L4 is unavailable twice, T4 banned, 6-module pipeline/ + models/model_lock.json + standard/premium profiles, direct formal finished-video output with on-demand full-frame review sheets only on failures via --export-review-sheets, MatAnyone 2 + BiRefNet + RAFT FP32 + 12D scorecard + --auto-repair + A/F1/F2 overlays + -16 LUFS loudnorm), running on-demand 11-item visual QC (source defects separated; Item 10 face width & pop-out as reference), or designing high-CTR 3:4 Xiaohongshu covers.
---
# naked-eye-3d-pipeline

Formal production standard for Xiaohongshu Naked-Eye 3D pet short videos using the **Plan B v4.9.0** architecture: clean borderless AI video generation (Block A) paired with on-demand Colab L4 GPU post-production (Block B) featuring direct finished-video delivery (`--no-export-review-sheets` by default) and exception-triggered full-frame review (`--export-review-sheets` only when a finished video fails inspection).

## When to Use

Trigger this skill whenever the user asks to:

- Plan, rewrite, or batch-produce Naked-Eye 3D pet video episodes (first-frame images, prompts, and Xiaohongshu copy).
- Run, repair, or extend the Plan B v4.9.0 GPU/CPU post-production pipeline (`notebooks/PlanB_Colab_Runner.ipynb`, `scripts/plan_b_render_v4.py`, `pipeline/*.py`, `profiles/*.json`, `models/model_lock.json`).
- Perform on-demand full-frame visual QC (`{ep}-全帧复核/`) and 11-item visual review when a finished video fails inspection.
- Author `frame_fixes.json` targeted patches or run `--auto-repair` / `--patch-frames`.
- Design high-CTR 3:4 finished Xiaohongshu covers emphasizing cuteness, strong visual hooks, and unmistakable 3D pop-out depth.

## Division of Labor

Keep responsibilities strictly separated to avoid duplicate GPU/credit spend:

- **Planner & Creative Lead (Gemini)**: Own episode planning, locked borderless 9:16 first frames, verbatim Block A English prompts, Plan B rendering code & `docs/UPDATE_LOG.md` audit trail, 11-item visual QC, and high-CTR 3:4 finished covers.
- **Generator & Batch Runner (Muse)**: Generate clean raw clips (`*-初版成片.mp4` or revisioned `*-初版成片-R*.mp4`, native 24fps, zero borders, zero BGM) strictly using the locked first frame and verbatim Block A prompt. On user command, execute on-demand batch rendering via official Google Colab Web Notebook (`notebooks/PlanB_Colab_Runner.ipynb`), upload finished clips back to Drive, release the GPU runtime immediately, and report `ffprobe` proof, `render-manifest.json` & `quality-summary.json` summary, `resource_monitor.txt` peaks, and actual credit consumption.
- **Credit Reporting Rule**: Only report Flow or Colab credit consumption and remaining balance on turns that actually generated video or consumed GPU compute units.
- **GitHub Update Audit Rule**: Every push to `gavin-gu-oss/naked-eye-3d-pipeline` MUST bump semantic version and prepend an entry to `docs/UPDATE_LOG.md` (timestamp, author, version/commit, changes, reason, files, rollback point, verification status).

## Step 1: Naming, Character Lock, and Borderless 9:16 First Frame

Enforce these visual and naming rules on every episode:

- **Species-Only Public Naming**: Never place internal pet names in titles, copy, filenames, or Drive folder names. Always use breed names only (for example: `三花猫`, `黑白奶牛猫`, `海豹双色布偶猫`, `英短金渐层`, `缅因猫银虎斑`).
- **Youthful Realism Standard**: Generate 4–6 month kitten proportions (6–8 months for Maine Coon), glossy dark pupils covering 75%–85% of the eye with crisp white catchlights, rounded non-scowling eyelids, and zero collars, clothes, human hands, text, or watermarks.
- **Strictly Borderless 9:16 Full-Bleed Frame**: Never bake black bars, phone bezels, or viewfinder brackets into the first frame. All 3D framing is composited losslessly in Block B.
- **Composition Runway**: Place the kitten in the mid-ground (25%–35% frame height) with generous empty headroom above the ears (0% ear cropping) and a clear forward path toward the camera.
- **Inline Visual Review**: Always inspect every generated first frame and display all locked images inline for user review before handing off to video generation.

## Step 2: Block A Clean Video Prompt (10s Standard / 20s Extend)

Write Block A in English as a single unbroken live-action continuous shot with explicit timecodes:

- `0.0–2.8s`: Grounded opening interaction in the mid-ground (tapping a leaf, petal, reed, or stepping across a threshold).
- `2.8–5.6s`: Continuous forward trot or walk straight toward the static low-angle camera with natural weight and zero cuts or zooms.
- `5.6–7.6s`: Arrival in crisp macro foreground close-up with full ear clearance (0% ear cropping).
- `7.6–10.0s`: Self-initiated solo kitten close-up ending action (licking nose tip, high-five paw tap, sniffing lens, gentle yawn, kneading, shaking off dew, or slow affectionate blink) without retreating. Never prompt human hands touching the cat.
- **Audio Lock**: Authentic quiet real-world ambient sound and soft cat footsteps/sniffs/purrs only. Strictly prohibit background music and vocals in Block A.

## Step 3: Block B Plan B v4.7.6 GPU Post-Production (Zero-Downgrade)

Run on-demand batches in the official Google Colab Web Notebook (`notebooks/PlanB_Colab_Runner.ipynb`) calling `scripts/plan_b_render_v4.py` (backed by 6 `pipeline/` modules). Never silently downgrade to T4, CPU, lower resolution, Lanczos upscaling, `u2net`, `mp4v`, or 30fps frame duplication.

- **GPU Priority Policy**: Prefer Colab **L4 (24GB VRAM, 53GB RAM)**. **Colab T4 is strictly banned** (12.7GB host RAM OOMs). Fallback to **A100** is allowed **ONLY after verifying L4 is unavailable twice**. Pure CPU `--patch-frames` (`cpu_patch` mode) requires 0 GPU and strictly blocks GPU model invocation unless `--gpu-patch` or a GPU action is requested (`gpu_patch` mode).
- **Unified Model Lock (`models/model_lock.json`) & Dual Quality Profiles (`profiles/*.json`)**:
  - `models/model_lock.json` centralizes pinned commits/revisions for MatAnyone2 (`0079197`), MatAnyone1 (`e5ddc53`), BiRefNet, SAM2.1, Video-Depth-Anything (`v1.3.1`), RAFT Small (`Raft_Small_Weights.DEFAULT`), and Real-ESRGAN (with optional SHA256 check). Actual resolved commits are logged in Stage 3.5, Stage 5, `render-manifest.json`, and `quality-summary.json`.
  - `profiles/standard.json` (10s batch, max 3 repair rounds) and `profiles/premium.json` (20s premium, max 5 rounds, lazy SAM2). Both explicitly set `visual_score_blocks_delivery: false` (12D scores guide repair priority and never block MP4 output).
- **Stage-Isolated Subprocesses + O(1)-RAM Disk Cache + On-Demand Depth**:
  - Stages 1, 2, 3, 3.5, 4, and 5 each run in an isolated child subprocess (`--run-stage`), reclaiming 100% RAM/VRAM between stages.
  - Stage 1: `RealESRGAN_x2plus` FP16 batched (`batch=4`, OOM fallback to `1`); native `1080x1920` reused without re-encoding.
  - Stage 2: `BiRefNet` `1024x1024` FP16 first-frame anchor.
  - Stage 3 (Production): `MatAnyone2` streaming alpha-only lossless PNGs to `pha/00000.png..` (`DiskMatteSource`, O(1) RAM).
  - Stage 3.5 (Independent Verification): `BiRefNet` FP16 batched full-frame cross-check (`--birefnet-verify`) catching persistent ear/paw misses and background false positives, caching discrepancy reference masks in `ref_pha/`.
  - Stage 4 (On-Demand Depth): `Video-Depth-Anything-Small` (`max_res=960`) automatically skipped when `pop_t`, `pop_frame_start`, or `pop_trigger="border_touch"` is configured.
- **Stage 5: 3-Layer Compositing, Native FP32 RAFT Flow, 12D Scorecard, Auto-Repair & Single Final MP4 Encode**:
  - **Consolidated Framing Techniques (v4.6+)**: Only **`A`** (top/bottom `#000000` 21.8% letterbox), **`F1`** (text-free rounded matte black phone bezel), and **`F2`** (text-free 4-corner white viewfinder brackets) are supported (B/C/D/E removed; 25-episode remap: A=13, F1=11, F2=1). Supports localized `pop_region` (`all` | `top_only` | `bottom_only`).
  - **Optical-Flow Temporal Audit**: `torchvision.models.optical_flow.raft_small` in **native FP32** (`torchvision_raft_small_fp32`, avoiding cuDNN `grid_sample` FP16/FP32 crash; CPU fallback: OpenCV `DISOpticalFlow`) with **on-demand forward-backward occlusion & scene-cut verification** so fast cat movement is never misclassified as flicker.
  - **12-Dimension S/A/B/C/D Scorecard & 4 Coverage Metrics**: Scores 100% of frames (`0..N-1`), exports 8×5 numbered contact sheets (`{ep}-全帧复核/sheet_*.jpg`) and `[Raw | Alpha | Composited]` suspect triptychs, and tracks 4 explicit coverages (`decode`, `programmatic_qc`, `independent_model_verify`, `human_or_vlm_review`).
  - **Auto-Repair Closed Loop (`--auto-repair`) & Single Final Encode**: When `--auto-repair` is enabled, the initial pass runs as a fast in-memory preview + 100% QC audit without launching `ffmpeg`; repairs escalate across rounds (`flow_guided_interpolate`/`interpolate_alpha`/`tighten_edge`/`fill_holes` → `re_segment_birefnet` → lazy `sam2_relocate` with explicit VRAM unloading), compare on a unified `refine_alpha` baseline with dual-neighbor non-degradation & anti-BiRefNet self-verification bias rollback guards, log to `{ep}-repair-history.jsonl`, and **encode the final MP4 only once** after repairs finish.
  - **Manual Frame-Indexed Repair (`--patch-frames`)**: Export `_review_cache` with `--export-review-cache`, author `frame_fixes.json` targeting exact frame indices, and re-run `--patch-frames` (pure CPU unless `--gpu-patch` or GPU actions are used) to patch only target frames in seconds.
  - **Audio & Atomic Delivery**: `-16 LUFS` loudnorm + `-3 dB` hard limiter (`True Peak <= -1.0 dBTP` after AAC), 3:4 dynamic cover scoring, hard machine QC, and atomic promotion of MP4, covers, QC grid, `{ep}-frame-qc.json`, `{ep}-quality-summary.json`, `{ep}-repair-history.jsonl`, and `{ep}-render-manifest.json`.

## Step 4: Formal Direct-Delivery & On-Demand Full-Frame Visual QC (2026-11-30 Policy)

Plan B v4.9.0 has passed full-frame verification across `3D-03`–`3D-07` (8/8 PASS) and is promoted to **formal production**:

- **Direct Finished-Video Delivery (Default)**: Routine batches run with `--no-export-review-sheets` (`EXPORT_REVIEW_SHEETS = False`) to directly output finished MP4 deliverables with BGM, covers, and machine QC (`{ep}-quality-summary.json`, `{ep}-frame-qc.json`), without running mandatory full-frame sheet inspection.
- **Exception-Triggered Full-Frame QC**: Only when a finished video fails visual review or exhibits obvious defects, re-run with `--export-review-sheets` to generate the 6 numbered full-frame review sheets (`{ep}-全帧复核/sheet_01–06.jpg`, `f000`–`f239`) and suspect triptychs for diagnosis and `--patch-frames` repair.
- **11-Item Visual QC Criteria (2026-11-30 Revision)**:
  - Inherent **source-video defects** are listed separately and do not serve as sole veto items.
  - **Item 10** (close-up face width `>=40%` and dual top/bottom pop-out) is downgraded to a **reference metric** (record actual face width + pop-out status: dual / single / none); final PASS/FAIL is governed by the remaining 10 items.
- **High-CTR 3:4 Cover (`1080x1440`)**: Built from the best peak pop-out candidate with crisp eye catchlights, unmistakable 3D overhang shadow, and 4–8 character hook text that never covers the cat's face or ears.

## Gotchas

- **Avoid Third-Party CLI WebSockets**: Never rely on `google-colab-cli exec` for long GPU runs. Use the official Google Colab Web Notebook.
- **Release Runtime Immediately**: Always disconnect and delete the Colab runtime as soon as the batch finishes uploading to Drive.
- **Never `.half()` on torchvision RAFT**: `raft_small` builds FP32 coordinate grids internally; always keep it in native FP32 (`torchvision_raft_small_fp32`).
