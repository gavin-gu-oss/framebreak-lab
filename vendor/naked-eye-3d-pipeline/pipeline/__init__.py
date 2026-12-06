"""
Naked-Eye 3D Plan B v4.9.0 modular pipeline package.

Six high-cohesion modules:
  - config:   constants, unified model_lock.json loader, profiles (standard/premium), 25-episode A/F presets,
              run-mode definitions (full_render / cpu_patch / gpu_patch), pop schedule helpers
  - overlays: A / F1 / F2 single-layer RGBA overlays, localized pop_region masks, 3-layer compositing
  - matting:  BiRefNet full-frame independent cross-verification (Stage 3.5) with commit tracking & lazy SAM2 relocator
  - qc:       RAFT / DIS optical-flow motion-compensated temporal audit (with on-demand forward-backward occlusion check),
              12-dimension S/A/B/C/D scorecard (non-blocking), 4-metric coverage tracking & on-demand numbered review sheets
  - repair:   contiguous anomaly span merging, --auto-repair closed loop with staged escalation, unified refine_alpha
              baseline, neighbor non-degradation rollback, anti-self-verification bias & repair_history.jsonl
  - delivery: -16 LUFS audio filter graph, 3:4 cover scoring, final hard QC, quality-summary.json & atomic promotion
"""

PIPELINE_VERSION = "4.9.0"
