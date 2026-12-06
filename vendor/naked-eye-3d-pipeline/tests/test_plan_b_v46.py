#!/usr/bin/env python3
"""
Offline (CPU, no torch) regression tests for Plan B v4.6.0:
  1. Technique consolidation: only A / F1 / F2 allowed; B / C / D / E rejected; 25-episode remap counts (A=13, F1=11, F2=1)
  2. Full-frame 100% programmatic QC audit (alpha_flicker, fg_area_jump, border_ghosting, floating_blob, pop_drop)
  3. 100% all-frame numbered contact sheets & full-res suspect triptychs
  4. Frame-indexed targeted repair (parse_frame_spec, load_frame_fixes, interpolate_alpha, tighten_edge, fill_holes,
     override_pop, replace_alpha, replace_frame)
  5. Unified -16 LUFS audio loudnorm filter graph
  6. End-to-end --export-review-cache + frame_fixes.json + --patch-frames (pure CPU Stage 5 re-render without GPU)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import plan_b_render_v4 as r  # noqa: E402

H, W = r.TARGET_H, r.TARGET_W
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def make_clip(path, seconds=2.0, fps=24, w=W, h=H, audio=None):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={w}x{h}:r={fps}:d={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"aevalsrc={audio[1]}*sin(2*PI*300*t):s=48000:d={audio[0]}"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac"]
    subprocess.run(cmd + [path], check=True)
    return path


class TestTechConsolidationV46(unittest.TestCase):
    def test_only_a_f1_f2_supported_and_legacy_techs_rejected(self):
        self.assertEqual(r.VALID_TECHS, ("A", "F1", "F2"))
        self.assertEqual(set(r.DEFAULT_Z_BY_TECH.keys()), {"A", "F1", "F2"})
        self.assertFalse(hasattr(r, "make_photographic_window_frame"))
        self.assertFalse(hasattr(r, "make_polaroid_overlay"))
        for dead in ("B", "C", "D", "E"):
            with self.assertRaises(ValueError):
                r.build_static_overlay(dead)
            with self.assertRaises(ValueError):
                r.get_frame_border_mask(dead)

    def test_25_episode_remap_counts_and_spot_checks(self):
        self.assertEqual(len(r.KNOWN_PRESETS), 25)
        counts = {"A": 0, "F1": 0, "F2": 0}
        for ep, (tech, z, _, _) in r.KNOWN_PRESETS.items():
            self.assertIn(tech, r.VALID_TECHS, ep)
            counts[tech] += 1
            self.assertEqual(z, r.DEFAULT_Z_BY_TECH[tech], ep)
        self.assertEqual(counts, {"A": 13, "F1": 11, "F2": 1})
        self.assertEqual(r.KNOWN_PRESETS["3D-03"][0], "A")
        self.assertEqual(r.KNOWN_PRESETS["3D-08"][0], "F1")
        self.assertEqual(r.KNOWN_PRESETS["3D-09"][0], "F1")
        self.assertEqual(r.KNOWN_PRESETS["3D-10"][0], "A")
        self.assertEqual(r.KNOWN_PRESETS["3D-17"][0], "F2")


class TestAllFrameAuditAndReviewSheets(unittest.TestCase):
    def test_programmatic_audit_flags_flicker_ghosting_blob_and_pop_drop(self):
        bm = r.get_frame_border_mask("A")
        base = np.zeros((H, W), dtype=np.float32)
        base[250:1200, 340:740] = 1.0  # cleanly crossing top bar (< 419)
        recs = []
        # Frame 0: clean baseline
        recs.append(r.analyze_frame_qc(0, 24.0, base, None, base, bm, 60000, None, 1.0))
        # Frame 1: clean neighbor
        recs.append(r.analyze_frame_qc(1, 24.0, base, base, base, bm, 60000, 60000, 1.0))
        # Frame 2: sudden alpha flicker + pop drop (subject shrinks drastically)
        flick = np.zeros((H, W), dtype=np.float32)
        flick[500:900, 400:600] = 1.0
        recs.append(r.analyze_frame_qc(2, 24.0, flick, base, flick, bm, 0, 60000, 1.0))
        # Frame 3: border ghosting (large semi-transparent band on top black bar)
        ghost = base.copy()
        ghost[250:419, 340:740] = 0.45
        recs.append(r.analyze_frame_qc(3, 24.0, base, base, ghost, bm, 0, 60000, 1.0))
        # Frame 4: floating noise blob on top black bar
        blob = base.copy()
        blob[50:65, 50:65] = 0.9  # 225 px isolated speck < 400 px
        recs.append(r.analyze_frame_qc(4, 24.0, blob, base, blob, bm, 60000, 60000, 1.0))

        summary = r.summarize_frame_qc("3D-07", recs)
        self.assertEqual(summary["total_frames"], 5)
        self.assertEqual(summary["suspect_frames"], [2, 3, 4])
        by_f = {d["frame"]: set(d["reasons"]) for d in summary["suspect_details"]}
        self.assertIn("alpha_flicker", by_f[2])
        self.assertIn("pop_drop", by_f[2])
        self.assertIn("border_ghosting", by_f[3])
        self.assertIn("floating_blob", by_f[4])

    def test_all_frame_review_sheets_cover_100_percent_frames_and_triptych(self):
        with tempfile.TemporaryDirectory() as td:
            thumbs = [np.full((r.REVIEW_THUMB_H, r.REVIEW_THUMB_W, 3), i % 255, np.uint8) for i in range(48)]
            sheets = r.build_all_frame_review_sheets(thumbs, os.path.join(td, "sheets"), suspect_set={5, 42}, fixed_set={10})
            self.assertEqual(len(sheets), 2)  # 40 + 8 frames
            self.assertTrue(sheets[0].endswith("sheet_01_f000-039.jpg"))
            self.assertTrue(sheets[1].endswith("sheet_02_f040-047.jpg"))
            img = cv2.imread(sheets[0])
            self.assertEqual(img.shape[:2], (r.REVIEW_SHEET_ROWS * r.REVIEW_THUMB_H, r.REVIEW_SHEET_COLS * r.REVIEW_THUMB_W))

            raw = np.full((H, W, 3), 120, np.uint8)
            alp = np.full((H, W), 0.7, np.float32)
            tri_p = r.export_suspect_triptych(5, raw, alp, raw, ["border_ghosting"], os.path.join(td, "sus"))
            self.assertTrue(os.path.isfile(tri_p))
            tri = cv2.imread(tri_p)
            self.assertEqual(tri.shape[:2], (960 + 52, 540 * 3))


class TestFrameIndexedFixes(unittest.TestCase):
    def test_parse_frame_spec_and_bounds(self):
        self.assertEqual(r.parse_frame_spec(5, 20), [5])
        self.assertEqual(r.parse_frame_spec([2, 10, 2], 20), [2, 10])
        self.assertEqual(r.parse_frame_spec("3-5, 10, 12-13", 20), [3, 4, 5, 10, 12, 13])
        with self.assertRaises(ValueError):
            r.parse_frame_spec("18-22", 20)
        with self.assertRaises(ValueError):
            r.parse_frame_spec("10-5", 20)

    def test_apply_alpha_and_comp_fixes(self):
        with tempfile.TemporaryDirectory() as td:
            # Build 5-frame MatteCache: frame 2 is blank (broken), frames 1 and 3 are solid 1.0
            arr = np.zeros((5, H, W), dtype=np.uint8)
            arr[1, 300:900, 300:700] = 255
            arr[3, 300:900, 300:700] = 255
            matte = r.MatteCache(arr, "test")

            # 1. interpolate_alpha fixes frame 2 from frames 1 and 3
            a_fix, pop_ovr, acts = r.apply_frame_alpha_fixes(
                2, matte.alpha(2), np.zeros((H, W, 3), np.uint8),
                [{"action": "interpolate_alpha", "_run_start": 2, "_run_end": 2}],
                matte, td, 5,
            )
            self.assertIsNone(pop_ovr)
            self.assertGreater(float(a_fix[500, 500]), 0.99)
            self.assertTrue(any("interpolate_alpha(1->3)" in x for x in acts))

            # 2. tighten_edge removes 0.20 semi-alpha ghosting
            semi = np.full((H, W), 0.20, np.float32)
            semi[500:700, 400:600] = 0.95
            a_t, _, _ = r.apply_frame_alpha_fixes(
                1, semi, np.zeros((H, W, 3), np.uint8),
                [{"action": "tighten_edge", "low": 0.30, "high": 0.80}],
                matte, td, 5,
            )
            self.assertEqual(float(a_t[100, 100]), 0.0)
            self.assertEqual(float(a_t[600, 500]), 1.0)

            # 3. override_pop + replace_alpha + replace_frame
            custom_a = os.path.join(td, "alpha_00004.png")
            cv2.imwrite(custom_a, np.full((H, W), 200, np.uint8))
            a_r, pop_r, _ = r.apply_frame_alpha_fixes(
                4, matte.alpha(4), np.zeros((H, W, 3), np.uint8),
                [{"action": "replace_alpha", "path": "alpha_00004.png"}, {"action": "override_pop", "value": 0.0}],
                matte, td, 5,
            )
            self.assertAlmostEqual(float(a_r[10, 10]), 200 / 255.0, places=3)
            self.assertEqual(pop_r, 0.0)

            custom_f = os.path.join(td, "frame_00004.png")
            cv2.imwrite(custom_f, np.full((H, W, 3), (11, 22, 33), np.uint8))
            comp_r, c_acts = r.apply_frame_comp_fixes(
                4, np.zeros((H, W, 3), np.uint8),
                [{"action": "replace_frame", "path": "frame_00004.png"}], td,
            )
            self.assertEqual(tuple(comp_r[10, 10]), (11, 22, 33))
            self.assertEqual(len(c_acts), 1)

    def test_loudnorm_filter_in_audio_args(self):
        _, flt, _ = r.build_audio_args("src.mp4", True, None, 10.0, loudnorm=True, target_lufs=-16.0)
        self.assertIn("loudnorm=I=-16.0:TP=-2.0:LRA=11.0", flt[1])
        self.assertIn("alimiter=limit=-3.0dB:level=disabled", flt[1])


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg not installed")
class TestEndToEndReviewCacheAndPatchFrames(unittest.TestCase):
    def test_export_review_cache_and_cpu_patch_frames_fixes_broken_frame(self):
        with tempfile.TemporaryDirectory() as td:
            base = os.path.join(td, "base")
            cache_root = os.path.join(td, "cache")
            ep_dir = os.path.join(base, "3D-07-测试")
            os.makedirs(ep_dir)
            make_clip(os.path.join(ep_dir, "3D-07-初版成片.mp4"), seconds=2.5, audio=(2.5, 0.9))
            n = 60

            specs, fails = r.preflight_episodes(base, ["3D-07"])
            self.assertEqual(fails, {})
            spec = specs[0]
            keys = r.stage_cache_keys(spec, "matanyone2")
            ep_cache = r.episode_cache_dir("3D-07", cache_root=cache_root)
            pha_dir = os.path.join(ep_cache, "pha")
            os.makedirs(pha_dir, exist_ok=True)

            mask_png = os.path.join(ep_cache, "first_mask.png")
            cv2.imwrite(mask_png, np.zeros((H, W), np.uint8))
            r._write_stage_done(ep_cache, "stage2", {
                "cache_key": keys["stage2"], "mask_png": mask_png, "birefnet_rev": "stub", "elapsed_sec": 0.0,
            })
            # Frame 36 deliberately has a broken blank matte (flicker + pop drop!)
            for i in range(n):
                a = np.zeros((H, W), np.uint8)
                if i != 36:
                    top = int(900 - 700 * i / (n - 1))
                    a[top:top + 700, 340:740] = 255
                cv2.imwrite(os.path.join(pha_dir, f"{i:05d}.png"), a, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
            r._write_stage_done(ep_cache, "stage3", {
                "cache_key": keys["stage3"], "pha_dir": pha_dir, "n_frames": n,
                "matte_info": {"alpha_source": "disk_png_sequence", "matte_frame_count": n,
                               "raw_resolution": f"{W}x{H}", "aligned_via_resize": False, "pha_dir": pha_dir},
                "matting_info": {"engine": "stub", "mode": "streaming_disk_png"}, "elapsed_sec": 0.0,
            })
            depth_json = os.path.join(ep_cache, "stage4_depth.json")
            z_curve = [round(float(x), 6) for x in np.linspace(0.3, 0.8, n)]
            with open(depth_json, "w", encoding="utf-8") as f:
                json.dump({"z_med": z_curve, "z_p90": z_curve, "depth_frames": n}, f)
            r._write_stage_done(ep_cache, "stage4", {
                "cache_key": keys["stage4"], "depth_json": depth_json, "depth_frames": n,
                "vda_max_res": r.VDA_MAX_RES, "vda_git_sha": "stub", "vda_ckpt_sha256": None, "elapsed_sec": 0.0,
            })

            # Pass 1: render + export _review_cache (local cache deleted afterward, simulating Colab disconnect)
            key1 = r.render_key(spec, None, "matanyone2", True, "test_v46")
            m1 = r.process_episode(
                spec, None, None, "matanyone2", True, render_key_value=key1,
                isolated_stages=True, cache_root=cache_root, keep_cache=False, export_review_cache_flag=True,
                birefnet_verify=False,
            )
            self.assertTrue(m1["qc"]["passed"], m1["qc"]["failures"])
            self.assertIn(36, m1["qc"]["all_frame_audit"]["suspect_frames"])
            self.assertTrue(os.path.isdir(os.path.join(ep_dir, "3D-07-全帧复核")))
            self.assertTrue(os.path.isfile(os.path.join(ep_dir, "3D-07-全帧复核", "suspects", "suspect_0036.jpg")))
            self.assertTrue(os.path.isfile(os.path.join(ep_dir, r.REVIEW_CACHE_DIRNAME, "pha.tar")))
            self.assertFalse(os.path.exists(ep_cache))

            # Pass 2: author frame_fixes.json targeting ONLY frame #36 and run --patch-frames (CPU-only!)
            with open(os.path.join(ep_dir, "frame_fixes.json"), "w", encoding="utf-8") as f:
                json.dump({"fixes": [{"frames": [36], "action": "interpolate_alpha", "from": 35, "to": 37}]}, f)
            key2 = r.render_key(spec, None, "matanyone2", True, "test_v46")
            self.assertNotEqual(key1, key2)

            m2 = r.process_episode(
                spec, None, None, "matanyone2", True, render_key_value=key2,
                isolated_stages=True, cache_root=cache_root, keep_cache=False, patch_frames=True,
            )
            self.assertTrue(m2["qc"]["passed"], m2["qc"]["failures"])
            self.assertTrue(m2["cache"]["patch_frames_mode"])
            self.assertEqual(m2["frame_fixes"]["fixed_frames"], [36])
            self.assertNotIn(36, m2["qc"]["all_frame_audit"]["suspect_frames"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
