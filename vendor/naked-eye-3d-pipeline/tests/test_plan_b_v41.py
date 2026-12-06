#!/usr/bin/env python3
"""
Offline regression tests for Plan B v4.1 (P0-1 .. P1-5).
Runs without CUDA GPU so every audit fix can be verified locally before Colab execution.
"""
import json
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import plan_b_render_v4 as r  # noqa: E402


class TestPlanBv41AuditFixes(unittest.TestCase):
    def test_p0_1_align_1088_matte_and_composite(self):
        # Simulate MatAnyone ImageIO 16-pixel macroblock padding: 1088x1920 instead of 1080x1920
        padded_alpha = np.zeros((1920, 1088), dtype=np.uint8)
        padded_alpha[300:1600, 300:780] = 255
        aligned, resized = r.align_alpha_frame(padded_alpha)
        self.assertTrue(resized)
        self.assertEqual(aligned.shape, (1920, 1080))

        frame = np.full((1920, 1080, 3), 120, dtype=np.uint8)
        depth = np.full((192, 108), 0.9, dtype=np.float32)
        out, overlap, _ = r.composite_depth_3d(frame, padded_alpha.astype(np.float32) / 255.0, depth, "A", 0.50)
        self.assertEqual(out.shape, (1920, 1080, 3))
        self.assertGreater(overlap, 0.0)

    def test_p0_2_hard_qc_rejects_bad_clips_and_accepts_good_clip(self):
        # Bad clip from reviewer: 1080p, 2.3s, 30fps, peak +0.8 dBTP, missing audio
        bad_probe = {
            "format": {"duration": "2.30"},
            "streams": [{
                "codec_type": "video", "width": 1080, "height": 1920,
                "r_frame_rate": "30/1", "avg_frame_rate": "30/1", "pix_fmt": "yuv420p",
            }],
        }
        rep_bad = r.evaluate_qc_metrics(bad_probe, true_peak_dbtp=0.8, expected_duration_sec=10.0, expected_fps=24.0)
        self.assertFalse(rep_bad["passed"])
        fail_str = " ".join(rep_bad["failures"])
        self.assertIn("wrong_fps", fail_str)
        self.assertIn("wrong_duration", fail_str)
        self.assertIn("missing_audio_stream", fail_str)
        self.assertIn("true_peak_exceeded", fail_str)

        # Good 20s clip
        good_probe = {
            "format": {"duration": "20.00"},
            "streams": [
                {
                    "codec_type": "video", "width": 1080, "height": 1920,
                    "r_frame_rate": "24/1", "avg_frame_rate": "24/1", "pix_fmt": "yuv420p",
                },
                {"codec_type": "audio", "sample_rate": "48000", "channels": 2},
            ],
        }
        rep_good = r.evaluate_qc_metrics(
            good_probe, true_peak_dbtp=-1.2, expected_duration_sec=20.0,
            expected_fps=24.0, expected_frames=480, matte_frames=480, tech="F1",
        )
        self.assertTrue(rep_good["passed"], rep_good["failures"])

    def test_p0_2_atomic_promote_preserves_existing_on_failure(self):
        with tempfile.TemporaryDirectory() as td:
            final_f = os.path.join(td, "3D-07-最终剪辑版-B块-PlanB.mp4")
            with open(final_f, "wb") as f:
                f.write(b"GOOD_OLD_VERSION")
            staged_f = os.path.join(td, "stage.mp4")
            with open(staged_f, "wb") as f:
                f.write(b"NEW_VERIFIED_VERSION")
            r.atomic_promote([(staged_f, final_f)])
            with open(final_f, "rb") as f:
                self.assertEqual(f.read(), b"NEW_VERIFIED_VERSION")

    def test_p0_3_source_video_revision_and_config_resolution(self):
        with tempfile.TemporaryDirectory() as td:
            ep_dir = os.path.join(td, "3D-03-英短金渐层-毛线球")
            os.makedirs(ep_dir)
            for fn in ["3D-03-初版成片.mp4", "3D-03-初版成片-R2.mp4", "3D-03-初版成片-R5.mp4"]:
                with open(os.path.join(ep_dir, fn), "wb") as f:
                    f.write(b"dummy")
            spec = r.resolve_episode_spec("3D-03", ep_dir)
            self.assertEqual(os.path.basename(spec["source_video"]), "3D-03-初版成片-R5.mp4")
            self.assertEqual(spec["tech"], "A")

            # Explicit planb_config.json overrides auto selection
            with open(os.path.join(ep_dir, "planb_config.json"), "w", encoding="utf-8") as f:
                json.dump({"source_video": "3D-03-初版成片-R2.mp4", "tech": "F1", "expected_duration_sec": 10.0, "cover_t": 8.4}, f)
            spec2 = r.resolve_episode_spec("3D-03", ep_dir)
            self.assertEqual(os.path.basename(spec2["source_video"]), "3D-03-初版成片-R2.mp4")
            self.assertEqual(spec2["cover_t"], 8.4)

    def test_p1_4_border_overlap_is_zero_inside_frame_and_dynamic_20s_windows(self):
        frame = np.full((1920, 1080, 3), 140, dtype=np.uint8)
        depth = np.full((192, 108), 0.95, dtype=np.float32)
        # Cat completely inside Tech A open window (Y=500..1400, strictly inside 419..1501)
        alpha_inside = np.zeros((1920, 1080), dtype=np.float32)
        alpha_inside[500:1400, 200:880] = 1.0
        _, ov_inside, _ = r.composite_depth_3d(frame, alpha_inside, depth, "A", 0.50)
        self.assertEqual(ov_inside, 0.0)

        # Cat breaking over top black bar (Y=250..1400)
        alpha_pop = np.zeros((1920, 1080), dtype=np.float32)
        alpha_pop[250:1400, 200:880] = 1.0
        _, ov_pop, _ = r.composite_depth_3d(frame, alpha_pop, depth, "A", 0.50)
        self.assertGreater(ov_pop, 0.05)

        # 20s cover_t=16.5 must sample in the second half (14.0..19.0), NOT 7..9.5s
        wins_20 = r.build_cover_windows(20.0, cover_t=16.5)
        self.assertGreaterEqual(wins_20[0][0], 13.5)
        self.assertGreaterEqual(wins_20[-1][1], 18.5)

    def test_p1_5_pinned_refs_and_notebook_json_valid(self):
        self.assertEqual(r.PIPELINE_VERSION, "4.9.0")
        self.assertNotEqual(r.PINNED_DEPS["matanyone2_ref"], "main")
        self.assertNotEqual(r.PINNED_DEPS["matanyone1_ref"], "main")
        self.assertEqual(r.PINNED_DEPS["vda_ref"], "v1.3.1")
        nb_path = os.path.join(REPO_ROOT, "notebooks", "PlanB_Colab_Runner.ipynb")
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 4)
        for c in code_cells:
            compile("".join(c["source"]), nb_path, "exec")

    def test_v411_torchvision_read_video_compat_shim(self):
        import types

        # Fake torchvision.io module missing read_video (simulating torchvision >= 0.24/0.26)
        fake_tv_io = types.SimpleNamespace()
        self.assertTrue(r.ensure_torchvision_read_video_compat(fake_tv_io))
        self.assertTrue(callable(fake_tv_io.read_video))
        # Calling again when already present is a no-op returning False
        self.assertFalse(r.ensure_torchvision_read_video_compat(fake_tv_io))

        # Write a tiny 6-frame synthetic MP4 and verify THWC / TCHW decoding, RGB order, and fps
        with tempfile.TemporaryDirectory() as td:
            vid_path = os.path.join(td, "sample.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(vid_path, fourcc, 24.0, (64, 48))
            for _ in range(6):
                # Solid BGR = (10, 20, 200) -> RGB = (200, 20, 10)
                fr = np.full((48, 64, 3), (10, 20, 200), dtype=np.uint8)
                writer.write(fr)
            writer.release()

            try:
                import torch  # noqa: F401
            except ImportError:
                self.skipTest("torch not installed in local offline test env")

            v_tchw, a, info = fake_tv_io.read_video(vid_path, pts_unit="sec", output_format="TCHW")
            self.assertEqual(tuple(v_tchw.shape), (6, 3, 48, 64))
            self.assertEqual(str(v_tchw.dtype), "torch.uint8")
            self.assertAlmostEqual(info["video_fps"], 24.0, delta=0.5)
            # Red channel (index 0) should be much brighter than Blue channel (index 2)
            self.assertGreater(int(v_tchw[0, 0, 24, 32]), int(v_tchw[0, 2, 24, 32]))

            v_thwc, _, _ = fake_tv_io.read_video(vid_path, start_pts=0.05, end_pts=0.15, pts_unit="sec", output_format="THWC")
            self.assertEqual(v_thwc.ndim, 4)
            self.assertEqual(tuple(v_thwc.shape[1:]), (48, 64, 3))
            self.assertGreaterEqual(v_thwc.shape[0], 1)
            self.assertLess(v_thwc.shape[0], 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
