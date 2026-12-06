"""Checks that the upstream 4.19 ideas fit the four FrameBreak canvases."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from framebreak_lab.annotations import import_masks
from framebreak_lab.core import FORMATS, load_job, prepare
from framebreak_lab.outframe import repair_creates_pop_flicker
from framebreak_lab.quality import QualityAudit
from framebreak_lab.source_check import preflight_source, source_metrics
from framebreak_lab.shot import Shot, job_masks
from test_product_workflow import make_video


class CommercialAdoptionTests(unittest.TestCase):
    def test_source_flags_early_exit_in_both_orientations_and_skips_missing_depth(self):
        for fmt in FORMATS:
            with self.subTest(fmt=fmt):
                width, height = (120, 200) if "portrait" in fmt else (200, 120)
                border = np.zeros((height, width), np.uint8)
                border[:height//5] = 255
                rows = []
                for frame, t in enumerate((0., .5, 1., 1.5, 2., 2.5, 3., 3.5, 4.)):
                    alpha = np.zeros_like(border)
                    alpha[height//4:height//2, width//3:width//2] = 255
                    if frame >= 1:
                        alpha[:height//5, width//3:width//2] = 255
                    rows.append({"frame": frame, "t": t, "alpha": alpha, "border": border,
                                 "luma": np.full_like(border, 120)})
                report = source_metrics(rows, "watch", fps_sample=2)
                checks = {row["check"]: row for row in report["checks"]}
                self.assertEqual(report["verdict"], "REVIEW")
                self.assertEqual(checks["opening_inside_frame"]["level"], "review")
                self.assertEqual(checks["foreground_occlusion"]["level"], "unmeasured")

    def test_supplied_inverse_depth_flags_foreground_in_subject_gap(self):
        alpha = np.zeros((90, 160), "uint8")
        alpha[20:70, 40:56] = 255
        alpha[20:70, 78:94] = 255
        border = np.zeros_like(alpha)
        border[:12] = 255
        depth = np.full(alpha.shape, .2, "float32")
        depth[20:70, 60:73] = 2.
        rows = [{"frame": i, "t": i * .5, "alpha": alpha, "border": border,
                 "luma": np.full_like(alpha, 120), "depth": depth} for i in range(4)]
        report = source_metrics(rows, "watch")
        checks = {row["check"]: row for row in report["checks"]}
        self.assertEqual(checks["foreground_occlusion"]["level"], "review")
        self.assertGreater(checks["foreground_occlusion"]["value"], .07)

    def test_pinned_model_source_preflight_runs_without_mattes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / "source.mp4"
            make_video(video, np.full((90, 160, 3), 125, np.uint8), count=6)
            job = prepare("source01", video, "watch", "landscape-1080", "letterbox",
                          jobs=root / "jobs", use="commercial")

            def predict(image):
                mask = np.zeros(image.shape[:2], "float32")
                mask[image.shape[0]//3:image.shape[0]*2//3, image.shape[1]//3:image.shape[1]*2//3] = 1.
                return mask

            with patch("framebreak_lab.birefnet.predictor", return_value=(predict, "cpu")):
                result = preflight_source(job, max_side=480)
            self.assertEqual(result["model"], "ZhengPeng7/BiRefNet")
            self.assertEqual(result["depth"], "unmeasured")
            self.assertEqual(result["verdict"], "REVIEW")  # no break-out in the source
            self.assertFalse((job / "matting-report.json").exists())
            self.assertTrue((job / "source-preflight.json").exists())
            with self.assertRaisesRegex(ValueError, "使用权"):
                preflight_source(job, depth_dir=root)

    def test_propagated_edit_rolls_back_while_direct_edit_survives(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / "source.mp4"
            make_video(video, np.full((90, 160, 3), 125, np.uint8), count=3)
            job = prepare("guard01", video, "watch", "landscape-1080", "letterbox", jobs=root / "jobs")
            folder = root / "mattes"
            folder.mkdir()
            raw = np.zeros((90, 160), np.uint8)
            raw[0:48, 60:90] = 255
            for i in range(3):
                cv2.imwrite(str(folder / f"{i:05d}.png"), raw)
            import_masks(job, folder, "synthetic baseline")
            spec, _ = load_job(job)
            _, masks = job_masks(job, spec)
            shot = Shot(job, spec, masks, spec["source_probe"])
            candidate = raw.copy()
            candidate[:18] = 0

            class FakeEdits:
                operations = {1: [{"op": "subtract", "frame": 0}]}

                def alpha(self, index, *, native=False):
                    return candidate if index == 1 else raw

            shot.edits = FakeEdits()
            np.testing.assert_array_equal(shot.corrected_alpha(1), raw)
            self.assertIn(1, shot.repair_rollbacks)
            shot.edits.operations = {1: [{"op": "subtract", "frame": 1}]}
            np.testing.assert_array_equal(shot.corrected_alpha(1), candidate)

    def test_native_delivery_qc_catches_blink_and_glass_at_four_sizes(self):
        for fmt in FORMATS:
            with self.subTest(fmt=fmt):
                # Low-memory proxy of each aspect ratio; resampling only the
                # preview simulates the delivery/preview measurement split.
                width, height = (180, 320) if "portrait" in fmt else (320, 180)
                border = np.zeros((height, width), np.uint8)
                border[:height//4] = 255
                q = QualityAudit("watch")
                for index, area in enumerate((1, 1, 0, 1, 1, 0, 1, 1)):
                    alpha = np.zeros_like(border)
                    alpha[height//10:height//2, width//3:width//2] = 255
                    if not area:
                        alpha[:height//4] = 0
                    q.visible_frame(index, alpha, border, 1., {"removed_px": 0, "haze_reduced_px": 0}, 24)
                    q.delivery_frame(index, alpha, border, 1.)
                result = q._delivery_summary()
                self.assertEqual(result["pop_flicker_frames"], [2, 5])
                self.assertEqual(result["status"], "measured_pass")  # 2 allowed by upstream
                q.delivery_frame(8, np.full_like(border, 255), border, 1.,
                                 glass=np.full_like(border, 255), glass_opacity=.25)
                self.assertEqual(q.delivery_records[-1]["over_frame_ref_px"], 0)

    def test_propagation_guard_never_reverts_an_existing_blink(self):
        self.assertTrue(repair_creates_pop_flicker(700, 100, 700, 700))
        self.assertFalse(repair_creates_pop_flicker(100, 80, 700, 700))
        self.assertTrue(repair_creates_pop_flicker(100, 900, 100, 100))
        self.assertFalse(repair_creates_pop_flicker(700, 1000, 700, 700))


if __name__ == "__main__":
    unittest.main()
