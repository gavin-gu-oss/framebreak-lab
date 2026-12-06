"""Regression fixtures for the visible pop rather than the raw matte."""
import unittest
import tempfile
from pathlib import Path

import cv2
import numpy as np

from framebreak_lab.annotations import import_masks
from framebreak_lab.compositor import composite, render
from framebreak_lab.core import prepare
from framebreak_lab.outframe import border_median, visible_gate
from framebreak_lab.quality import QualityAudit
from framebreak_lab.shot import design, preflight
from test_product_workflow import make_video


class VisiblePopTests(unittest.TestCase):
    def setUp(self):
        self.border = np.zeros((160, 160), np.uint8)
        self.border[:40] = 255

    def test_detached_border_blob_does_not_pull_pop_forward(self):
        alpha = np.zeros((160, 160), np.uint8)
        alpha[10:28, 60:90] = 255  # isolated piece over the top bar
        gate, stats = visible_gate(alpha, self.border, haze=False)
        self.assertEqual(gate[15, 70], 0)
        self.assertGreater(stats["removed_px"], 0)
        alpha[25:120, 60:90] = 255  # joined to an opaque subject inside the window
        gate, _ = visible_gate(alpha, self.border, haze=False)
        self.assertEqual(gate[15, 70], 1)
        self.assertEqual(gate[60, 70], 1)

    def test_haze_fades_far_from_opaque_core_and_preserves_window(self):
        alpha = np.zeros((160, 160), np.uint16)
        alpha[20:120, 45:100] = 65535
        alpha[1:18, 1:16] = 22000
        gate, stats = visible_gate(alpha, self.border, anchor=False)
        self.assertLess(gate[5, 5], 1)
        self.assertEqual(gate[80, 60], 1)
        self.assertGreater(stats["haze_reduced_px"], 0)

    def test_median_changes_only_border_preserves_16_bit(self):
        prev = np.zeros((160, 160), np.uint16)
        cur = prev.copy()
        nxt = prev.copy()
        cur[10, 40] = 60000
        cur[70, 40] = 12345
        out = border_median(prev, cur, nxt, self.border)
        self.assertEqual(out[10, 40], 0)
        self.assertEqual(out[70, 40], 12345)
        self.assertEqual(out.dtype, np.uint16)

    def test_glass_tint_cannot_bypass_gate_and_disabled_gate_matches_baseline(self):
        source = np.full((24, 24, 3), 180, np.uint8)
        alpha = np.full((24, 24), 255, np.uint8)
        border = np.full((24, 24), 255, np.uint8)
        glass = np.full((24, 24), 255, np.uint8)
        base, _ = composite(source, alpha, border, 1, glass=glass)
        unchanged, _ = composite(source, alpha, border, 1, glass=glass,
                                 outframe_gate=np.ones(alpha.shape, np.float32))
        np.testing.assert_array_equal(base, unchanged)
        removed, overlap = composite(source, alpha, border, 1, glass=glass,
                                     outframe_gate=np.zeros(alpha.shape, np.float32))
        self.assertFalse(np.any(removed))
        self.assertEqual(overlap, 0)

    def test_flicker_and_worst_second_only_on_visible_pop(self):
        q = QualityAudit("general")
        for index, area in enumerate((700, 700, 40, 700, 700, 700)):
            a = np.zeros((160, 160), np.uint8)
            a[1:31, 1:25 if area > 100 else 2] = 255
            q.visible_frame(index, a, self.border, 1 if index else 0, {"removed_px": 0, "haze_reduced_px": 0}, 3)
        report = q._visible_summary(6, 3)
        self.assertEqual([item["frame"] for item in report["pop_flicker"]], [2])
        self.assertEqual(report["pop_flicker"][0]["kind"], "dip")
        self.assertIn(2, report["visible_flagged_frames"])
        self.assertEqual(report["worst_second"]["flagged_frames"], 1)

    def test_preflight_render_and_qc_agree_on_detached_piece(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.mp4"
            make_video(source, np.full((90, 160, 3), 140, np.uint8), count=5)
            job = prepare("ANCHOR-01", source, "product", "landscape-1080", "letterbox",
                          jobs=root / "jobs", settings={"pop_mode": "border-touch"})
            matte = root / "alpha"
            matte.mkdir()
            for i in range(5):
                a = np.zeros((90, 160), np.uint8)
                a[1:10, 48:108] = 255  # raw border contact from frame 0
                a[40:70, 48:108] = 255  # separate inside-window body; avoids bottom bar
                if i >= 2:
                    a[10:41, 48:108] = 255  # connects at frame 2
                cv2.imwrite(str(matte / f"{i:05d}.png"), a)
            import_masks(job, matte, "synthetic connected-component regression")
            plan = preflight(job)
            result = render(job)
            self.assertEqual(plan["first_touch_frame"], 2)
            self.assertEqual(result["contact_guard"]["first_touch_frame"], 2)
            self.assertEqual(result["shot_preflight"]["peak_frame"], plan["peak_frame"])
            self.assertEqual(result["quality_audit"]["viewer_visible"]["frames"][0]["overlap_ref_px"], 0)
            self.assertGreater(result["quality_audit"]["viewer_visible"]["frames"][2]["overlap_ref_px"], 0)
            design(job, {"border_temporal_median": True})
            self.assertEqual(preflight(job)["first_touch_frame"], 2)
            self.assertEqual(render(job)["contact_guard"]["first_touch_frame"], 2)
            design(job, {"outframe_anchor": False, "outframe_haze": False})
            self.assertEqual(preflight(job)["first_touch_frame"], 0)


if __name__ == "__main__":
    unittest.main()
