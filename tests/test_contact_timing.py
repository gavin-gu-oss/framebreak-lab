import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from framebreak_lab.annotations import import_masks
from framebreak_lab.compositor import render
from framebreak_lab.core import prepare
from framebreak_lab.timing import build_pop_schedule
from test_product_workflow import make_video


class ContactGuardTests(unittest.TestCase):
    def test_timed_pop_is_opaque_from_initial_contact_despite_late_trigger(self):
        touch = np.zeros(48, dtype=bool)
        touch[10:35] = True
        weights, report = build_pop_schedule({}, {"fps": 24, "duration": 2}, .7, touch)
        np.testing.assert_array_equal(weights[touch], 1.)
        self.assertLess(weights[9], 1.)
        self.assertGreater(weights[9], 0.)
        self.assertGreater(report["ghost_frames_before"], 0)
        self.assertEqual(report["ghost_frames_after"], 0)

    def test_frame_range_holds_through_contact_but_leaves_unselected_contact_behind(self):
        touch = np.zeros(36, dtype=bool)
        touch[0:4] = touch[12:24] = True
        weights, report = build_pop_schedule({"pop_mode": "frame-range", "start_frame": 15, "end_frame": 18},
                                             {"fps": 24, "duration": 1.5}, None, touch)
        np.testing.assert_array_equal(weights[:4], 0.)
        np.testing.assert_array_equal(weights[12:24], 1.)
        self.assertGreater(weights[24], 0.)
        self.assertLess(weights[24], 1.)
        self.assertEqual(report["ghost_frames_after"], 0)

    def test_first_frame_touch_is_visible_without_half_opacity(self):
        weights, report = build_pop_schedule({"pop_mode": "border-touch"}, {"fps": 24, "duration": 1},
                                             None, np.ones(24, dtype=bool))
        self.assertEqual(report["first_touch_frame"], 0)
        self.assertEqual(report["ghost_frames_after"], 0)
        np.testing.assert_array_equal(weights, 1.)

    def test_no_contact_keeps_the_requested_timing(self):
        frames = np.arange(24)
        weights, report = build_pop_schedule({}, {"fps": 24, "duration": 1}, .25, np.zeros(24, dtype=bool))
        np.testing.assert_array_equal(weights, np.clip((frames / 24 - .25) / .18, 0, 1))
        self.assertIsNone(report["first_touch_frame"])
        self.assertEqual(report["adjusted_contact_frames"], [])


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required for video workflow")
class ContactGuardVideoTests(unittest.TestCase):
    def test_actual_render_shows_opaque_subject_on_the_frame_at_first_contact(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            video = folder / "input.mp4"
            frame = np.full((180, 320, 3), (50, 130, 200), np.uint8)
            make_video(video, frame, count=8)
            job = prepare("CONTACT-01", video, "product", "landscape-1080", "letterbox", pop_at=.25,
                          jobs=folder / "jobs")
            masks = folder / "masks"
            masks.mkdir()
            for i in range(8):
                alpha = np.zeros(frame.shape[:2], np.uint8)
                alpha[0 if i >= 2 else 70:100, 130:210] = 255
                cv2.imwrite(str(masks / f"{i:05d}.png"), alpha)
            import_masks(job, masks, "synthetic contact fixture")
            report = render(job, crf=18)
            guard = report["contact_guard"]
            self.assertEqual(guard["first_touch_frame"], 2)
            self.assertGreater(guard["ghost_frames_before"], 0)
            self.assertEqual(guard["ghost_frames_after"], 0)
            self.assertEqual(report["pop_frame_ranges"], [[2, 7]])
            cap = cv2.VideoCapture(str(job / "finished.mp4"))
            try:
                for expected in (0, 0, 130):
                    ok, decoded = cap.read()
                    self.assertTrue(ok)
                    self.assertLess(abs(int(decoded[30, 960, 1]) - expected), 10)
            finally:
                cap.release()
