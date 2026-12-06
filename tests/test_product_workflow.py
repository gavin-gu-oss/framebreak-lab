import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from framebreak_lab.annotations import import_masks, import_regions
from framebreak_lab.birefnet import create_sequence
from framebreak_lab.compositor import composite, render
from framebreak_lab.core import load_job, prepare
from framebreak_lab.products import BIREFNET_REPO, BIREFNET_REVISION, shot_settings, template, validate_matte_use
from framebreak_lab.subjects import select_subject
from framebreak_lab.timing import build_pop_schedule, measure_contacts


class ProductTests(unittest.TestCase):
    def test_watch_template_and_explicit_pop_interval(self):
        info = {"frames_reported": 40, "duration": 2, "fps": 20}
        settings = shot_settings("watch", template("watch"), info, None)
        self.assertIn("手腕", settings["block_a"])
        self.assertEqual(settings["pop_mode"], "frame-range")
        weights, _ = build_pop_schedule({"pop_mode": "frame-range", "start_frame": 4, "end_frame": 4},
                                        info, None, np.zeros(40, dtype=bool))
        np.testing.assert_array_equal(weights[3:6], [0, 1, 0])
        with self.assertRaises(ValueError):
            shot_settings("watch", {"start_frame": 10, "end_frame": 9}, info, None)

    def test_touch_uses_mask_overlap(self):
        border = np.zeros((90, 160), np.uint8)
        border[:, :20] = 255
        alpha = np.zeros_like(border)
        alpha[30:50, 55:75] = 255
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "0.png", Path(tmp) / "1.png"
            cv2.imwrite(str(first), alpha)
            alpha[30:50, 12:30] = 255
            cv2.imwrite(str(second), alpha)
            contact = measure_contacts(border, [first, second])
            weights, report = build_pop_schedule({"pop_mode": "border-touch"}, {"duration": 1, "fps": 24},
                                                None, contact)
        self.assertEqual(report["first_touch_frame"], 1)
        self.assertEqual(weights[1], 1.)

    def test_subject_selection_keeps_correct_item_and_hole(self):
        alpha = np.zeros((80, 100), np.float32)
        alpha[10:32, 9:34] = 1
        alpha[25:64, 62:90] = 1
        alpha[37:49, 68:76] = 0
        picked = select_subject(alpha, box=(.55, .20, .95, .90), point=(.82, .39))
        self.assertEqual(picked[15, 10], 0)
        self.assertEqual(picked[31, 82], 1)
        self.assertEqual(picked[42, 70], 0)
        with self.assertRaises(ValueError):
            select_subject(alpha, point=(.50, .50))

    def test_glass_over_new_frame_does_not_carry_source_background(self):
        frame = np.full((4, 8, 3), (22, 38, 240), np.uint8)
        mask = np.full((4, 8), 255, np.uint8)
        border = mask.copy()
        border[:, 4:] = 0
        glass = mask.copy()
        result, _ = composite(frame, mask, border, 1, glass=glass, glass_opacity=.25, glass_tint=(100, 120, 140))
        np.testing.assert_array_equal(result[1, 1], (25, 30, 35))
        np.testing.assert_array_equal(result[1, 5], frame[1, 5])

    def test_commercial_provenance_rejects_research_models_and_missing_rights(self):
        spec = {"use": "commercial"}
        for report in ({"model": "MatAnyone2"}, {"model": "external-alpha", "rights": " "},
                       {"model": BIREFNET_REPO, "license": "MIT", "revision": "main"}):
            with self.assertRaises(ValueError):
                validate_matte_use(spec, report)
        validate_matte_use(spec, {"model": BIREFNET_REPO, "revision": BIREFNET_REVISION, "license": "MIT"})
        validate_matte_use(spec, {"model": "external-alpha", "rights": "synthetic fixture"})


def make_video(out, frame, count=6):
    height, width = frame.shape[:2]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{width}x{height}", "-r", "12", "-i", "pipe:0", "-c:v", "libx264",
                    "-crf", "8", "-pix_fmt", "yuv420p", str(out)], input=frame.tobytes() * count, check=True)


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required for video workflow")
class ProductVideoTests(unittest.TestCase):
    def test_birefnet_backend_with_deterministic_predictions_tracks_selected_subject(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            video = folder / "input.mp4"
            make_video(video, np.zeros((72, 128, 3), np.uint8), 3)
            spec = {"source_probe": {"width": 128, "height": 72, "frames_reported": 3},
                    "source_sha256": "fixture", "shot": {"subject_point": [.22, .3]}}

            def predict(frame):
                mask = np.zeros(frame.shape[:2], np.float32)
                mask[15:35, 18:37] = 1
                mask[18:42, 82:111] = 1
                return mask

            stage = folder / "stage"
            stage.mkdir()
            report = create_sequence(stage, spec, video, predict)
            self.assertEqual(report["frames"], 3)
            self.assertEqual(report["subject_missing_frames"], [])
            mask = cv2.imread(str(stage / "mattes" / "00002.png"), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(mask[22, 27], 255)
            self.assertEqual(mask[24, 90], 0)

    def test_commercial_input_glass_protection_and_decoded_quality(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            video = folder / "source.mp4"
            image = np.full((180, 320, 3), (38, 72, 190), np.uint8)
            image[75:105, 105:150] = (242, 242, 242)
            make_video(video, image)
            plate = folder / "plate.mp4"
            make_video(plate, np.full((1080, 1920, 3), (200, 28, 22), np.uint8))
            original = prepare("CASE-01", video, "watch", "landscape-1080", "letterbox", jobs=folder / "jobs",
                               use="commercial", settings={"start_frame": 1, "end_frame": 4,
                                                           "protect_boxes": [[.35, .43, .44, .55]]})
            matte = np.zeros(image.shape[:2], np.uint16)
            matte[:100, :245] = 65535
            directory = folder / "alpha"
            directory.mkdir()
            for i in range(6):
                cv2.imwrite(str(directory / f"{i:05d}.png"), matte)
            with self.assertRaises(ValueError):
                import_masks(original, directory, "generated fixture")
            import_masks(original, directory, "generated fixture", rights="self-created synthetic alpha")
            glasses = np.zeros_like(matte, dtype=np.uint8)
            glasses[:18, :100] = 255
            glass = folder / "glass.png"
            cv2.imwrite(str(glass), glasses)
            import_regions(original, "glass", glass)
            region = folder / "region.png"
            cv2.imwrite(str(region), glasses)
            import_regions(original, "details", region)
            # The same annotated region cannot also be a hole; ensure the check is wired to the report.
            import_regions(original, "holes", region)
            report = render(original, crf=15, base_plate=plate)
            self.assertTrue(report["mechanical_pass"])
            self.assertEqual(report["pop_mode"], "frame-range")
            self.assertEqual(report["region_masks"], ["details", "glass", "holes"])
            self.assertEqual(report["quality_audit"]["decoded_frames"], 6)
            self.assertEqual(report["quality_audit"]["metrics"]["fine_parts"]["mean_error"], 0)
            self.assertEqual(report["quality_audit"]["metrics"]["holes"]["mean_error"], 1)
            self.assertEqual(report["quality_audit"]["metrics"]["logo"]["frames"], 6)
            cap = cv2.VideoCapture(str(original / "finished.mp4"))
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 2)
                ok, decoded = cap.read()
                self.assertTrue(ok)
                self.assertGreater(min(decoded[520, 760]), 220)
                self.assertLess(max(decoded[50, 300]), 60)
                self.assertGreater(decoded[160, 700, 0], 170)
            finally:
                cap.release()
            previous = (original / "render-report.json").read_bytes()
            with self.assertRaises(ValueError):
                render(original, base_plate=video)
            self.assertEqual((original / "render-report.json").read_bytes(), previous)
            spec, _ = load_job(original)
            self.assertEqual(spec["use"], "commercial")


if __name__ == "__main__":
    unittest.main()
