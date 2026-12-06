import json
import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from framebreak_lab.annotations import import_masks
from framebreak_lab.compositor import render
from framebreak_lab.core import FORMATS, inspect, prepare
from framebreak_lab.logo import LogoAudit, load_fixes, sign_logo
from framebreak_lab.media import decode_bgr8
from framebreak_lab.products import pixel_box
from test_product_workflow import make_video


class LogoChecks(unittest.TestCase):
    def test_four_delivery_canvases_use_normalized_coordinates(self):
        for width, height in FORMATS.values():
            self.assertEqual(pixel_box([.25, .25, .75, .75], width, height),
                             (width // 4, height // 4, width * 3 // 4, height * 3 // 4))

    def test_hidden_logo_is_not_compared_and_wrong_visible_mark_is_flagged(self):
        with tempfile.TemporaryDirectory() as folder:
            audit = LogoAudit(Path(folder) / "logo-review", "flagged")
            mask = np.zeros((16, 16), np.uint8)
            mask[4:8, 4:8] = 255
            original = np.full((16, 16, 3), 212, np.uint8)
            wrong = np.zeros_like(original)
            closed = np.zeros_like(mask, dtype=bool)
            open_window = np.ones_like(mask, dtype=bool)
            audit.capture(0, original, wrong, mask, closed, mask, None, 0., False)
            audit.capture(1, original, wrong, mask, open_window, mask, None, 0., False)
            self.assertIsNone(audit.scan(0, wrong))
            self.assertGreater(audit.scan(1, wrong), 12.)
            report = audit.summary(None)
            self.assertEqual(report["not_visible_frames"], [0])
            self.assertEqual(report["flagged_frames"], [1])
            self.assertEqual(report["frames"][1]["codec_mae"], 0.)
            self.assertTrue((Path(folder) / report["frames"][1]["review_image"]).is_file())

    def test_wrong_canvas_cannot_reuse_logo_fix_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fixes.json"
            path.write_text(json.dumps({"canvas": [1080, 1920], "fixes": []}))
            with self.assertRaisesRegex(ValueError, "canvas"):
                load_fixes(path, {"id": "DEMO", "canvas": [3840, 2160], "source_sha256": "fixture"}, 4)


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required for video workflow")
class LogoRenderTests(unittest.TestCase):
    def test_exact_frame_repair_and_human_signoff_for_both_4k_orientations(self):
        for fmt, shape in (("portrait-4k", (320, 180)), ("landscape-4k", (180, 320))):
            with self.subTest(fmt=fmt), tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                video = folder / "source.mp4"
                make_video(video, np.full((*shape, 3), (125, 125, 125), np.uint8), 3)
                job = prepare("LOGO-01", video, "watch", fmt, "letterbox", jobs=folder / "jobs")
                masks = folder / "mattes"
                masks.mkdir()
                for index in range(3):
                    cv2.imwrite(str(masks / f"{index:05d}.png"), np.full(shape, 255, np.uint8))
                import_masks(job, masks, "synthetic fixture")
                patch = np.empty((18, 28, 3), np.uint8)
                patch[:] = (42, 219, 50)
                cv2.imwrite(str(job / "mark.png"), patch)
                box = [.4, .4, .6, .6]
                fixes = {"canvas": list(FORMATS[fmt]), "fixes": [
                    {"frame": 0, "box": box}, {"frame": 1, "box": box, "image": "mark.png"},
                ]}
                (job / "logo-fixes.json").write_text(json.dumps(fixes))
                report = render(job, logo_review="all")
                self.assertEqual(report["resolution"]["source"], list(reversed(shape)))
                self.assertEqual(report["resolution"]["matte"], list(reversed(shape)))
                self.assertEqual(report["resolution"]["delivery"], list(FORMATS[fmt]))
                review = report["logo_review"]
                self.assertEqual(review["compared_frames"], 2)
                self.assertEqual(review["flagged_frames"], [])
                self.assertEqual([x["frame"] for x in review["frames"]], [0, 1])
                self.assertTrue(all((job / x["review_image"]).is_file() for x in review["frames"]))
                with decode_bgr8(job / "finished.mp4", *FORMATS[fmt]) as read:
                    for expected in (125, 219, 125):
                        ok, frame = read()
                        self.assertTrue(ok)
                        self.assertLess(abs(int(frame[frame.shape[0] // 2, frame.shape[1] // 2, 1]) - expected), 10)
                approval = sign_logo(job, "pass", "Fixture reviewer", "Verified synthetic frames")
                self.assertEqual(approval["canvas"], list(FORMATS[fmt]))
                self.assertEqual(inspect(job)["logo_review"]["status"], "approved")
                with (job / "finished.mp4").open("ab") as handle:
                    handle.write(b"mutated")
                self.assertEqual(inspect(job)["logo_review"]["status"], "stale")
                render(job, logo_review="none")
                self.assertFalse((job / "logo-approval.json").exists())
                self.assertFalse((job / "logo-review").exists())
                self.assertEqual(inspect(job)["logo_review"]["status"], "pending")
