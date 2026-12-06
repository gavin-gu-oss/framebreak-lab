import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np

from framebreak_lab.annotations import import_masks, read_mask
from framebreak_lab.artifacts import job_lock
from framebreak_lab.compositor import composite, render
from framebreak_lab.core import FORMATS, load_job, prepare
from framebreak_lab.delivery_review import sign_delivery
from framebreak_lab.environment import doctor
from framebreak_lab.handoff import Handoff, reassemble
from framebreak_lab.master import decode_bgr16
from framebreak_lab.matte_edits import MatteEdits, update_edits
from framebreak_lab.media import ffmpeg_executable
from framebreak_lab.review import Preview
from framebreak_lab.shot import design, job_masks, preflight
from framebreak_lab.tracking import PlanarLogo


def fixture(root, landscape=True, frames=6, audio=False):
    w, h = (160, 90) if landscape else (90, 160)
    mp4 = root / "source.mp4"
    folder = root / "alpha"
    folder.mkdir()
    rng = np.random.default_rng(812)
    pattern = rng.integers(50, 210, size=(38, 38), dtype=np.uint8)
    y, x = np.mgrid[:h, :w]
    gradient = np.float32((x / w * .65 + y / h * .2) * 65535)
    sample = np.stack((gradient, np.minimum(65535, gradient + 16), gradient), axis=2).astype("<u2")
    cmd = [ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt",
           "bgr48le", "-s", f"{w}x{h}", "-r", "12", "-i", "pipe:0"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"aevalsrc=0.2*sin(2*PI*1200*t)*between(t\\,0.10\\,0.15):sample_rate=48000:duration={frames/12}",
                "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac"]
    cmd += ["-c:v", "libx264", "-threads", "2", "-crf", "0", "-pix_fmt", "yuv444p10le",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", str(mp4)]
    data = []
    for i in range(frames):
        frame = sample.copy()
        left, top = w // 3 + i, min(33, h // 4) - i
        frame[top:top+38, left:left+38] = np.repeat(pattern[:, :, None], 3, axis=2).astype("uint16") * 257
        if audio and i == 1:
            mid_y, mid_x = h // 2, w // 2
            frame[mid_y-2:mid_y+3, mid_x-2:mid_x+3] = 61000
        alpha = np.zeros((h, w), np.uint16)
        alpha[max(0, top-17):top+39, left:left+40] = 50001
        alpha[top:top+38, left:left+38] = 65535
        assert cv2.imwrite(str(folder / f"{i:05d}.png"), alpha)
        data.append(frame.tobytes())
    subprocess.run(cmd, input=b"".join(data), check=True, capture_output=True)
    return mp4, folder


class ReviewTests(unittest.TestCase):
    def test_preflight_review_and_revision(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, alpha = fixture(root)
            job = prepare("work", source, "watch", "landscape-1080", "letterbox", jobs=root,
                          settings={"open_with_pop": True})
            import_masks(job, alpha, "procedural fixture")
            spec, local = load_job(job)
            _, masks = job_masks(job, spec)
            baseline = read_mask(masks[2], native=True)
            update_edits(job, {"op": "lock", "frame": 2})
            update_edits(job, {"op": "subtract", "frame": 2, "points": [[.45,.4]], "radius": .1})
            cut = MatteEdits(job, local, masks)
            self.assertTrue(np.array_equal(baseline, cut.alpha(2, native=True)))
            self.assertEqual("locked", cut.stops[0]["reason"])
            update_edits(job, {"op": "subtract", "frame": 3, "points": [[.45,.35]], "radius": .08, "reach": 2})
            propagated = MatteEdits(job, local, masks)
            self.assertIn(4, propagated.operations)
            self.assertEqual("locked", propagated.stops[-1]["reason"])
            cache = Preview(job)
            self.assertGreater(len(cache.frame(3, "preview", 320)[1]), 100)
            self.assertGreater(len(cache.frame(3, "before", 320)[1]), 100)
            pre = preflight(job, root / "storyboard.png", {"style": "phone"})
            first = render(job)
            self.assertEqual(pre["peak_frame"], first["shot_preflight"]["peak_frame"])
            self.assertEqual(first["output_sha256"], render(job, cache=False)["output_sha256"])
            sign_delivery(job, "pass", "QA", "synthetic footage and frame range")
            with patch("framebreak_lab.compositor.encoding_command",
                       return_value=[ffmpeg_executable(), "-hide_banner", "-no-such-option"]):
                with self.assertRaisesRegex(RuntimeError, "编码失败"):
                    render(job)
            self.assertEqual("approved", Preview(job).status()["delivery"])
            with job_lock(job):
                with self.assertRaisesRegex(RuntimeError, "正在"):
                    sign_delivery(job, "pass", "QA", "second concurrent writer")
            design(job, {"frame_keyframes": [{"frame": 0, "box": [.1,.1,.9,.9], "ease": "smoothstep"},
                                             {"frame": 5, "box": [0,0,1,1]}]})
            self.assertEqual("stale", Preview(job).status()["delivery"])
            with self.assertRaises(ValueError):
                sign_delivery(job, "pass", "QA", "old render")
            update_edits(job, {"op": "undo"})
            self.assertNotIn(3, MatteEdits(job, local, masks).operations)

    def test_planar_logo_occlusion_and_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, _ = fixture(root)
            patch = np.zeros((16, 26, 4), np.uint8)
            patch[2:-2, 2:-2] = (21, 160, 221, 255)
            cv2.imwrite(str(root / "mark.png"), patch)
            quad = [[.36,.29],[.50,.29],[.50,.58],[.36,.58]]
            later = [[x+.04,y-.05] for x,y in quad]
            (root / "logo-track.json").write_text(json.dumps({"tracks": [{
                "image":"mark.png", "start":0, "end":5, "quad":quad, "motion_blur":.4,
                "occluded":[[2,3]], "keyframes":[{"frame":4,"quad":later}]}]}))
            plan = PlanarLogo(root, source, 6)
            status = [item["status"] for item in plan.report[0]["frames"]]
            self.assertEqual(["keyframe", "tracked", "occluded", "occluded", "keyframe", "tracked"], status)
            self.assertEqual([], plan.patches(2, (160, 90)))
            self.assertEqual(1, len(plan.patches(4, (160, 90))))
            bg = np.zeros((90,160,3), np.uint8)
            blocking = np.full((90,160), 255, np.uint8)
            rendered = plan.apply(bg, bg, None, plan.patches(4, (160,90)), blocking)[0]
            self.assertEqual(0, np.count_nonzero(rendered))

    def test_linear_handoff_sub_8bit_equivalence(self):
        with tempfile.TemporaryDirectory() as temp:
            shape = (8, 32)
            root = Path(temp)
            handoff = Handoff(root, shape[::-1])
            base = np.repeat(np.broadcast_to(np.arange(32000, 32032, dtype="uint16"), shape)[:, :, None], 3, axis=2)
            alpha = np.full(shape, 32776, np.uint16)
            coverage = np.full(shape, 170, np.uint8)
            a, b, copied_base = handoff.layers()
            copied_base[:] = base
            image, _ = composite(base, alpha, coverage, 1., layers=(a, b))
            handoff.write(0, (a, b, base), alpha)
            handoff.finish({"output_probe":{"fps_rational":"24"}, "source_frames":1, "source_sha256":"a",
                            "input_revision":"b", "quality_audit":{}, "logo_review":{}, "matte_edits":{}})
            destination = root / "comparison.png"
            reassemble(root, 0, destination)
            actual = cv2.imread(str(destination), cv2.IMREAD_UNCHANGED)
            self.assertLessEqual(np.max(np.abs(actual.astype("int32") - image)), 2)
            self.assertGreater(len(np.unique(image)), 16)


class DeliveryTests(unittest.TestCase):
    def test_four_formats_master_and_audio(self):
        if not doctor()["encoders"]["prores_ks"]:
            self.skipTest("FFmpeg build omits prores_ks")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for fmt, size in FORMATS.items():
                with self.subTest(fmt=fmt):
                    here = root / fmt
                    here.mkdir()
                    source, alpha = fixture(here, landscape=size[0]>size[1], frames=3, audio=True)
                    job = prepare("work", source, "object", fmt, "letterbox", jobs=here)
                    import_masks(job, alpha, "procedural fixture")
                    out = render(job, master=True, assume_bt709=True)
                    self.assertEqual(out["precision"]["source_bits"], 10)
                    self.assertEqual(out["precision"]["matte_bits"], 16)
                    self.assertEqual(out["precision"]["processing_bits"], 16)
                    self.assertEqual(out["quality_audit"]["decoded_frames"], 3)
                    master = out["master"]["probe"]
                    self.assertEqual(tuple(master[key] for key in ("width","height")), size)
                    self.assertEqual(master["video_stream"]["pix_fmt"], "yuv422p10le")
                    self.assertEqual(master["video_stream"]["color_space"], "bt709")
                    self.assertEqual(master["video_stream"]["color_range"], "tv")
                    self.assertEqual(len(master["audio_tracks"]), 1)
                    for media in ("master.mov", "finished.mp4"):
                        measured = subprocess.run([ffmpeg_executable(), "-hide_banner", "-loglevel", "error",
                            "-i", str(job / media), "-map", "0:a:0", "-f", "s16le", "-acodec", "pcm_s16le",
                            "-ar", "48000", "-ac", "1", "pipe:1"], capture_output=True, check=True).stdout
                        samples = np.frombuffer(measured, dtype="<i2")
                        self.assertLess(abs(samples.size - 12000), 4000)
                        self.assertGreater(np.mean(np.abs(samples)), 100)
                        audible = np.flatnonzero(np.abs(samples) > 2000)
                        self.assertGreater(len(audible), 100)
                        self.assertAlmostEqual(float(np.median(audible)) / 48000, .125, delta=.02)
                    with decode_bgr16(job / "master.mov", master, {"matrix":"bt709", "range":"tv"}) as read:
                        images = [read() for _ in range(3)]
                        self.assertTrue(all(ok for ok, _ in images))
                        pixels = [image[size[1] // 2, size[0] // 2].mean() for _, image in images]
                        self.assertEqual(1, int(np.argmax(pixels)))
                        self.assertGreater(pixels[1], max(pixels[0], pixels[2]) + 10000)
                        self.assertFalse(read()[0])
