#!/usr/bin/env python3
"""
Offline (CPU, no torch) regression tests for Plan B v4.4 — one test per audit finding where it can be reproduced
without a GPU, plus the v4.3 matte / pop-out behaviour. FFmpeg-based tests skip when ffmpeg is not installed.
Run: python -m unittest -v tests/test_plan_b_v41.py tests/test_plan_b_v44.py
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


def make_clip(path, seconds=1.0, fps=24, w=W, h=H, audio=None):
    """Tiny test clip. audio: None | (seconds, amplitude)."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={w}x{h}:r={fps}:d={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"aevalsrc={audio[1]}*sin(2*PI*300*t):s=48000:d={audio[0]}"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac"]
    subprocess.run(cmd + [path], check=True)
    return path


def legacy_v42_pop(z_cat, z_frame):
    n = len(z_cat)
    zs = np.convolve(np.pad(z_cat, (3, 3), mode="edge"), np.ones(7) / 7.0, mode="valid")
    pop = np.clip((zs - (z_frame - 0.035)) / 0.07, 0.0, 1.0)
    locked = False
    for i in range(n):
        if pop[i] >= 0.85:
            locked = True
        if locked and i >= int(n * 0.35):
            pop[i] = 1.0
    return pop


def crossings(pop, thr=0.5):
    s = (np.asarray(pop) > thr).astype(int)
    return int(np.sum(s[1:] != s[:-1]))


GOOD_PROBE = {"format": {"duration": "10.00"},
              "streams": [{"codec_type": "video", "width": 1080, "height": 1920, "r_frame_rate": "24/1",
                           "avg_frame_rate": "24/1", "pix_fmt": "yuv420p"},
                          {"codec_type": "audio", "sample_rate": "48000", "channels": 2}]}


# ---------------------------------------------------------------------------------------------------------
# 1. Source preflight
# ---------------------------------------------------------------------------------------------------------
class TestPreflight(unittest.TestCase):
    def test_notes_do_not_set_duration_and_tech_conflict_is_reported(self):
        with tempfile.TemporaryDirectory() as td:
            ep_dir = os.path.join(td, "3D-03-测试")
            os.makedirs(ep_dir)
            open(os.path.join(ep_dir, "3D-03-初版成片.mp4"), "wb").close()
            with open(os.path.join(ep_dir, "制作说明.md"), "w", encoding="utf-8") as f:
                f.write("手法 F1 手机圆角框；参考 20 秒 版本")
            spec = r.resolve_episode_spec("3D-03", ep_dir)
            self.assertIsNone(spec["expected_duration_sec"])          # filled from the real clip at preflight
            self.assertEqual(spec["tech"], "A")                       # preset, not the notes
            self.assertTrue(any("notes_tech_conflict" in w for w in spec["warnings"]))

    def test_config_vs_source_conflicts(self):
        probe = {"has_video": True, "width": 1080, "height": 1920, "fps": 24.0, "r_fps": 24.0, "frames": 240,
                 "has_audio": True, "rotation": 0}
        errs, _ = r.check_source_against_config(probe, {"expected_duration_sec": 20.0})
        self.assertTrue(any("config_duration_conflict" in e for e in errs))
        errs, _ = r.check_source_against_config(probe, {"expected_duration_sec": 10.0, "expected_fps": 24})
        self.assertEqual(errs, [])
        errs, _ = r.check_source_against_config({**probe, "width": 1920, "height": 1080}, {})
        self.assertTrue(any("not_portrait" in e for e in errs))

    def test_source_revision_from_config(self):
        with tempfile.TemporaryDirectory() as td:
            for fn in ["3D-03-初版成片.mp4", "3D-03-初版成片-R2.mp4", "3D-03-初版成片-R5.mp4"]:
                open(os.path.join(td, fn), "wb").close()
            p, reason, _ = r.resolve_source_video("3D-03", td, {"source_revision": "R2"})
            self.assertTrue(p.endswith("-R2.mp4"))
            self.assertIn("R2", reason)
            with self.assertRaises(FileNotFoundError):
                r.resolve_source_video("3D-03", td, {"source_revision": "R9"})

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg not installed")
    def test_preflight_reads_real_clip(self):
        with tempfile.TemporaryDirectory() as td:
            ep_dir = os.path.join(td, "3D-07-测试")
            os.makedirs(ep_dir)
            make_clip(os.path.join(ep_dir, "3D-07-初版成片.mp4"), seconds=2.0, w=540, h=960)
            specs, fails = r.preflight_episodes(td, ["3D-07"])
            self.assertEqual(fails, {})
            self.assertEqual(specs[0]["probe"]["frames"], 48)
            self.assertAlmostEqual(specs[0]["expected_duration_sec"], 2.0, places=2)
            self.assertFalse(specs[0]["probe"]["has_audio"])
            with open(os.path.join(ep_dir, "planb_config.json"), "w") as f:
                json.dump({"expected_duration_sec": 20.0}, f)
            specs, fails = r.preflight_episodes(td, ["3D-07"])
            self.assertIn("config_duration_conflict", fails["3D-07"])


# ---------------------------------------------------------------------------------------------------------
# 2. QC: frame count and real pop-out
# ---------------------------------------------------------------------------------------------------------
class TestQC(unittest.TestCase):
    def test_short_video_stream_fails(self):
        rep = r.evaluate_qc_metrics(GOOD_PROBE, -2.0, 10.0, 24.0, expected_frames=240, video_frames=228)
        self.assertIn("video_frame_count_mismatch", " ".join(rep["failures"]))
        probe_95 = {**GOOD_PROBE, "format": {"duration": "9.50"}}
        rep = r.evaluate_qc_metrics(probe_95, -2.0, 10.0, 24.0)
        self.assertIn("wrong_duration", " ".join(rep["failures"]))

    def test_zero_or_brief_pop_out_fails_and_real_pop_passes(self):
        none = r.summarize_pop_visibility([0] * 240, 24.0)
        rep = r.evaluate_qc_metrics(GOOD_PROBE, -2.0, 10.0, 24.0, tech="A", pop_visibility=none)
        self.assertIn("no_real_pop_out", " ".join(rep["failures"]))
        brief = r.summarize_pop_visibility([0] * 230 + [9000] * 5 + [0] * 5, 24.0)
        rep = r.evaluate_qc_metrics(GOOD_PROBE, -2.0, 10.0, 24.0, tech="A", pop_visibility=brief)
        self.assertIn("pop_out_too_brief", " ".join(rep["failures"]))
        real = r.summarize_pop_visibility([0] * 120 + [12000] * 120, 24.0)
        rep = r.evaluate_qc_metrics(GOOD_PROBE, -2.0, 10.0, 24.0, tech="A", pop_visibility=real,
                                    expected_frames=240, video_frames=240, pop_transitions=1)
        self.assertTrue(rep["passed"], rep["failures"])

    def test_pop_flicker_fails(self):
        rep = r.evaluate_qc_metrics(GOOD_PROBE, -2.0, 10.0, 24.0, pop_transitions=5)
        self.assertIn("pop_flicker", " ".join(rep["failures"]))

    def test_true_peak_parser_handles_silence(self):
        self.assertEqual(r.parse_ebur128_true_peak("True peak:\n    Peak:       -inf dBFS"), float("-inf"))
        self.assertEqual(r.parse_ebur128_true_peak("True peak:\n    Peak:       -1.5 dBFS"), -1.5)

    def test_qc_grid_name_matches_sampling(self):
        self.assertEqual(r.qc_grid_fps(10.0), 2.0)
        self.assertEqual(r.qc_grid_fps(20.0), 1.0)
        self.assertTrue(r.deliverable_paths("/x", "3D-02", 20.0)["grid"].endswith("质检拼图-1fps.jpg"))


# ---------------------------------------------------------------------------------------------------------
# 3. Audio
# ---------------------------------------------------------------------------------------------------------
@unittest.skipUnless(HAS_FFMPEG, "ffmpeg not installed")
class TestAudioGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.mkdtemp()
        cls.silent = make_clip(os.path.join(cls.td, "silent.mp4"), 4.0, w=64, h=112)
        cls.short_audio = make_clip(os.path.join(cls.td, "short.mp4"), 4.0, w=64, h=112, audio=(1.5, 0.99))
        cls.loud = make_clip(os.path.join(cls.td, "loud.mp4"), 4.0, w=64, h=112, audio=(4.0, 0.99))
        cls.bgm = os.path.join(cls.td, "bgm.mp3")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "aevalsrc=0.99*sin(2*PI*500*t):s=44100:d=1.2",
                        "-ac", "1", cls.bgm], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.td, ignore_errors=True)

    def _render(self, src, has_audio, bgm, dur=4.0):
        ins, flt, mp = r.build_audio_args(src, has_audio, bgm, dur)
        out = os.path.join(self.td, "o.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=gray:s=64x112:r=24:d={dur}"]
                       + ins + flt + mp + ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                                           "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", out], check=True)
        p = r.probe_video(out)
        ad = float(json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                                                       "stream=duration", "-of", "json", out]))["streams"][0]["duration"])
        e = subprocess.run(["ffmpeg", "-i", out, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
        return p, ad, r.parse_ebur128_true_peak(e.stderr)

    def test_every_path_gives_full_length_stereo_48k_under_true_peak(self):
        for name, src, has, bgm in [("bgm only", self.silent, False, self.bgm), ("short source", self.short_audio, True, None),
                                    ("nothing", self.silent, False, None), ("loud both", self.loud, True, self.bgm)]:
            p, adur, tp = self._render(src, has, bgm)
            self.assertEqual(p["frames"], 96, name)                       # video never cut by audio
            self.assertAlmostEqual(adur, 4.0, delta=0.05, msg=name)
            self.assertEqual((p["audio_sample_rate"], p["audio_channels"]), (48000, 2), name)
            self.assertLessEqual(tp, -1.0, name)                          # measured AFTER AAC encode


# ---------------------------------------------------------------------------------------------------------
# 5. Matte integrity
# ---------------------------------------------------------------------------------------------------------
class TestMatteIntegrity(unittest.TestCase):
    def _write(self, d, idxs, value=100):
        os.makedirs(d, exist_ok=True)
        for k in idxs:
            cv2.imwrite(os.path.join(d, f"{k:05d}.png"), np.full((H, W), value, np.uint8))

    def test_gap_in_numbering_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            self._write(td, [0, 1, 2, 4, 5])                    # count 5 == n, but frame 3 missing
            with self.assertRaises(ValueError):
                r.load_png_matte(td, 5)

    def test_corrupt_png_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            self._write(td, range(4))
            with open(os.path.join(td, "00002.png"), "wb") as f:
                f.write(b"not a png")
            with self.assertRaises(ValueError):
                r.load_png_matte(td, 4)

    def test_good_sequence_loads_once_and_aligns(self):
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(td, exist_ok=True)
            for k in range(3):
                cv2.imwrite(os.path.join(td, f"{k:05d}.png"), np.full((H, 1088), k * 50, np.uint8))
            m = r.load_png_matte(td, 3)
            self.assertEqual(m.frames.shape, (3, H, W))
            self.assertEqual([int(m.frames[k, 10, 10]) for k in range(3)], [0, 50, 100])
            self.assertTrue(m.info["aligned_via_resize"])

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg not installed")
    def test_mp4_fallback_count_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = make_clip(os.path.join(td, "pha.mp4"), 0.5, w=W, h=H)
            with self.assertRaises(ValueError):
                r.load_mp4_matte(p, 13)
            self.assertEqual(len(r.load_mp4_matte(p, 12)), 12)


# ---------------------------------------------------------------------------------------------------------
# 6. Frame overlays: drawing == compositing
# ---------------------------------------------------------------------------------------------------------
class TestOverlays(unittest.TestCase):
    scene = np.full((H, W, 3), 128, np.uint8)
    zero = np.zeros((H, W), np.float32)

    def _comp(self, tech, alpha=None, pop=1.0):
        return r.composite_depth_3d(self.scene, self.zero if alpha is None else alpha, None, tech, 0.5,
                                    obj_pop_weight=pop)[0]

    def test_a_edges_stay_sharp(self):
        out = self._comp("A")
        self.assertEqual(int(out[418, 500, 0]), 0)
        self.assertEqual(int(out[419, 500, 0]), 128)

    def test_f2_brackets_survive(self):
        self.assertEqual(int(self._comp("F2")[212, 150, 0]), 255)
        self.assertEqual(int(self._comp("F2")[100, 500, 0]), int(round(128 * 0.85)))   # 15% dim outside
        self.assertEqual(int(self._comp("F2")[900, 500, 0]), 128)                       # window untouched

    def test_f1_corners_are_antialiased(self):
        fa = r.build_static_overlay("F1")["Fa"]
        corner = fa[152:240, 92:170]                                    # along the rounded arc
        self.assertTrue(np.any((corner > 0.05) & (corner < 0.95)))

    def test_popped_subject_covers_bracket(self):
        alpha = self.zero.copy()
        alpha[150:260, 100:220] = 1.0
        scene = self.scene.copy()
        scene[150:260, 100:220] = (40, 140, 240)
        out = r.composite_depth_3d(scene, alpha, None, "F2", 0.5, obj_pop_weight=1.0)[0]
        np.testing.assert_allclose(out[212, 150].astype(float), (40, 140, 240), atol=3)

    def test_shadow_never_darkens_the_open_window(self):
        alpha = self.zero.copy()
        alpha[300:1400, 300:800] = 1.0
        for tech in ("A", "F1", "F2"):
            out = self._comp(tech, alpha)
            np.testing.assert_array_equal(out[900:1000, 820:900], self.scene[900:1000, 820:900])


# ---------------------------------------------------------------------------------------------------------
# 7. Pop-out timing
# ---------------------------------------------------------------------------------------------------------
class TestPopSchedule(unittest.TestCase):
    @staticmethod
    def walk(n=240, seed=1, amp=0.04, cycles=9, noise=0.015):
        rng = np.random.default_rng(seed)
        t = np.linspace(0, 1, n)
        return (0.40 + 0.28 * np.clip(t / 0.75, 0, 1) + amp * np.sin(t * 2 * np.pi * cycles) + rng.normal(0, noise, n)).astype(np.float32)

    def test_v44_pops_once_where_v42_flickers(self):
        old_bad = new_bad = total = 0
        for amp in (0.03, 0.04, 0.05):
            for cycles in (5, 9, 14):
                for seed in range(10):
                    z = self.walk(seed=seed, amp=amp, cycles=cycles)
                    total += 1
                    old_bad += crossings(legacy_v42_pop(z, 0.55)) >= 3
                    pop, _, info = r.build_pop_schedule(z, 24.0, 0.55, 0.5, True)
                    self.assertLessEqual(info["pop_transitions"], 1)
                    self.assertTrue(np.all(np.diff(pop) >= -1e-6))
                    new_bad += crossings(pop) > 1
        self.assertGreaterEqual(old_bad, total // 4)
        self.assertEqual(new_bad, 0)

    def test_stays_out_by_default_but_can_retreat_when_configured(self):
        z = np.r_[np.full(30, 0.40), np.full(60, 0.70), np.full(90, 0.40)].astype(np.float32)
        pop, _, info = r.build_pop_schedule(z, 24.0, 0.55, 0.5, False)
        self.assertEqual(float(pop[-1]), 1.0)
        self.assertEqual(info["pop_transitions"], 1)
        pop, _, info = r.build_pop_schedule(z, 24.0, 0.55, 0.5, False, allow_retreat=True)
        self.assertEqual(float(pop[-1]), 0.0)
        self.assertEqual(info["pop_transitions"], 2)

    def test_all_trigger_candidates_reported(self):
        z = self.walk()
        z90 = z + 0.05                                            # head / paws ahead of the body
        overlap = np.r_[np.zeros(80), np.full(160, 5000)].astype(int)
        _, _, info = r.build_pop_schedule(z, 24.0, 0.55, 0.5, True, z_p90=z90, overlap_px=overlap, trigger="p90")
        c = info["candidates_start_sec"]
        self.assertEqual(set(c), {"median", "p90", "border_touch"})
        self.assertLess(c["p90"], c["median"])
        self.assertEqual(info["pop_mode"], "p90")
        self.assertAlmostEqual(c["border_touch"], (80 - round(r.POP_RAMP_SEC * 24)) / 24.0, places=2)

    def test_manual_pop_t_needs_no_depth(self):
        overlap = np.zeros(240, dtype=int)
        pop, _, info = r.build_pop_schedule(None, 24.0, None, 0.5, True, pop_t=5.6, overlap_px=overlap)
        self.assertEqual(info["pop_mode"], "manual")
        self.assertEqual(float(pop[int(5.5 * 24)]), 0.0)
        self.assertEqual(float(pop[int(5.9 * 24)]), 1.0)

    def test_ramp_short_and_eased(self):
        pop = r.target_to_eased_pop(np.r_[np.zeros(20), np.ones(20)].astype(np.int8), 24.0)
        self.assertLessEqual(int(np.sum((pop > 0) & (pop < 1))), 3)
        self.assertTrue(np.array_equal(r.target_to_eased_pop(np.array([0, 1, 1], np.int8), 24.0, 0), [0, 1, 1]))


# ---------------------------------------------------------------------------------------------------------
# 8. Fur, whiskers, fragments, motion
# ---------------------------------------------------------------------------------------------------------
class TestMatteRefinement(unittest.TestCase):
    def _scene(self):
        yy, xx = np.mgrid[0:H, 0:W]
        alpha = np.clip((260 - np.sqrt((yy - 330) ** 2 + (xx - 540) ** 2)) / 40.0, 0.0, 1.0).astype(np.float32)
        return alpha

    def _edge_error(self, fg_col, bg_col, tech, region_rows):
        alpha = self._scene()
        fg = np.zeros((H, W, 3), np.float32); fg[:] = fg_col
        bg = np.zeros((H, W, 3), np.float32); bg[:] = bg_col
        img = (fg * alpha[..., None] + bg * (1 - alpha[..., None])).astype(np.uint8)
        out = r.composite_depth_3d(img, alpha, None, tech, 0.5, obj_pop_weight=1.0)[0]
        ov = r.build_static_overlay(tech)
        ideal = fg * alpha[..., None] + ov["O"] * (1 - alpha[..., None])
        legacy = img.astype(np.float32) * alpha[..., None] + ov["O"] * (1 - alpha[..., None])
        band = (alpha > 0.2) & (alpha < 0.8) & (ov["Fa"] > 0.99)
        band[region_rows:, :] = False
        return np.abs(out - ideal)[band].mean(), np.abs(legacy - ideal)[band].mean()

    def test_white_fur_on_black_bar_and_f1_bezel(self):
        new, old = self._edge_error((235, 240, 245), (60, 200, 60), "A", 419)
        self.assertLess(new, old * 0.5)
        new, old = self._edge_error((235, 240, 245), (60, 200, 60), "F1", 152)
        self.assertLess(new, old * 0.6)

    def test_soft_fur_survives_and_noise_removed(self):
        a = np.zeros((H, W), np.float32)
        a[600:1300, 300:800] = 1.0
        a[900:904, 800:980] = 0.25
        a[100:110, 100:110] = 0.9
        out, _ = r.refine_alpha(a)
        self.assertGreater(out[902, 820], 0.25 * 0.85)
        self.assertEqual(float(out[105, 105]), 0.0)

    def test_small_paw_survives_briefly_but_fragment_cannot_persist_forever(self):
        body = np.zeros((H, W), np.float32); body[600:1300, 300:800] = 1.0
        f1 = body.copy(); f1[1400:1560, 820:1000] = 1.0
        _, keep = r.refine_alpha(f1)
        small = body.copy(); small[1410:1470, 830:900] = 1.0
        out, keep = r.refine_alpha(small, keep)
        self.assertGreater(out[1440, 860], 0.95)                      # paw kept on the next frame
        for _ in range(r.KEEP_HISTORY_FRAMES + 1):
            out, keep = r.refine_alpha(small, keep)
        self.assertLess(out[1440, 860], 0.5)                          # history decays: no endless fragment

    def test_small_interior_hole_filled_but_leg_gap_kept(self):
        a = np.zeros((H, W), np.float32)
        a[600:1300, 300:800] = 1.0
        a[900:910, 500:510] = 0.0                                     # tiny enclosed hole
        a[1200:1300, 520:580] = 0.0                                   # gap open to the outside (between legs)
        out, _ = r.refine_alpha(a)
        self.assertGreater(out[905, 505], 0.9)
        self.assertLess(out[1290, 550], 0.1)

    def test_equal_brightness_colour_change_counts_as_motion(self):
        prev = np.full((32, 32), 0.5, np.float32)
        cur = np.full((32, 32), 0.6, np.float32)
        a = np.zeros((32, 32, 3), np.int16); a[:] = (0, 128, 255)
        b = np.zeros((32, 32, 3), np.int16); b[:] = (255, 128, 0)
        self.assertGreater(cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_BGR2GRAY).mean(), 0)
        out = r.stabilize_alpha(cur, prev, b, a)                      # colour changed -> no EMA, no trail
        np.testing.assert_array_equal(out, cur)
        out = r.stabilize_alpha(cur, prev, a, a)                      # static -> damped
        self.assertLess(abs(float(out[0, 0]) - 0.5), 0.1)


# ---------------------------------------------------------------------------------------------------------
# 9. Super-resolution plan
# ---------------------------------------------------------------------------------------------------------
class TestStage1Plan(unittest.TestCase):
    def test_plan(self):
        base = {"codec": "h264", "rotation": 0}
        self.assertEqual(r.plan_stage1({**base, "width": 1080, "height": 1920}, 0.7), "reuse")
        self.assertEqual(r.plan_stage1({**base, "width": 720, "height": 1280}, 0.7), "realesrgan")
        self.assertEqual(r.plan_stage1({**base, "width": 720, "height": 1280}, 0.0), "resize")
        self.assertEqual(r.plan_stage1({**base, "width": 1440, "height": 2560}, 0.7), "resize")
        self.assertEqual(r.plan_stage1({**base, "width": 1080, "height": 1920, "rotation": 90}, 0.7), "resize")


# ---------------------------------------------------------------------------------------------------------
# 12. 3:4 cover
# ---------------------------------------------------------------------------------------------------------
class TestCover(unittest.TestCase):
    def test_crop_keeps_visible_pop_out(self):
        comp = np.full((H, W, 3), 90, np.uint8)
        rng = np.random.default_rng(0)
        alpha = np.zeros((H, W), np.float32)
        alpha[700:1650, 300:800] = 1.0                                # paws over the bottom bar (A: 1501+)
        comp[700:1650, 300:800] = rng.integers(0, 255, (950, 500, 3), dtype=np.uint8)
        border = r.get_frame_border_mask("A")
        _, y, m = r.score_cover_crops(comp, alpha, alpha, border, "A")
        self.assertGreaterEqual(y + r.COVER_H, 1650)                 # crop keeps the paws over the bar
        self.assertGreater(m["visible_pop_px"], 0)

    def test_ear_cut_by_crop_is_penalised(self):
        comp = np.full((H, W, 3), 90, np.uint8)
        rng = np.random.default_rng(1)
        alpha = np.zeros((H, W), np.float32)
        alpha[100:1200, 300:800] = 1.0
        comp[100:1200, 300:800] = rng.integers(0, 255, (1100, 500, 3), dtype=np.uint8)
        _, y, m = r.score_cover_crops(comp, alpha, alpha, r.get_frame_border_mask("A"), "A")
        self.assertLessEqual(y, 100)                                  # does not slice through the ears
        self.assertEqual(m["ear_intact_factor"], 1.0)


# ---------------------------------------------------------------------------------------------------------
# 13. Delivery / batch
# ---------------------------------------------------------------------------------------------------------
class TestDelivery(unittest.TestCase):
    def test_incomplete_set_promotes_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            final_mp4, final_cover = os.path.join(td, "final.mp4"), os.path.join(td, "cover.jpg")
            for p, c in ((final_mp4, b"OLD"), (final_cover, b"OLD_COVER")):
                with open(p, "wb") as f:
                    f.write(c)
            new_mp4 = os.path.join(td, "s.mp4")
            with open(new_mp4, "wb") as f:
                f.write(b"NEW")
            with self.assertRaises(RuntimeError):
                r.atomic_promote([(new_mp4, final_mp4), (os.path.join(td, "missing.jpg"), final_cover)], require_all=True)
            with open(final_mp4, "rb") as f:
                self.assertEqual(f.read(), b"OLD")

    def test_render_key_changes_with_inputs(self):
        spec = {"source_sha256": "a", "config": {"tech": "A"}, "tech": "A"}
        k1 = r.render_key(spec, None, "matanyone2", True, "sha1")
        self.assertEqual(k1, r.render_key(dict(spec), None, "matanyone2", True, "sha1"))
        self.assertNotEqual(k1, r.render_key({**spec, "config": {"tech": "A", "pop_t": 5.6}}, None, "matanyone2", True, "sha1"))
        self.assertNotEqual(k1, r.render_key(spec, None, "matanyone2", True, "sha2"))

    def test_batch_state_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            r.save_batch_state(td, {"episodes": {"3D-07": {"status": "failed"}}})
            self.assertEqual(r.load_batch_state(td)["episodes"]["3D-07"]["status"], "failed")

    def test_notebook_uses_repo_dir_and_checks_gpu_before_drive(self):
        with open(os.path.join(REPO_ROOT, "notebooks", "PlanB_Colab_Runner.ipynb"), encoding="utf-8") as f:
            nb = json.load(f)
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertLess(code[0].index("get_device_name"), code[0].index("drive.mount"))
        self.assertIn("REPO_DIR", code[2])
        self.assertNotIn("/content/naked-eye-3d-pipeline/scripts", code[2])

    def test_requirements_match_pinned_list(self):
        with open(os.path.join(REPO_ROOT, "requirements.txt"), encoding="utf-8") as f:
            req = f.read()
        for _, spec in r.PINNED_PIP_PKGS:
            self.assertIn(spec, req)


# ---------------------------------------------------------------------------------------------------------
# End-to-end CPU smoke test: real stage 1 / composite / audio / QC / cover / manifest / delivery / batch reuse,
# with the three GPU models replaced by synthetic outputs.
# ---------------------------------------------------------------------------------------------------------
@unittest.skipUnless(HAS_FFMPEG, "ffmpeg not installed")
class TestEndToEndCPU(unittest.TestCase):
    def test_episode_renders_passes_qc_and_is_reused(self):
        import types
        saved = {k: getattr(r, k) for k in ("stage2_birefnet_first_mask", "stage3_temporal_matting",
                                            "stage4_video_depth_anything", "WORK_DIR")}
        torch_stub = "torch" not in sys.modules and types.SimpleNamespace(__version__="stub", version=types.SimpleNamespace(cuda=None))
        td = tempfile.mkdtemp()
        try:
            if torch_stub:
                sys.modules["torch"] = torch_stub
            r.WORK_DIR = os.path.join(td, "work")
            ep_dir = os.path.join(td, "base", "3D-07-测试")
            os.makedirs(ep_dir)
            make_clip(os.path.join(ep_dir, "3D-07-初版成片.mp4"), seconds=2.0, audio=(1.0, 0.99))
            n = 48

            def fake_mask(first_bgr, path):
                cv2.imwrite(path, np.zeros((H, W), np.uint8))
                return path, "stub"

            def fake_matting(video, mask_png, out_dir, n_frames, engine="matanyone2"):
                frames = np.zeros((n_frames, H, W), np.uint8)
                for i in range(n_frames):
                    top = int(900 - 700 * i / (n_frames - 1))            # cat rises into the top bar (< 419)
                    frames[i, top:top + 700, 340:740] = 255
                return r.MatteCache(frames, "streaming_lossless"), {"engine": "stub", "mode": "stub"}

            r.stage2_birefnet_first_mask = fake_mask
            r.stage3_temporal_matting = fake_matting
            r.stage4_video_depth_anything = lambda v, d: np.repeat(np.linspace(0.3, 0.8, n, dtype=np.float32)[:, None, None],
                                                                   1, 1) * np.ones((n, 96, 54), np.float32)
            base = os.path.join(td, "base")
            specs, fails = r.preflight_episodes(base, ["3D-07"])
            self.assertEqual(fails, {})
            spec = specs[0]
            key = r.render_key(spec, None, "matanyone2", True, "test")
            m = r.process_episode(spec, None, None, "matanyone2", True, key)
            self.assertTrue(m["qc"]["passed"], m["qc"]["failures"])
            self.assertEqual(m["qc"]["video_frames"], n)
            self.assertEqual(m["super_resolution"]["mode"], "reuse_source")
            self.assertGreater(m["qc"]["pop_visibility"]["peak_pop_px"], r.QC_MIN_POP_PEAK_PX)
            self.assertLessEqual(m["qc"]["true_peak_dbtp"], -1.0)
            finals = r.deliverable_paths(ep_dir, "3D-07", spec["expected_duration_sec"])
            for k, p in finals.items():
                self.assertTrue(os.path.exists(p), k)
            self.assertEqual(cv2.imread(finals["cover"]).shape[:2], (r.COVER_H, W))
            self.assertTrue(r.is_reusable(spec, key))
            self.assertFalse(r.is_reusable(spec, key[::-1]))
        finally:
            for k, v in saved.items():
                setattr(r, k, v)
            if torch_stub:
                sys.modules.pop("torch", None)
            shutil.rmtree(td, ignore_errors=True)


# Also include v4.5 & v4.6 regression tests so CI running test_plan_b_v44.py executes the full suite automatically.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_plan_b_v45 import (  # noqa: E402, F401
    TestDependencyHygieneAndMonitor,
    TestDiskMatteSource,
    TestNotebookAndDocsV45,
    TestStageCacheKeys,
    TestSubprocessStageIsolationAndCacheResume,
)
from test_plan_b_v46 import (  # noqa: E402, F401
    TestAllFrameAuditAndReviewSheets,
    TestEndToEndReviewCacheAndPatchFrames,
    TestFrameIndexedFixes,
    TestTechConsolidationV46,
)
from test_plan_b_v47 import (  # noqa: E402, F401
    TestAutoRepairClosedLoopV47,
    TestBiRefNetCrossCheckAndPopRegionV47,
    TestModulesAndProfilesV47,
    TestOpticalFlowAnd12DScorecardV47,
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
