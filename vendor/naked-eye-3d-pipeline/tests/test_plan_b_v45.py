#!/usr/bin/env python3
"""
Offline (CPU, no torch) regression tests for Plan B v4.5.0:
  - O(1)-RAM DiskMatteSource & strict PNG matte directory validation
  - Stage-level disk cache keys, cache-hit resume, and invalidation on input/config change
  - Real child-subprocess stage isolation (--run-stage stage1 / stage5)
  - ResourceMonitor background sampling & log persistence
  - Colab Python 3.13 dependency hygiene (find_spec check, cloned repo path wiring)
  - Colab Notebook Cell 3 live streaming output (Popen + python -u + resource monitor; no swallowed subprocess.run)
Run: python -m unittest -v tests/test_plan_b_v41.py tests/test_plan_b_v44.py tests/test_plan_b_v45.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import plan_b_render_v4 as r  # noqa: E402

H, W = r.TARGET_H, r.TARGET_W
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def make_clip(path, seconds=1.0, fps=24, w=W, h=H, audio=None):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={w}x{h}:r={fps}:d={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"aevalsrc={audio[1]}*sin(2*PI*300*t):s=48000:d={audio[0]}"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac"]
    subprocess.run(cmd + [path], check=True)
    return path


class TestDiskMatteSource(unittest.TestCase):
    def test_validates_and_streams_png_sequence_without_full_clip_ram_array(self):
        with tempfile.TemporaryDirectory() as td:
            for k in range(5):
                # Test 1088-padded matte alignment on disk too
                cv2.imwrite(os.path.join(td, f"{k:05d}.png"), np.full((H, 1088), k * 40, np.uint8))
            src = r.validate_png_matte_dir(td, 5, verify_decode=True)
            self.assertIsInstance(src, r.DiskMatteSource)
            self.assertEqual(len(src), 5)
            self.assertEqual(src.kind, "disk_png_sequence")
            self.assertTrue(src.info["aligned_via_resize"])
            self.assertFalse(hasattr(src, "frames"))
            for k in range(5):
                f_u8 = src.frame_u8(k)
                self.assertEqual(f_u8.shape, (H, W))
                self.assertEqual(int(f_u8[100, 100]), k * 40)
                self.assertAlmostEqual(float(src.alpha(k)[100, 100]), (k * 40) / 255.0, places=4)
            # subject_border_overlap works transparently with DiskMatteSource
            bm = r.get_frame_border_mask("A")
            ov = r.subject_border_overlap(src, bm)
            self.assertEqual(len(ov), 5)
            self.assertEqual(int(ov[0]), 0)
            self.assertGreater(int(ov[4]), 100000)

    def test_rejects_missing_or_corrupt_png(self):
        with tempfile.TemporaryDirectory() as td:
            for k in (0, 1, 3):
                cv2.imwrite(os.path.join(td, f"{k:05d}.png"), np.zeros((H, W), np.uint8))
            with self.assertRaises(ValueError):
                r.validate_png_matte_dir(td, 3, verify_decode=True)
            cv2.imwrite(os.path.join(td, "00002.png"), np.zeros((H, W), np.uint8))
            os.remove(os.path.join(td, "00003.png"))
            with open(os.path.join(td, "00001.png"), "wb") as f:
                f.write(b"corrupt")
            with self.assertRaises(ValueError):
                r.validate_png_matte_dir(td, 3, verify_decode=True)


class TestStageCacheKeys(unittest.TestCase):
    def test_stage_keys_reuse_upstream_when_downstream_params_change(self):
        base_spec = {
            "source_sha256": "sha_src_1",
            "sr_strength": 0.7,
            "tech": "F1",
            "pop_t": None,
            "probe": {"width": 1080, "height": 1920, "codec": "h264", "rotation": 0},
        }
        k1 = r.stage_cache_keys(base_spec, "matanyone2")
        # Changing tech or pop_t must NOT invalidate stages 1..4 (instant stage-5 re-composite!),
        # while stage35 depends on border_mask(tech) so changing tech reasonably invalidates stage35 only.
        k_pop_only = r.stage_cache_keys({**base_spec, "pop_t": 5.2}, "matanyone2")
        self.assertEqual(k1, k_pop_only)
        k_tweak = r.stage_cache_keys({**base_spec, "tech": "A", "pop_t": 5.2}, "matanyone2")
        for s in ("stage1", "stage2", "stage3", "stage4"):
            self.assertEqual(k1[s], k_tweak[s])
        self.assertNotEqual(k1["stage35"], k_tweak["stage35"])

        # Changing matting engine invalidates stages 3..4, preserves stages 1..2
        k_m1 = r.stage_cache_keys(base_spec, "matanyone1")
        self.assertEqual(k1["stage1"], k_m1["stage1"])
        self.assertEqual(k1["stage2"], k_m1["stage2"])
        self.assertNotEqual(k1["stage3"], k_m1["stage3"])
        self.assertNotEqual(k1["stage4"], k_m1["stage4"])

        # Changing source video invalidates all stages 1..4
        k_new_src = r.stage_cache_keys({**base_spec, "source_sha256": "sha_src_2"}, "matanyone2")
        for s in ("stage1", "stage2", "stage3", "stage4"):
            self.assertNotEqual(k1[s], k_new_src[s])


class TestDependencyHygieneAndMonitor(unittest.TestCase):
    def test_spec_exists_does_not_import_module(self):
        # Verify _spec_exists works for standard library without mutating sys.modules
        mod = "email.mime.audio"
        was_loaded = mod in sys.modules
        self.assertTrue(r._spec_exists("json"))
        self.assertFalse(r._spec_exists("_nonexistent_planb_pkg_xyz"))
        if not was_loaded:
            self.assertNotIn(mod, sys.modules)

    def test_configure_matanyone_paths_and_subprocess_env(self):
        saved_m2, saved_m1 = r.MATANYONE2_DIR, r.MATANYONE1_DIR
        saved_path = list(sys.path)
        with tempfile.TemporaryDirectory() as td:
            m2 = os.path.join(td, "MatAnyone2")
            os.makedirs(os.path.join(m2, "matanyone2"))
            try:
                r.MATANYONE2_DIR = m2
                r.MATANYONE1_DIR = os.path.join(td, "missing_m1")
                added = r.configure_matanyone_paths()
                self.assertIn(m2, added)
                self.assertIn(m2, sys.path)
                env = r._subprocess_env_with_repos()
                self.assertEqual(env["PYTHONUNBUFFERED"], "1")
                self.assertIn(m2, env["PYTHONPATH"].split(os.pathsep))
            finally:
                r.MATANYONE2_DIR, r.MATANYONE1_DIR = saved_m2, saved_m1
                sys.path[:] = saved_path

    def test_resource_monitor_writes_samples(self):
        with tempfile.TemporaryDirectory() as td:
            log_p = os.path.join(td, "resource_monitor.txt")
            mon = r.ResourceMonitor(log_path=log_p, interval_sec=0.1, work_dir=td)
            mon.set_stage("3D-03:stage3")
            mon.start()
            time.sleep(0.15)
            mon.stop()
            self.assertTrue(os.path.isfile(log_p))
            txt = open(log_p, encoding="utf-8").read()
            self.assertIn("stage=3D-03:stage3", txt)
            self.assertIn("DISK avail=", txt)
            self.assertGreaterEqual(mon.summary()["samples"], 2)


class TestNotebookAndDocsV45(unittest.TestCase):
    def test_notebook_streams_logs_live_and_records_resource_monitor(self):
        nb_path = os.path.join(REPO_ROOT, "notebooks", "PlanB_Colab_Runner.ipynb")
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code), 4)
        c3 = code[2]
        # Must NOT swallow output via bare subprocess.run(cmd)
        self.assertNotIn("subprocess.run(cmd)", c3)
        self.assertIn("subprocess.Popen", c3)
        self.assertIn("stdout=subprocess.PIPE", c3)
        self.assertIn("stderr=subprocess.STDOUT", c3)
        self.assertIn("'-u'", c3)
        self.assertIn("--monitor-log", c3)
        self.assertIn("DRIVE_RUN_LOG", c3)

    def test_changelog_documents_v450(self):
        cl_path = os.path.join(REPO_ROOT, "CHANGELOG.md")
        self.assertTrue(os.path.isfile(cl_path))
        txt = open(cl_path, encoding="utf-8").read()
        self.assertIn("4.5.0", txt)
        self.assertIn("LL1Analyzer", txt)


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg not installed")
class TestSubprocessStageIsolationAndCacheResume(unittest.TestCase):
    def test_real_subprocess_stage1_and_stage5_with_disk_matte_and_cache_hit(self):
        """
        Runs REAL isolated child subprocesses (--run-stage stage1, --run-stage stage5) using pre-seeded
        disk PNG mattes + compact stage4_depth.json, verifying:
          1. Stage 1 and Stage 5 execute cleanly in separate Python subprocesses (0 GPU needed for reuse + composite)
          2. Tech B white vertical lines are drawn at crisp 1080P with real pop-out QC passing
          3. Keeping cache allows a second run to hit stage1..stage4 disk caches immediately
        """
        with tempfile.TemporaryDirectory() as td:
            base = os.path.join(td, "base")
            cache_root = os.path.join(td, "cache")
            ep_dir = os.path.join(base, "3D-03-测试")
            os.makedirs(ep_dir)
            src_mp4 = make_clip(os.path.join(ep_dir, "3D-03-初版成片.mp4"), seconds=2.0, audio=(2.0, 0.4))
            n = 48

            specs, fails = r.preflight_episodes(base, ["3D-03"])
            self.assertEqual(fails, {})
            spec = specs[0]
            keys = r.stage_cache_keys(spec, "matanyone2")
            ep_cache = r.episode_cache_dir("3D-03", cache_root=cache_root)
            pha_dir = os.path.join(ep_cache, "pha")
            os.makedirs(pha_dir, exist_ok=True)

            # Seed synthetic Stage 2 + Stage 3 disk PNG mattes (3D-03 is Tech A in v4.6.0: rises over top black bar < 419)
            mask_png = os.path.join(ep_cache, "first_mask.png")
            cv2.imwrite(mask_png, np.zeros((H, W), np.uint8))
            r._write_stage_done(ep_cache, "stage2", {
                "cache_key": keys["stage2"], "mask_png": mask_png, "birefnet_rev": "stub", "elapsed_sec": 0.0,
            })
            for i in range(n):
                a = np.zeros((H, W), np.uint8)
                top = int(900 - 700 * i / (n - 1))
                a[top:top + 700, 340:740] = 255
                cv2.imwrite(os.path.join(pha_dir, f"{i:05d}.png"), a, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
            r._write_stage_done(ep_cache, "stage3", {
                "cache_key": keys["stage3"],
                "pha_dir": pha_dir,
                "n_frames": n,
                "matte_info": {"alpha_source": "disk_png_sequence", "matte_frame_count": n,
                               "raw_resolution": f"{W}x{H}", "aligned_via_resize": False, "pha_dir": pha_dir},
                "matting_info": {"engine": "stub", "mode": "streaming_disk_png"},
                "elapsed_sec": 0.0,
            })

            # Seed compact Stage 4 depth curves (approaching 0.3 -> 0.8)
            depth_json = os.path.join(ep_cache, "stage4_depth.json")
            z_curve = [round(float(x), 6) for x in np.linspace(0.3, 0.8, n)]
            with open(depth_json, "w", encoding="utf-8") as f:
                json.dump({"z_med": z_curve, "z_p90": z_curve, "depth_frames": n}, f)
            r._write_stage_done(ep_cache, "stage4", {
                "cache_key": keys["stage4"], "depth_json": depth_json, "depth_frames": n,
                "vda_max_res": r.VDA_MAX_RES, "vda_git_sha": "stub", "vda_ckpt_sha256": None, "elapsed_sec": 0.0,
            })

            key = r.render_key(spec, None, "matanyone2", True, "test_v45")
            mon_log = os.path.join(td, "resource_monitor.txt")
            mon = r.ResourceMonitor(log_path=mon_log, interval_sec=0.5, work_dir=td).start()
            try:
                m = r.process_episode(
                    spec, None, None, "matanyone2", True,
                    render_key_value=key, isolated_stages=True, cache_root=cache_root, keep_cache=True, monitor=mon,
                    birefnet_verify=False,
                )
            finally:
                mon.stop()

            self.assertTrue(m["qc"]["passed"], m["qc"]["failures"])
            self.assertTrue(m["cache"]["stage_isolation"])
            self.assertFalse(m["cache"]["cache_hits"]["stage1"])
            self.assertTrue(m["cache"]["cache_hits"]["stage2"])
            self.assertTrue(m["cache"]["cache_hits"]["stage3"])
            self.assertTrue(m["cache"]["cache_hits"]["stage4"])
            self.assertEqual(m["matte"]["alpha_source"], "disk_png_sequence")
            self.assertEqual(m["qc"]["video_frames"], n)
            self.assertGreater(m["qc"]["pop_visibility"]["peak_pop_px"], r.QC_MIN_POP_PEAK_PX)
            self.assertTrue(os.path.isfile(mon_log))

            # Second run with preserved cache must hit stage1 cache as well
            m2 = r.process_episode(
                spec, None, None, "matanyone2", True,
                render_key_value=key, isolated_stages=True, cache_root=cache_root, keep_cache=False,
                birefnet_verify=False,
            )
            self.assertTrue(m2["qc"]["passed"], m2["qc"]["failures"])
            self.assertTrue(m2["cache"]["cache_hits"]["stage1"])
            self.assertFalse(os.path.exists(ep_cache))     # cleaned automatically after passing when keep_cache=False


if __name__ == "__main__":
    unittest.main(verbosity=2)
