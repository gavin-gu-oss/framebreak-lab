import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from framebreak_lab.artifacts import job_lock, publish
from framebreak_lab.compositor import border_regions, composite


class WorkflowTests(unittest.TestCase):
    def test_interrupted_update_recovers_last_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            backup = job / ".framebreak-rollback"
            backup.mkdir()
            (backup / "manifest.json").write_text(json.dumps({"finished.mp4":True, "new":False}))
            (backup / "finished.mp4").write_bytes(b"old")
            (job / "finished.mp4").write_bytes(b"partial")
            (job / "new").write_bytes(b"partial")
            with job_lock(job):
                self.assertEqual((job / "finished.mp4").read_bytes(), b"old")
                self.assertFalse((job / "new").exists())

    def test_commit_invalidates_superseded_render(self):
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            stage = job / "stage"
            stage.mkdir()
            (stage / "alpha").write_bytes(b"fresh")
            (job / "finished.mp4").write_bytes(b"previous")
            with job_lock(job):
                publish(job,stage,("alpha","finished.mp4"))
            self.assertEqual((job / "alpha").read_bytes(), b"fresh")
            self.assertFalse((job / "finished.mp4").exists())

    def test_region_blend_matches_entire_canvas(self):
        rng = np.random.default_rng(42)
        frame = rng.integers(0,256,(130,265,3),dtype=np.uint8)
        alpha = rng.integers(0,256,frame.shape[:2],dtype=np.uint8)
        border = alpha.copy()
        border[18:-22,20:-20] = 0
        for weight in (0,.48,1):
            entire, count = composite(frame,alpha,border,weight,regions=[(slice(None),slice(None))])
            actual, overlap = composite(frame,alpha,border,weight,regions=border_regions(border,16))
            np.testing.assert_array_equal(actual,entire)
            self.assertEqual(count,overlap)
