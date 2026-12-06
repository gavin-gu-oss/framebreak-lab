import json
import tempfile
import unittest
from pathlib import Path

from framebreak_lab.core import FORMATS, load_job, prepare, validate_id
from framebreak_lab.matting import proxy_size


class ProjectContractTests(unittest.TestCase):
    def test_exact_canvas_contract(self):
        self.assertEqual(FORMATS, {
            "portrait-1080": (1080, 1920), "portrait-4k": (2160, 3840),
            "landscape-1080": (1920, 1080), "landscape-4k": (3840, 2160),
        })

    def test_proxy_keeps_aspect_and_is_even(self):
        self.assertEqual(proxy_size(3840, 2160), (1280, 720))
        self.assertEqual(proxy_size(2160, 3840), (720, 1280))

    def test_legacy_2k_is_rejected_without_modifying_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for fmt, canvas in (("portrait-2k", [1152, 2048]), ("landscape-2k", [2048, 1152])):
                original = folder / "job.json"
                spec = {"schema": 1, "format": fmt, "canvas": canvas}
                original.write_text(json.dumps(spec))
                with self.assertRaisesRegex(ValueError, "旧版 2K"):
                    load_job(folder)
                with self.assertRaisesRegex(ValueError, "输出规格"):
                    prepare("DEMO", folder / "missing.mp4", "product", fmt, jobs=folder)
                self.assertEqual(json.loads(original.read_text()), spec)
                self.assertFalse((folder / "DEMO").exists())

    def test_job_id_rejects_path_traversal(self):
        for bad in ("../OUT", "x/y", "a", "", " a"):
            with self.assertRaises(ValueError):
                validate_id(bad)


if __name__ == "__main__":
    unittest.main()
