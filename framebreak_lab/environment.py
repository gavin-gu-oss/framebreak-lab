"""Local dependency and encoder diagnostics."""

import importlib.metadata
import platform
import re
import shutil
import subprocess
import sys
from importlib.util import find_spec

from .media import ffmpeg_executable
from .products import BIREFNET_REPO, BIREFNET_REVISION


def doctor(gpu=False):
    binary = ffmpeg_executable()
    result = subprocess.run([binary, "-hide_banner", "-encoders"], capture_output=True, text=True, check=True)
    version = subprocess.run([binary, "-version"], capture_output=True, text=True, check=True)
    names = ("numpy", "opencv-python-headless", "Pillow", "imageio-ffmpeg", "torch", "transformers")
    packages = {}
    for name in names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    backend = {"cuda_available": None, "status": "skipped"}
    if gpu:
        if find_spec("torch") is None:
            backend = {"cuda_available": False, "status": "torch_missing"}
        else:
            import torch
            available = torch.cuda.is_available()
            backend = {"cuda_available": available, "status": "available" if available else "cuda_unavailable",
                       "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
                       "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    import cv2
    import numpy
    return {"platform": platform.platform(), "python": sys.version.split()[0], "packages": packages,
            "active_cv2": cv2.__version__, "active_numpy": numpy.__version__,
            "ffmpeg": version.stdout.splitlines()[0], "ffprobe": shutil.which("ffprobe") is not None,
            "encoders": {name: re.search(rf"^\s+\S+\s+{name}\b", result.stdout, re.M) is not None
                         for name in ("libx264", "prores_ks")}, "gpu": backend,
            "commercial_model": {"id": BIREFNET_REPO, "revision": BIREFNET_REVISION}}
