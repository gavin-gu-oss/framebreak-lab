"""CPU single-subject baseline for a local IS-Net general-use ONNX export."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from .annotations import MATTE_OUTPUTS
from .artifacts import job_lock, publish
from .core import load_job, sha256
from .products import require_research


def infer_cpu(job_dir, weights, overwrite=False):
    weights, job = Path(weights), Path(job_dir)
    with job_lock(job), TemporaryDirectory(dir=job, prefix=".framebreak-cpu-") as tmp:
        spec, source = load_job(job)
        require_research(spec, "本地 IS-Net ONNX")
        import cv2
        import numpy as np
        import onnxruntime as ort

        stage = Path(tmp)
        if (job / "mattes").exists() and not overwrite:
            raise FileExistsError("重算已有蒙版需指定 --overwrite-mattes")
        session = ort.InferenceSession(str(weights), providers=["CPUExecutionProvider"])
        inp, output = session.get_inputs()[0], session.get_outputs()[0].name
        if inp.shape != [1, 3, 1024, 1024]:
            raise ValueError("该入口要求 IS-Net general-use 1024×1024 ONNX 权重")
        (stage / "mattes").mkdir()
        start = monotonic()
        cap = cv2.VideoCapture(str(source))
        count = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(cv2.resize(frame, (1024,1024)), cv2.COLOR_BGR2RGB)
                sample = (rgb.astype(np.float32) / 255 - .5).transpose(2,0,1)[None]
                pred = session.run([output], {inp.name: sample})[0][0,0]
                if pred.ndim != 2 or not np.isfinite(pred).all():
                    raise ValueError("模型输出不是有效的二维蒙版")
                alpha = cv2.normalize(pred, None, 0, 255, cv2.NORM_MINMAX)
                mask = cv2.resize(alpha, (w,h)).round().clip(0,255).astype(np.uint8)
                if not cv2.imwrite(str(stage / "mattes" / f"{count:05d}.png"), mask):
                    raise OSError("蒙版写入失败")
                if count == 0 and not cv2.imwrite(str(stage / "first-mask.png"), mask):
                    raise OSError("首帧蒙版写入失败")
                count += 1
        finally:
            cap.release()
        expected = spec["source_probe"].get("frames_reported")
        if not count or (expected and expected != count):
            raise RuntimeError("解码帧数与源片信息不一致")
        report = {"model": "IS-Net general-use ONNX", "provider": "CPUExecutionProvider",
                  "onnxruntime": ort.__version__, "weights_sha256": sha256(weights),
                  "source_sha256": spec["source_sha256"], "frames": count, "proxy": [w,h],
                  "first_mask": "first-mask.png", "elapsed_seconds": round(monotonic()-start,3)}
        (stage / "matting-report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
        publish(job, stage, MATTE_OUTPUTS)
        return report
