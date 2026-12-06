"""Sign-off and render dependency fingerprints for local jobs."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from .artifacts import job_lock, publish
from .core import load_job, sha256
from .products import REGION_KINDS


def revision(job, external=None, hashes=None):
    job = Path(job)
    local = [job / name for name in ("job.json", "source.mp4", "source-preflight.json", "matting-report.json",
                                    "mattes", "matte-edits.json", "matte-edits", "logo-fixes.json",
                                    "logo-track.json", *(f"region-{name}" for name in REGION_KINDS))]
    files = {}

    def fingerprint(file):
        if hashes is None:
            return sha256(file)
        stat = file.stat()
        stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        cached = hashes.get(file)
        if cached is None or cached[0] != stamp:
            cached = stamp, sha256(file)
            hashes[file] = cached
        return cached[1]

    for path in local:
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file():
                    files[str(child.relative_to(job))] = fingerprint(child)
        elif path.is_file():
            files[path.name] = fingerprint(path)
    for path in sorted(set(external or [])):
        files[f"external:{path}"] = fingerprint(Path(path)) if Path(path).is_file() else None
    payload = json.dumps(files, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def render_revision(inputs, options):
    return hashlib.sha256(json.dumps([inputs, options], sort_keys=True).encode()).hexdigest()


def is_current(job, report, *, inputs=None, check_media=True):
    job = Path(job)
    expected = report.get("input_revision")
    if expected is not None:
        inputs = revision(job, report.get("external_dependencies")) if inputs is None else inputs
        if expected != inputs:
            return False
    if not check_media:
        return True
    products = [("finished.mp4", report.get("output_sha256"))]
    for name in ("master", "handoff"):
        if name in report:
            products.append((report[name]["path"], report[name]["sha256"]))
    return all((job / path).is_file() and sha256(job / path) == fingerprint for path, fingerprint in products)


def review_status(job, report, *, current=None):
    job = Path(job)
    if not report:
        return {"status": "no_render"}
    current = is_current(job, report) if current is None else current
    path = job / "delivery-approval.json"
    if not current:
        return {"status": "stale"}
    if not path.is_file():
        return {"status": "pending"}
    signed = json.loads(path.read_text(encoding="utf-8"))
    if (signed["output_sha256"] != report.get("output_sha256")
            or signed["render_revision"] != report.get("render_revision")):
        return {"status": "stale"}
    return signed


def sign_delivery(job, decision, reviewer, note):
    job = Path(job)
    if decision not in ("pass", "revise") or not reviewer.strip() or not note.strip():
        raise ValueError("请填写整片审核人、结论与具体备注")
    with job_lock(job), TemporaryDirectory(dir=job, prefix=".framebreak-approval-") as temp:
        spec, _ = load_job(job)
        report = json.loads((job / "render-report.json").read_text(encoding="utf-8"))
        if not report.get("render_revision") or not is_current(job, report):
            raise ValueError("请以当前输入重新渲染并复核，再进行整片签收")
        signed = {"status": "approved" if decision == "pass" else "needs_revision",
                  "scope": "delivery", "reviewer": reviewer.strip(), "note": note.strip(),
                  "range": [0, report["source_frames"] - 1], "canvas": spec["canvas"],
                  "input_revision": report["input_revision"],
                  "render_revision": report["render_revision"],
                  "output_sha256": report["output_sha256"],
                  "reviewed_at_utc": datetime.now(timezone.utc).isoformat()}
        stage = Path(temp)
        (stage / "delivery-approval.json").write_text(
            json.dumps(signed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        publish(job, stage, ("delivery-approval.json",))
        return signed
