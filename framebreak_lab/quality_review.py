"""Record reasoned QA dispositions while preserving automatic results."""

import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from .artifacts import job_lock, publish
from .delivery_review import is_current


def status(job, report, current):
    path = job / "quality-review.json"
    qa = report.get("quality_audit")
    if not qa or not path.is_file():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    if not current or saved["render_revision"] != report.get("render_revision"):
        return {"status": "stale"}
    na = {item["check"] for item in saved["entries"] if item["decision"] == "not_applicable"}
    weights = qa["weights"]
    applicable = round(sum(weight for name, weight in weights.items() if name not in na), 6)
    measured = round(sum(weight for name, weight in weights.items()
                         if name not in na and qa["metrics"][name]["frames"]), 6)
    return {"status": "recorded", "applicable_weight": applicable, "measured_applicable_weight": measured,
            "applicable_ratio": round(measured / applicable, 6) if applicable else None, "entries": saved["entries"]}


def record(job, decision, check, reviewer, note, frame=None):
    job = Path(job)
    with job_lock(job), TemporaryDirectory(dir=job, prefix=".framebreak-qc-") as temp:
        report = json.loads((job / "render-report.json").read_text(encoding="utf-8"))
        if not report.get("render_revision") or not is_current(job, report):
            raise ValueError("请复核当前输入的成片，再记录误报或不适用")
        qa = report["quality_audit"]
        if not reviewer.strip() or not note.strip():
            raise ValueError("请填写审核人和原因")
        if decision == "not_applicable":
            if check not in qa["weights"] or frame is not None:
                raise ValueError("不适用按品类检测项记录，无须指定帧")
        elif decision == "false_positive":
            is_flag = any(item["frame"] == frame and item["check"] == check for item in qa["flagged"])
            motion_flag = check == "motion_boundary" and frame in qa.get("motion_boundary", {}).get("flagged_frames", [])
            if not (is_flag or motion_flag):
                raise ValueError("该检测项在指定帧没有报警")
        else:
            raise ValueError("质检结论可选 not_applicable 或 false_positive")
        current = status(job, report, True) or {}
        entries = [item for item in current.get("entries", [])
                   if (item["check"], item["frame"]) != (check, frame)]
        entries.append({"decision": decision, "check": check, "frame": frame, "reviewer": reviewer.strip(),
                        "note": note.strip(), "reviewed_at_utc": datetime.now(timezone.utc).isoformat()})
        stage = Path(temp)
        target = stage / "quality-review.json"
        target.write_text(json.dumps({"render_revision": report["render_revision"], "entries": entries},
                                      ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        publish(job, stage, (target.name,))
        return status(job, report, True)
