"""Serialize job operations and recover an interrupted local artifact update."""
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from shutil import rmtree


RENDER_OUTPUTS = ("finished.mp4", "render-report.json", "logo-review", "logo-approval.json",
                  "delivery-approval.json", "quality-review.json", "master.mov", "handoff")


@contextmanager
def job_lock(job):
    job = Path(job)
    with (job / ".framebreak.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            if not handle.tell():
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("该任务正在推理或渲染，请稍后重试") from exc
        rollback(job)
        yield


def rollback(job):
    journal = job / ".framebreak-rollback"
    if not journal.exists():
        return
    items = json.loads((journal / "manifest.json").read_text())
    for name, existed in items.items():
        dest, saved = job / name, journal / name
        if saved.exists():
            remove(dest)
            os.replace(saved, dest)
        elif not existed:
            remove(dest)
    rmtree(journal)


def remove(path):
    if path.is_dir():
        rmtree(path)
    else:
        path.unlink(missing_ok=True)


def publish(job, stage, names):
    """Caller holds job_lock. Missing staged names invalidate old outputs."""
    journal = job / ".framebreak-rollback"
    inventory = {name: (job / name).exists() for name in names}
    with tempfile.TemporaryDirectory(dir=job, prefix=".framebreak-txn-") as tmp:
        backup = Path(tmp) / "backup"
        backup.mkdir()
        (backup / "manifest.json").write_text(json.dumps(inventory))
        os.replace(backup, journal)
        try:
            for name, existed in inventory.items():
                if existed:
                    os.replace(job / name, journal / name)
                if (stage / name).exists():
                    os.replace(stage / name, job / name)
            os.replace(journal, backup)
        except BaseException:
            rollback(job)
            raise
