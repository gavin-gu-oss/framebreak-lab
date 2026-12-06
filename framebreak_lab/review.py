"""Loopback-only frame reviewer. Uses the same shot evaluator as final render."""

import json
import secrets
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from time import perf_counter
from urllib.parse import parse_qs, urlparse

import cv2

from .annotations import read_mask
from .artifacts import job_lock
from .core import load_job, probe_video
from .delivery_review import revision, review_status
from .matte_edits import update_edits
from .shot import Shot, job_masks


class Preview:
    def __init__(self, job, cache=True):
        self.job = Path(job).resolve()
        self.cache = self.job / ".framebreak-cache" if cache else None
        self.key, self.shot, self.baseline, self.plate, self.report = None, None, None, None, {}
        self.hashes, self.area_cache, self.external = {}, {}, []

    def refresh(self):
        output = self.job / "render-report.json"
        self.report = json.loads(output.read_text(encoding="utf-8")) if output.is_file() else {}
        dependencies = sorted(set(self.report.get("external_dependencies", []) + self.external))
        key = revision(self.job, dependencies, self.hashes)
        if self.key == key:
            return
        spec, source = load_job(self.job)
        _, masks = job_masks(self.job, spec)
        info = probe_video(source)
        options = self.report.get("render_options", {})
        logo_path = options.get("logo_fixes")
        if logo_path is None and (self.job / "logo-fixes.json").is_file():
            logo_path = self.job / "logo-fixes.json"
        self.plate = options.get("base_plate")
        self.shot = Shot(self.job, spec, masks, info, logo_fixes=logo_path, cache=self.cache, area_cache=self.area_cache)
        self.baseline = Shot(self.job, spec, masks, info, logo_fixes=logo_path, corrections=False, area_cache=self.area_cache)
        self.external = ((self.shot.fix_manifest or {}).get("dependencies", []) + self.shot.track.dependencies)
        self.key = revision(self.job, sorted(set(self.report.get("external_dependencies", []) + self.external)), self.hashes)

    def status(self):
        with job_lock(self.job):
            self.refresh()
            qa = self.report.get("quality_audit", {})
            flags = {item["frame"] for item in qa.get("flagged", [])}
            flags.update(qa.get("motion_boundary", {}).get("flagged_frames", []))
            flags.update(self.report.get("logo_review", {}).get("flagged_frames", []))
            for track in self.shot.track.report:
                flags.update(item["frame"] for item in track["frames"] if item["status"] not in ("tracked", "keyframe", "occluded"))
            return {"frames": len(self.shot.masks), "size": self.shot.size, "fps": self.shot.info["fps"],
                    "flags": sorted(flags), "corrections": self.shot.edits.stops,
                    "delivery": review_status(self.job, self.report, current=(
                        self.key == self.report.get("input_revision")))["status"],
                    "has_render": (self.job / "finished.mp4").is_file()}

    @staticmethod
    def read_frame(path, index):
        cap = cv2.VideoCapture(str(path))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"无法读取第 {index} 帧")
            return frame
        finally:
            cap.release()

    def frame(self, index, view, size):
        start = perf_counter()
        with job_lock(self.job):
            self.refresh()
            shot = self.shot
            if not 0 <= index < len(shot.masks):
                raise ValueError("预览帧号超出范围")
            if view == "mask":
                image = shot.edits.alpha(index)
                image = cv2.resize(image, shot.size, interpolation=cv2.INTER_LINEAR)
            elif view == "encoded":
                image = self.read_frame(self.job / "finished.mp4", index)
            else:
                frame = self.read_frame(self.job / "source.mp4", index)
                if view == "source":
                    image = frame
                elif view in ("preview", "before"):
                    version = shot if view == "preview" else self.baseline
                    plate = self.read_frame(self.plate, index) if self.plate else None
                    image = version.compose(index, frame, plate)[0]
                else:
                    raise ValueError("未知预览画面")
            if size and max(image.shape[:2]) > size:
                h, w = image.shape[:2]
                image = cv2.resize(image, (round(w * size / max(w, h)), round(h * size / max(w, h))),
                                   interpolation=cv2.INTER_AREA)
            if size:
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
                mime = "image/jpeg"
            else:
                ok, encoded = cv2.imencode(".png", image)
                mime = "image/png"
            if not ok:
                raise OSError("预览压缩失败")
        return mime, encoded.tobytes(), perf_counter() - start


def serve_review(job, port=0):
    view = Preview(job)
    view.status()
    token = secrets.token_urlsafe(24)
    page = Path(__file__).with_name("review.html").read_text(encoding="utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, mime, data, status=200, elapsed=None):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'")
            if elapsed is not None:
                self.send_header("Server-Timing", f"preview;dur={elapsed * 1000:.1f}")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def json(self, obj, status=200):
            self.respond("application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode(), status)

        def do_GET(self):
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                self.send_error(403)
                return
            route = urlparse(self.path)
            query = parse_qs(route.query)
            try:
                if route.path == "/":
                    self.respond("text/html; charset=utf-8", page.replace("__EDIT_TOKEN__", token).encode())
                elif route.path == "/status":
                    self.json(view.status())
                elif route.path == "/frame":
                    index = int(query.get("index", ["0"])[0])
                    panel = query.get("view", ["preview"])[0]
                    native = query.get("native", ["0"])[0] == "1"
                    mime, data, elapsed = view.frame(index, panel, 0 if native else 620)
                    self.respond(mime, data, elapsed=elapsed)
                else:
                    self.send_error(404)
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                self.json({"error": str(exc)}, 400)

        def do_POST(self):
            if (self.path != "/edit" or self.headers.get("X-FrameBreak-Token") != token
                    or self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}"):
                self.send_error(403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length < 72_000:
                    raise ValueError("请求体无效")
                edit = json.loads(self.rfile.read(length))
                if not isinstance(edit, dict) or edit.get("op") == "replace":
                    raise ValueError("导入本地 PNG 请用 CLI")
                result = update_edits(view.job, edit)
                self.json({**result, **view.status()})
            except (ValueError, OSError, RuntimeError, KeyError) as exc:
                self.json({"error": str(exc)}, 400)

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
