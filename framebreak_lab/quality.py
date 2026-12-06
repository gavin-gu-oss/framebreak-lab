"""Product-oriented review indicators and a decoded output check."""

import cv2
import numpy as np


WEIGHTS = {
    "general": {"hard_edge": .20, "fine_parts": .20, "holes": .15, "logo": .15, "continuity": .30},
    "product": {"hard_edge": .25, "fine_parts": .20, "holes": .15, "logo": .25, "continuity": .15},
    "car": {"hard_edge": .25, "fine_parts": .20, "holes": .25, "logo": .15, "continuity": .15},
    "watch": {"hard_edge": .20, "fine_parts": .28, "holes": .12, "logo": .30, "continuity": .10},
    "electronics": {"hard_edge": .25, "fine_parts": .20, "holes": .10, "logo": .30, "continuity": .15},
}


class QualityAudit:
    def __init__(self, category):
        self.profile = category if category in WEIGHTS else "general"
        self.previous_area = None
        self.metrics = {name: [] for name in WEIGHTS[self.profile]}
        self.flags = []
        self.previous_boundary = None
        self.motion_checks = []
        self.motion_unavailable = 0.
        self.visible_records = []
        self.delivery_records = []

    def visible_frame(self, index, alpha, border, weight, gate, fps):
        """Count matte pixels a viewer actually sees on this frame's border."""
        if alpha.shape != border.shape:
            raise ValueError("可见性质检的蒙版与画框尺寸不同")
        scale = min(1., 480 / max(alpha.shape))
        size = (max(2, round(alpha.shape[1] * scale)), max(2, round(alpha.shape[0] * scale)))
        a = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA) > np.iinfo(alpha.dtype).max / 2
        b = cv2.resize(border, size, interpolation=cv2.INTER_AREA) > 127
        reference = (1080 / size[0]) ** 2
        area = int(round(np.count_nonzero(a & b) * reference)) if weight > .02 else 0
        self.visible_records.append({"frame": index, "visible": bool(weight > .02 and area),
                                     "overlap_ref_px": area, "pop_weight": round(float(weight), 4),
                                     "gate_removed_ref_px": gate["removed_px"],
                                     "haze_reduced_ref_px": gate["haze_reduced_px"]})

    def delivery_frame(self, index, alpha, border, weight, glass=None, glass_opacity=.25):
        """Audit the actual delivery-size effective matte before video encoding.

        Full-resolution area/softness is measured without resizing; blob
        topology uses a bounded 960-pixel proxy to avoid 4K label-map spikes.
        Encoded-video visual review remains a separate required check.
        """
        if alpha.shape != border.shape or glass is not None and glass.shape != alpha.shape:
            raise ValueError("交付质检的蒙版、画框与玻璃层尺寸不一致")
        full = float(np.iinfo(alpha.dtype).max)
        effective = alpha.astype("float32") / full
        if glass is not None:
            effective *= 1 - glass.astype("float32") / np.iinfo(glass.dtype).max * (1 - glass_opacity)
        region = border > 127
        to_ref = (1080 / alpha.shape[1]) ** 2
        over = int(round(np.count_nonzero((effective > .5) & region) * to_ref)) if weight > .02 else 0
        semi = int(round(np.count_nonzero((effective > .05) & (effective <= .5) & region) * to_ref)) if weight > .02 else 0
        # A detached opaque component crossing the border needs manual review.
        blobs = 0
        if weight > .9 and over > 120:
            scale = min(1., 960. / max(alpha.shape))
            size = (max(2, round(alpha.shape[1] * scale)), max(2, round(alpha.shape[0] * scale)))
            subject = cv2.resize((effective > .3).astype("uint8"), size, interpolation=cv2.INTER_NEAREST)
            tiny_border = cv2.resize(region.astype("uint8"), size, interpolation=cv2.INTER_NEAREST) > 0
            count, labels, stats, _ = cv2.connectedComponentsWithStats(subject, 8)
            touched = np.bincount(labels[~tiny_border], minlength=count) > 0
            touched[0] = True
            for component in range(1, count):
                if not touched[component]:
                    pixels = stats[component, cv2.CC_STAT_AREA] * (1080 / size[0]) ** 2
                    if pixels > 120:
                        blobs += 1
        self.delivery_records.append({"frame": index, "pop_weight": round(float(weight), 4),
                                      "over_frame_ref_px": over, "semi_ref_px": semi,
                                      "floating_blob_count_proxy": blobs})

    def _delivery_summary(self):
        rows = self.delivery_records
        if not rows:
            return {"status": "unmeasured", "reason": "未采集交付尺寸蒙版"}
        flicker = []
        for prev, row, after in zip(rows, rows[1:], rows[2:]):
            if min(prev["pop_weight"], row["pop_weight"], after["pop_weight"]) < .9:
                continue
            a, b, c = prev["over_frame_ref_px"], row["over_frame_ref_px"], after["over_frame_ref_px"]
            if min(a, c) >= 300 and b < .6 * min(a, c):
                flicker.append(row["frame"])
            elif b >= 300 and b * .6 > max(a, c) and b - max(a, c) >= 300:
                flicker.append(row["frame"])
        preview = {row["frame"]: row for row in self.visible_records}
        drift = []
        for row in rows:
            prior = preview.get(row["frame"])
            if prior is None or row["pop_weight"] <= .9:
                continue
            a, b = prior["overlap_ref_px"], row["over_frame_ref_px"]
            if max(a, b) >= 2000:
                drift.append(abs(a - b) / max(a, b))
        drift_p95 = round(float(np.percentile(drift, 95)), 3) if drift else None
        blob_frames = [row["frame"] for row in rows if row["floating_blob_count_proxy"]]
        alerts = []
        if len(flicker) > 2:
            alerts.append("delivery_pop_flicker_frames>2")
        if drift_p95 is not None and drift_p95 > .2:
            alerts.append("preview_delivery_drift_p95>0.2")
        if blob_frames:
            alerts.append("floating_blob_proxy")
        return {"status": "needs_review" if alerts else "measured_pass", "alerts": alerts,
                "frames_audited": len(rows), "pop_flicker_frames": flicker,
                "floating_blob_frames_proxy": blob_frames, "preview_delivery_drift_p95": drift_p95,
                "area_and_softness": "native_delivery", "blob_topology": "long_side_960_proxy",
                "frames": rows}

    def _visible_summary(self, count, fps):
        records = self.visible_records
        flicker = []
        for i in range(1, len(records) - 1):
            prev, row, next_ = (records[j] for j in (i - 1, i, i + 1))
            if min(prev["pop_weight"], row["pop_weight"], next_["pop_weight"]) < .9:
                continue
            a, c, b = prev["overlap_ref_px"], row["overlap_ref_px"], next_["overlap_ref_px"]
            if min(a, b) >= 300 and c < .6 * min(a, b):
                flicker.append({"frame": i, "kind": "dip", "overlap_ref_px": c})
            elif c >= 300 and c * .6 > max(a, b) and c - max(a, b) >= 300:
                flicker.append({"frame": i, "kind": "spike", "overlap_ref_px": c})
        flagged = {item["frame"] for item in self.flags}
        flagged.update(item["frame"] for item in flicker)
        flagged.update(row["frame"] for row in self.motion_checks if row["flagged"])
        visible_flagged = sorted(row["frame"] for row in records if row["visible"] and row["frame"] in flagged)
        win = min(count, max(1, round(fps)))
        worst = None
        for start in range(count - win + 1):
            selected = records[start:start + win]
            visible = sum(row["visible"] for row in selected)
            if not visible:
                continue
            bad = sum(row["visible"] and row["frame"] in flagged for row in selected)
            ratio = bad / visible
            if worst is None or (ratio, bad) > (worst["flag_ratio"], worst["flagged_frames"]):
                worst = {"start_frame": start, "end_frame": start + win - 1,
                         "visible_frames": visible, "flagged_frames": bad, "flag_ratio": round(ratio, 4)}
        return {"rules_version": "1.1-visible-v1", "visible_frames": sum(row["visible"] for row in records),
                "visible_flagged_frames": visible_flagged, "pop_flicker": flicker,
                "worst_second": worst,
                "gate_removed_ref_px_total": sum(row["gate_removed_ref_px"] for row in records),
                "haze_reduced_ref_px_total": sum(row["haze_reduced_ref_px"] for row in records),
                "frames": records}

    def _record(self, index, key, error, tolerance):
        self.metrics[key].append(error)
        if error > tolerance:
            self.flags.append({"frame": index, "check": key, "value": round(error, 3), "threshold": tolerance})

    def before_encode(self, index, alpha, masks, image=None):
        h, w = alpha.shape
        scale = min(1.0, 384 / max(h, w))
        a = cv2.resize(alpha, (max(2, round(w * scale)), max(2, round(h * scale))), interpolation=cv2.INTER_AREA)
        body = (a >= 128).astype("uint8")
        kernel = np.ones((3, 3), np.uint8)
        outline = cv2.morphologyEx(body, cv2.MORPH_GRADIENT, kernel) > 0
        if self.profile != "general" and np.any(outline):
            # Roughness proxy: short spikes or gaps lost by a 3x3 open/close on the same contour.
            opened = cv2.morphologyEx(body, cv2.MORPH_OPEN, kernel)
            closed = cv2.morphologyEx(body, cv2.MORPH_CLOSE, kernel)
            error = float(np.count_nonzero((opened != closed) & outline) / np.count_nonzero(outline))
            self._record(index, "hard_edge", error, .22)
        area = float(body.mean())
        if self.previous_area is not None:
            change = abs(area - self.previous_area) / max(.01, area, self.previous_area)
            self._record(index, "continuity", change, .28)
        self.previous_area = area
        if image is not None:
            self.motion_check(index, image, body, outline)
        for name, missing in (("details", True), ("holes", False)):
            roi = masks.get(name)
            if roi is None or not np.any(roi >= 128):
                continue
            selected = alpha[roi >= 128]
            bad = selected < 128 if missing else selected > 127
            self._record(index, "fine_parts" if missing else "holes", float(bad.mean()), .12)

    def motion_check(self, index, image, body, outline):
        from .motion import is_cut
        h, w = body.shape
        gray = cv2.cvtColor(cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if gray.dtype != np.uint8:
            gray = ((gray.astype("uint32") + 128) // 257).astype("uint8")
        previous, self.previous_boundary = self.previous_boundary, (gray, body, outline)
        if previous is None:
            return
        prior, prior_body, prior_outline = previous
        union = (body | prior_body).astype("uint8")
        left, top, rw, rh = cv2.boundingRect(union)
        if min(rw, rh) < 12 or is_cut(prior, gray):
            self.motion_unavailable += 1
            return
        margin = 12
        rows = slice(max(0, top-margin), min(h, top+rh+margin))
        cols = slice(max(0, left-margin), min(w, left+rw+margin))
        old_gray = prior[rows, cols].astype("float32")
        new_gray = gray[rows, cols].astype("float32")
        window = cv2.createHanningWindow(old_gray.shape[::-1], cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(old_gray, new_gray, window)
        if response < .24 or max(abs(dx), abs(dy)) > .12 * max(h, w):
            self.motion_unavailable += 1
            return
        transform = np.float32([[1, 0, dx], [0, 1, dy]])
        aligned = cv2.warpAffine(prior_body, transform, (w, h), flags=cv2.INTER_NEAREST)
        previous_edge = cv2.warpAffine(prior_outline.astype("uint8"), transform, (w, h)).astype(bool)
        band = cv2.dilate((previous_edge | outline).astype("uint8"), np.ones((5, 5), np.uint8)) > 0
        if not np.any(band):
            self.motion_unavailable += 1
            return
        difference = float(np.mean(aligned[band] != body[band]))
        self.motion_checks.append({"frame": index, "value": round(difference, 4),
                                   "threshold": .26, "flagged": difference > .26,
                                   "confidence": round(response, 3)})

    def audit_mp4(self, path, expected_frames, width, height, logos, fps=24):
        from .media import decode_bgr8
        count = 0
        with decode_bgr8(path, width, height) as read:
            while True:
                ok, frame = read()
                if not ok:
                    break
                if frame.shape[:2] != (height, width) or count >= expected_frames:
                    raise RuntimeError("解码成片的尺寸或帧数与渲染任务不符")
                error = logos.scan(count, frame)
                if error is not None:
                    self._record(count, "logo", error, 12.)
                count += 1
        if count != expected_frames:
            raise RuntimeError(f"最终 MP4 只能解码 {count} 帧，预期 {expected_frames} 帧")
        return self.summary(count, logos, fps)

    def summary(self, count, logos, fps=24):
        summary = {}
        for name, values in self.metrics.items():
            summary[name] = ({"frames": len(values), "mean_error": round(float(np.mean(values)), 4),
                              "max_error": round(float(max(values)), 4)} if values else {"frames": 0})
        weights = WEIGHTS[self.profile]
        measured = [name for name, values in self.metrics.items() if values]
        bad = {name: sum(1 for item in self.flags if item["check"] == name) for name in measured}
        score = (sum(weights[name] * (1 - bad[name] / len(self.metrics[name])) for name in measured)
                 / sum(weights[name] for name in measured) * 10 if measured else None)
        available = logos.summary(None)
        for name, results in summary.items():
            if results["frames"]:
                results["status"] = "flagged" if bad[name] else "measured_pass"
            elif name == "logo" and available["not_visible_frames"]:
                results["status"] = "not_visible"
            elif name in ("logo", "fine_parts", "holes"):
                results["status"] = "missing_annotation"
            else:
                results["status"] = "not_measurable"
        measured_weight = round(sum(weights[name] for name in measured), 6)
        visible = self._visible_summary(count, fps)
        delivery = self._delivery_summary()
        return {"profile": self.profile, "rules_version": "1.2",
                "weights": weights, "decoded_frames": count, "metrics": summary,
                "coverage": {"category_weight": 1., "applicable_weight": 1.,
                             "measured_weight": measured_weight, "baseline_ratio": measured_weight,
                             "applicable_ratio": measured_weight},
                "triage_score_10": round(score, 2) if score is not None else None,
                "flag_count": len(self.flags), "flagged": self.flags,
                "motion_boundary": {"rules_version": "1.0-motion-v1",
                                    "measured_frames": len(self.motion_checks),
                                    "unavailable_frames": int(self.motion_unavailable),
                                    "flagged_frames": [row["frame"] for row in self.motion_checks if row["flagged"]],
                                    "measurements": self.motion_checks},
                "viewer_visible": visible,
                "delivery_qc": delivery,
                "status": "needs_review" if self.flags or any(row["flagged"] for row in self.motion_checks)
                or visible["pop_flicker"] or delivery["status"] == "needs_review" else "pending_visual_review"}
