"""CPU compositor: native-size source frames + proxy alpha + resolution-scaled frame overlay."""

import json
from contextlib import ExitStack, contextmanager, suppress
from time import perf_counter
from tempfile import TemporaryDirectory
from .artifacts import RENDER_OUTPUTS, job_lock, publish
import subprocess
from pathlib import Path

from .annotations import read_mask
from .core import load_job, probe_video, sha256
from .products import REGION_KINDS


def overlay_mask(width, height, style):
    """Grayscale frame coverage. Subject pixels replace this frame after pop time."""
    import cv2
    import numpy as np

    mask = np.zeros((height, width), dtype=np.uint8)
    if style == "letterbox":
        band = int(height * (0.20 if height > width else 0.14))
        mask[:band] = 255
        mask[height - band:] = 255
    elif style == "window":
        pad_x, pad_y = int(width * .105), int(height * .115)
        mask[:] = 235
        mask[pad_y:height - pad_y, pad_x:width - pad_x] = 0
        line = max(2, round(min(width, height) * .003))
        cv2.rectangle(mask, (pad_x, pad_y), (width - pad_x - 1, height - pad_y - 1), 255, line)
    else:
        raise ValueError(f"未知样式：{style}")
    return mask


def border_regions(border, tile_rows):
    """Limit blending to columns with nonzero coverage in each row block."""
    import numpy as np
    regions = []
    for top in range(0, border.shape[0], tile_rows):
        bottom = min(top + tile_rows, border.shape[0])
        active = np.any(border[top:bottom], axis=0)
        edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
        regions.extend((slice(top,bottom), slice(left,right)) for left,right in zip(edges[::2],edges[1::2]))
    return regions


def composite(frame, alpha_u8, border_u8, pop_weight, tile_rows=128, frame_color=None, regions=None,
              *, glass=None, glass_opacity=.25, glass_tint=(172, 153, 132), glass_highlights=0.,
              highlight_mask=None, shadow_direction=(.75, 1.), shadow_distance=1., shadow_softness=1.,
              foreground_rgb=None, layers=None, outframe_gate=None):
    import cv2
    import numpy as np
    from .master import encode_light, linearize

    h, w = frame.shape[:2]
    if alpha_u8.shape != (h, w):
        alpha_u8 = cv2.resize(alpha_u8, (w, h), interpolation=cv2.INTER_LINEAR)
    if border_u8.shape != (h, w):
        raise ValueError("画框尺寸与帧尺寸不一致")
    full = float(np.iinfo(frame.dtype).max)
    alpha_full = float(np.iinfo(alpha_u8.dtype).max)
    high = frame.dtype == np.uint16
    effective_alpha = alpha_u8
    if outframe_gate is not None:
        effective_alpha = alpha_u8.astype("float32") * outframe_gate
    glass_mix = None
    if glass is not None and pop_weight > 0:
        glass_mix = glass.astype("float32") / np.iinfo(glass.dtype).max
        effective_alpha = effective_alpha * (1 - glass_mix * (1 - glass_opacity))
    shadow = None
    if frame_color is not None and pop_weight > 0:
        from .studio import projected_shadow
        shadow_alpha = effective_alpha if glass_mix is None else effective_alpha.astype(alpha_u8.dtype)
        shadow = projected_shadow(shadow_alpha, w, h, pop_weight, shadow_direction, shadow_distance, shadow_softness)
    result = frame.copy()
    overlap = 0
    if regions is None:
        regions = border_regions(border_u8, tile_rows)
    for rows, cols in regions:
        border = border_u8[rows, cols]
        alpha = effective_alpha[rows, cols]
        if pop_weight > .5:
            overlap += int(np.count_nonzero((alpha > alpha_full / 2) & (border > 127)))
        original = frame[rows, cols].astype("float32") / full
        subject = original if foreground_rgb is None else foreground_rgb[rows, cols].astype("float32") / full
        if high:
            original = linearize(original)
            subject = linearize(subject) if foreground_rgb is not None else original
        coverage = border.astype("float32")[:, :, None] / 255
        foreground = alpha.astype("float32")[:, :, None] / alpha_full * pop_weight
        if glass_mix is None:
            subject_premul = subject * foreground
        else:
            mix = glass_mix[rows, cols, None]
            raw_alpha = alpha_u8[rows, cols, None].astype("float32") / alpha_full * pop_weight
            if outframe_gate is not None:
                raw_alpha *= outframe_gate[rows, cols, None]
            tint = np.asarray(glass_tint, dtype="float32") / 255
            tint = linearize(tint) if high else tint
            if glass_highlights:
                highlight = (np.maximum(0, original.max(axis=2, keepdims=True) - .55) / .45
                             if highlight_mask is None else highlight_mask[rows, cols, None].astype("float32")
                             / np.iinfo(highlight_mask.dtype).max)
                tint = tint + (1 - tint) * highlight * glass_highlights
            subject_premul = (subject * (1 - mix) + tint * mix * glass_opacity) * raw_alpha
        surface = None
        rendered = original * (1 - coverage) + subject_premul * coverage
        if frame_color is not None:
            surface = frame_color[rows, cols].astype("float32") / 255
            if high:
                surface = linearize(surface)
            if shadow is not None:
                surface *= 1 - shadow[rows, cols, None]
            rendered += surface * coverage * (1 - foreground)
        if layers is not None:
            frame_layer, subject_layer = layers
            fg_a = coverage * foreground
            frame_a = np.divide(coverage * (1 - foreground), 1 - fg_a,
                                out=np.zeros_like(fg_a), where=fg_a < 1.)
            rgb = np.divide(subject_premul, foreground, out=np.zeros_like(subject_premul), where=foreground > 0)
            subject_layer[rows, cols, :3] = np.rint(encode_light(rgb) * 65535).astype("uint16")
            subject_layer[rows, cols, 3:] = np.rint(fg_a * 65535).astype("uint16")
            frame_layer[rows, cols, 3:] = np.rint(frame_a * 65535).astype("uint16")
            if surface is not None:
                frame_layer[rows, cols, :3] = np.rint(encode_light(surface) * 65535).astype("uint16")
        if high:
            rendered = encode_light(rendered)
        result[rows, cols] = np.clip(rendered * full + .5, 0, full).astype(frame.dtype)
    return result, overlap


def render(job_dir, crf=18, *, base_plate=None, logo_fixes=None, logo_review="flagged",
           master=False, handoff=False, assume_bt709=False, corrections=True, cache=True):
    job = Path(job_dir).resolve()
    if logo_review not in ("none", "flagged", "all"):
        raise ValueError("未知 Logo 对照图导出模式")
    if handoff and not master:
        raise ValueError("16 位交接包须与 --master 一起生成")
    with job_lock(job), TemporaryDirectory(dir=job, prefix=".framebreak-render-") as tmp:
        if logo_fixes is None and (job / "logo-fixes.json").is_file():
            logo_fixes = job / "logo-fixes.json"
        options = {"crf": crf, "logo_review": logo_review, "master": master, "handoff": handoff,
                   "assume_bt709": assume_bt709, "corrections": corrections}
        return _render(job, Path(tmp), base_plate, logo_fixes, options, cache)


def region_assets(job_dir, spec, count, size, *, native=False):
    import cv2

    static, sequences = {}, {}
    for name in REGION_KINDS:
        folder = job_dir / f"region-{name}"
        if not folder.exists():
            continue
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        if report.get("source_sha256") != spec["source_sha256"] or report.get("kind") != name:
            raise ValueError(f"{name} 区域与任务或源片不一致")
        if report["static"]:
            static[name] = cv2.resize(read_mask(folder / "static.png", native=native), size, interpolation=cv2.INTER_LINEAR)
        elif report["frames"] == count:
            sequences[name] = folder
        else:
            raise ValueError(f"{name} 区域帧数与源片不一致")
    return static, sequences


@contextmanager
def video_reader(path):
    from .media import decode_bgr8
    info = probe_video(path)
    with decode_bgr8(path, info["width"], info["height"]) as read:
        yield read


@contextmanager
def encoder(command, label):
    with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        def write(frame):
            try:
                proc.stdin.write(memoryview(frame).cast("B"))
            except BrokenPipeError as exc:
                error = proc.stderr.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"{label}编码失败：{error[-2000:]}") from exc

        try:
            yield write
            proc.stdin.close()
            error = proc.stderr.read().decode("utf-8", errors="replace")
            if proc.wait():
                raise RuntimeError(f"{label}编码失败：{error[-2000:]}")
        finally:
            if proc.poll() is None:
                proc.kill()
            with suppress(BrokenPipeError):
                proc.stdin.close()


def encoding_command(output, source, size, info, count, crf, high):
    from .master import prores_options
    from .media import ffmpeg_executable
    w, h = size
    command = [ffmpeg_executable(), "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr48le" if high else "bgr24", "-video_size", f"{w}x{h}",
               "-framerate", info["fps_rational"], "-i", "pipe:0", "-i", str(source),
               "-map", "0:v:0", "-map", "1:a?"]
    if high:
        command += prores_options()
    else:
        command += ["-c:v", "libx264", "-threads", "4", "-preset", "medium", "-crf", str(crf),
                    "-pix_fmt", "yuv420p",
                    "-vf", "scale=out_color_matrix=bt709:out_range=tv,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
                    "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
                    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]
    return command + ["-t", f'{count / info["fps"]:.9f}', str(output)]


def _render(job, stage, base_plate, logo_fixes, options, cache):
    import numpy as np

    from .delivery_review import render_revision, revision
    from .handoff import Handoff
    from .logo import LogoAudit
    from .master import decode_bgr16, source_bits, source_sdr
    from .media import decoded_video_frames
    from .media import timestamp_mode
    from .quality import QualityAudit
    from .shot import Shot, job_masks

    start = perf_counter()
    spec, source = load_job(job)
    source_preflight = None
    if (job / "source-preflight.json").is_file():
        source_preflight = json.loads((job / "source-preflight.json").read_text(encoding="utf-8"))
        if (source_preflight.get("source_sha256") != spec["source_sha256"]
                or source_preflight.get("job_config_sha256") != sha256(job / "job.json")):
            raise ValueError("原片预检报告与当前素材或镜头配置不符，请重新运行 source-preflight")
    matte_report, masks = job_masks(job, spec)
    count = len(masks)
    info = probe_video(source)
    width, height = spec["canvas"]
    fps = info["fps"]
    if abs(info["width"] / info["height"] - width / height) > .03:
        raise ValueError("原片与输出的长宽比不一致")
    high = options["master"]
    color = source_sdr(info, options["assume_bt709"]) if high else None
    if base_plate is not None:
        base_plate = Path(base_plate).expanduser().resolve()
        plate = probe_video(base_plate)
        if ((plate["width"], plate["height"]) != (width, height) or abs(plate["fps"] - fps) > .01
                or plate.get("frames_reported") not in (None, count)):
            raise ValueError("增强底片须与目标画布、源片帧率和蒙版长度一致")
    timebase = timestamp_mode(source)
    if timebase["status"] == "variable":
        raise ValueError("检测到可变帧率；请先转为恒定帧率并核对逐帧映射及音画，再建立任务")
    if base_plate is not None and timestamp_mode(base_plate)["status"] == "variable":
        raise ValueError("增强底片使用可变帧率，须与恒定帧率原片逐帧对齐")
    cache_folder = job / ".framebreak-cache" if cache else None
    shot = Shot(job, spec, masks, info, logo_fixes=logo_fixes, corrections=options["corrections"],
                cache=cache_folder, high=high)
    external = [str(base_plate)] if base_plate is not None else []
    external += (shot.fix_manifest or {}).get("dependencies", []) + shot.track.dependencies
    input_revision = revision(job, external)
    options.update(base_plate=str(base_plate) if base_plate else None, logo_fixes=str(logo_fixes) if logo_fixes else None)
    weights, contact_guard, shot_plan = shot.timing()
    matte_example = read_mask(masks[0], native=True)
    matte_shape = matte_example.shape
    audit = QualityAudit(spec["category"])
    logos = LogoAudit(stage / "logo-review", options["logo_review"])
    master_file, staging = stage / "master.mov", stage / "finished.mp4"
    handoff = Handoff(stage / "handoff", shot.size) if options["handoff"] else None
    compiled = perf_counter()
    peak_overlap, pop_frames = 0, 0
    runs = []
    decode_seconds, compose_seconds, encode_seconds = 0., 0., 0.
    with ExitStack() as stack:
        read = stack.enter_context(decode_bgr16(source, info, color) if high else video_reader(source))
        read_plate = None
        if base_plate is not None:
            read_plate = stack.enter_context(decode_bgr16(base_plate, plate, source_sdr(plate, options["assume_bt709"]))
                                             if high else video_reader(base_plate))
        write_playback = stack.enter_context(encoder(
            encoding_command(staging, source, shot.size, info, count, options["crf"], False), "MP4"))
        write_master = stack.enter_context(encoder(
            encoding_command(master_file, source, shot.size, info, count, options["crf"], True),
            "ProRes 422 HQ（需要 prores_ks 编码器）")) if high else None
        for index, mask in enumerate(masks):
            tick = perf_counter()
            ok, frame = read()
            if not ok:
                raise RuntimeError(f"原片在第 {index} 帧提前结束")
            enhanced = None
            if read_plate is not None:
                ok, enhanced = read_plate()
                if not ok or enhanced.shape[:2] != (height, width):
                    raise RuntimeError(f"增强底片第 {index} 帧缺失或尺寸不符")
            if read_mask(mask, native=True).shape != matte_shape:
                raise ValueError(f"蒙版尺寸在第 {index} 帧发生变化")
            decode_seconds += perf_counter() - tick
            tick = perf_counter()
            layers = handoff.layers() if handoff is not None else None
            composed, overlap, alpha, auxiliary, reference, protection, border, _, repaired = shot.compose(
                index, frame, enhanced, layers=layers)
            def u8(image):
                if image is None or image.dtype == np.uint8:
                    return image
                return ((image.astype("uint32") + 128) // 257).astype("uint8")
            playback = u8(composed)
            png_alpha = u8(alpha)
            auxiliary_u8 = {key: u8(value) for key, value in auxiliary.items()}
            audit.before_encode(index, png_alpha, auxiliary_u8, frame)
            audit.visible_frame(index, shot.last_visible_alpha, border, weights[index], shot.last_gate, fps)
            audit.delivery_frame(index, shot.last_visible_alpha, border, weights[index],
                                 auxiliary.get("glass"), shot.options.get("glass_opacity", .25))
            logos.capture(index, u8(reference), playback, protection, border == 0, png_alpha,
                          auxiliary_u8.get("glass"), weights[index], repaired=repaired)
            if handoff is not None:
                handoff.write(index, layers, alpha)
            peak_overlap = max(peak_overlap, overlap)
            if overlap > width * height * .001:
                pop_frames += 1
                if runs and runs[-1][1] == index - 1:
                    runs[-1][1] = index
                else:
                    runs.append([index, index])
            compose_seconds += perf_counter() - tick
            tick = perf_counter()
            write_playback(playback)
            if write_master is not None:
                write_master(composed)
            encode_seconds += perf_counter() - tick
        if read()[0] or (read_plate is not None and read_plate()[0]):
            raise RuntimeError("原片或增强底片帧数超过蒙版帧数")
    encoded = perf_counter()
    result = probe_video(staging)
    validate_output(result, shot.size, count, fps, info)
    master_probe = probe_video(master_file) if high else None
    if high:
        validate_output(master_probe, shot.size, count, fps, info)
        stream = master_probe["video_stream"]
        expected = {"pix_fmt": "yuv422p10le", "color_space": "bt709", "color_range": "tv",
                    "color_primaries": "bt709", "color_transfer": "bt709"}
        mismatch = {k: stream.get(k) for k, v in expected.items() if stream.get(k) != v}
        if mismatch:
            raise RuntimeError(f"ProRes 母版像素格式或色彩校验失败：{mismatch}")
        if decoded_video_frames(master_file) != count:
            raise RuntimeError("ProRes 母版解码帧数校验失败")
    qa = audit.audit_mp4(staging, count, width, height, logos, fps)
    resolution = {"source": [info["width"], info["height"]], "matte": list(reversed(matte_shape)),
                  "delivery": [width, height], "base_plate": [width, height] if base_plate else None}
    report = {"source_frames": count, "output": "finished.mp4", "output_probe": result, "source_probe": info,
              "timestamps": timebase, "source_sha256": spec["source_sha256"],
              "matte_source": matte_report.get("model", "unrecorded"),
              "matte_provenance": {k: matte_report[k] for k in ("origin", "rights", "revision", "license", "proxy",
                                                                "weight_sha256") if k in matte_report},
              "use": spec.get("use", "research"), "pop_mode": shot.options.get("pop_mode", "timed"),
              "first_touch_frame": contact_guard["first_touch_frame"], "contact_guard": contact_guard,
              "shot_preflight": shot_plan, "region_masks": sorted(shot.static.keys() | shot.sequences.keys()),
              "source_preflight": {"status": "not_run"} if source_preflight is None else source_preflight,
              "outframe_visibility": {"anchor": shot.options.get("outframe_anchor", True),
                                      "haze": shot.options.get("outframe_haze", True),
                                      "border_temporal_median": shot.options.get("border_temporal_median", False)},
              "protected_boxes": len(shot.options.get("protect_boxes", [])),
              "base_plate_sha256": sha256(base_plate) if base_plate else None, "resolution": resolution,
              "logo_review": logos.summary(shot.fix_manifest), "logo_tracking": shot.track.report,
              "matte_edits": {"edited_frames": sorted(shot.edits.operations), "stops": shot.edits.stops,
                              "propagation_rollbacks": list(shot.repair_rollbacks.values()),
                              "post_repair_median_frames": sorted(shot.post_repair_median_frames)},
              "quality_audit": qa, "output_sha256": sha256(staging), "input_revision": input_revision,
              "external_dependencies": sorted(set(external)), "render_options": options,
              "render_revision": render_revision(input_revision, options), "pop_frame_ranges": runs,
              "peak_border_overlap_px": peak_overlap, "pop_frames": pop_frames,
              "pop_duration_sec": round(pop_frames / fps, 3),
              "mechanical_pass": bool(pop_frames > 0 and peak_overlap > 0), "visual_review": "pending",
              "native_pixel_capture": (info["width"], info["height"]) == (width, height),
              "precision": {"source_bits": source_bits(info["video_stream"]), "matte_bits": matte_example.itemsize * 8,
                            "processing_bits": 16 if high else 8, "blend": "bt709-linear" if high else "v0.6-code-values",
                            "input_color": color, "playback_color_assumption": "BT.709"},
              "performance": {"preparation_seconds": round(compiled-start, 4), "decode_seconds": round(decode_seconds, 4),
                              "composition_and_qc_seconds": round(compose_seconds, 4),
                              "encoder_write_seconds": round(encode_seconds, 4),
                              "render_wall_seconds": round(encoded-compiled, 4),
                              "output_validation_seconds": round(perf_counter()-encoded, 4),
                              "corrected_matte_cache_hits": shot.edits.hits, "peak_gpu_memory_bytes": None},
              "warning": "最终细节应按源片、蒙版和交付画布的实际尺寸复核"}
    if high:
        report["master"] = {"path": master_file.name, "probe": master_probe, "sha256": sha256(master_file)}
    if handoff is not None:
        report["handoff"] = handoff.finish(report)
    if revision(job, external) != input_revision:
        raise RuntimeError("渲染期间输入发生变化，保留上次输出，请重新渲染")
    (stage / "render-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    publish(job, stage, RENDER_OUTPUTS)
    return report


def validate_output(info, size, count, fps, source):
    if (info["width"], info["height"]) != size or info["frames_reported"] not in (None, count):
        raise RuntimeError("成片尺寸或帧数校验失败")
    if abs(info["fps"] - fps) > .001:
        raise RuntimeError("成片帧率校验失败")
    if source["audio_tracks"] is not None and info["audio_tracks"] is not None:
        if len(info["audio_tracks"]) != len(source["audio_tracks"]):
            raise RuntimeError("成片音轨数量与原片不一致")
        for track in info["audio_tracks"]:
            if track.get("duration") and abs(float(track["duration"]) - count / fps) > 1 / fps + .03:
                raise RuntimeError("音轨时长与画面相差超过一帧")
