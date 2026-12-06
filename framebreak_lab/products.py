"""Product presets, shot settings and matte provenance for FrameBreak Lab."""

import math


BIREFNET_REPO = "ZhengPeng7/BiRefNet"
BIREFNET_REVISION = "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"
USE_MODES = ("research", "commercial")
POP_MODES = ("timed", "border-touch", "frame-range")
REGION_KINDS = ("glass", "protect", "details", "holes", "occlusion", "glass-highlights")

PRESETS = {
    "car": (
        "studio", "border-touch", 0.26,
        "三分之四前侧低机位，车头朝镜头，给车头的运动路线留空间。保持车标、轮毂、车灯和车窗结构。",
        "单镜头。前半段车在画面中移动，随后车头斜向接近镜头，末段稳定收尾。避免跳切、换车和过度反光。"
        "优先拍车头或侧前方，透过车窗的背景需要单独蒙版。",
    ),
    "watch": (
        "studio", "frame-range", 0.12,
        "腕表三分之四视角，表盘清楚，表镜反光不遮表针。腕戴款先决定保留手腕或仅保留腕表。",
        "单镜头。转台慢转或镜头缓慢推近，表冠或表壳边缘沿预定方向触框，末段停留展示。"
        "锁定表盘字样、刻度、表针位置及表带材质；可保留用于展示的手腕。",
    ),
    "electronics": (
        "phone", "frame-range", 0.12,
        "产品三分之四视角，屏幕和品牌字样清楚，给机身一角留出移动空间。明确是否保留展示者的手。",
        "单镜头。用推镜、缓慢旋转或手持移近展示，机身角先触框，停留展示。"
        "锁定接口、按键、屏幕 UI 和文字，屏幕通常按实心显示面处理，玻璃反光单独评估。",
    ),
}


def template(category):
    style, pop_mode, opacity, first, block_a = PRESETS[category]
    return {
        "style": style, "pop_mode": pop_mode, "start_frame": None, "end_frame": None,
        "glass_opacity": opacity, "glass_tint_rgb": [132, 153, 172],
        "subject_box": None, "subject_point": None, "protect_boxes": [],
        "first_frame": first, "block_a": block_a,
    }


def normalized_coords(value, name, size):
    try:
        if isinstance(value, str):
            value = value.split(",")
        coords = [float(number) for number in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 需要 {size} 个 0–1 坐标") from exc
    if len(coords) != size or not all(math.isfinite(n) and 0 <= n <= 1 for n in coords):
        raise ValueError(f"{name} 需要 {size} 个 0–1 坐标")
    if size == 4 and (coords[2] <= coords[0] or coords[3] <= coords[1]):
        raise ValueError(f"{name} 按左,上,右,下填写，且必须有非零面积")
    return coords


def pixel_box(box, width, height):
    left, top, right, bottom = box
    return (int(left * width), int(top * height), math.ceil(right * width), math.ceil(bottom * height))


def shot_settings(category, incoming, info, pop_at):
    """Resolve defaults and validate shot parameters before creating a job."""
    if not isinstance(incoming, dict):
        raise ValueError("镜头设置须为 JSON 对象")
    defaults = template(category) if category in PRESETS else {
        "style": "letterbox", "pop_mode": "timed", "start_frame": None, "end_frame": None,
        "glass_opacity": .25, "glass_tint_rgb": [132, 153, 172],
        "subject_box": None, "subject_point": None, "protect_boxes": [],
        "first_frame": "", "block_a": "",
    }
    defaults.update(frame_keyframes=[], open_with_pop=False, glass_highlights=0.,
                    outframe_anchor=True, outframe_haze=True, border_temporal_median=False,
                    propagated_flicker_guard=True,
                    shadow_direction=[.75, 1.], shadow_distance=1., shadow_softness=1.)
    unknown = incoming.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"未知镜头设置：{', '.join(sorted(unknown))}")
    spec = {**defaults, **incoming}
    if spec["subject_box"] is not None:
        spec["subject_box"] = normalized_coords(spec["subject_box"], "主体框", 4)
    if spec["subject_point"] is not None:
        spec["subject_point"] = normalized_coords(spec["subject_point"], "主体点", 2)
        if spec["subject_box"]:
            x, y = spec["subject_point"]
            left, top, right, bottom = spec["subject_box"]
            if not (left <= x <= right and top <= y <= bottom):
                raise ValueError("主体点须在主体框内")
    if not isinstance(spec["protect_boxes"], list):
        raise ValueError("protect_boxes 须为矩形列表")
    spec["protect_boxes"] = [normalized_coords(box, "保护区", 4) for box in spec["protect_boxes"]]
    opacity = spec["glass_opacity"]
    tint = spec["glass_tint_rgb"]
    if not isinstance(opacity, (int, float)) or not 0 <= opacity <= 1:
        raise ValueError("玻璃色层不透明度须在 0–1 内")
    if not isinstance(tint, list) or len(tint) != 3 or any(type(n) is not int or not 0 <= n <= 255 for n in tint):
        raise ValueError("玻璃色调须是 3 个 0–255 的 RGB 整数")
    start, end = spec["start_frame"], spec["end_frame"]
    if (start is not None or end is not None) and "pop_mode" not in incoming:
        spec["pop_mode"] = "frame-range"
    if pop_at is not None and "pop_mode" not in incoming and start is None and end is None:
        spec["pop_mode"] = "timed"
    if spec["pop_mode"] not in POP_MODES:
        raise ValueError("未知出框模式")
    if spec["pop_mode"] == "frame-range":
        if pop_at is not None:
            raise ValueError("帧区间模式使用 start_frame 和 end_frame，秒数起点用于 timed 模式")
        last = (info["frames_reported"] or max(1, round(info["duration"] * info["fps"]))) - 1
        start = round(last * .40) if start is None else start
        end = round(last * .88) if end is None else end
        if type(start) is not int or type(end) is not int or not 0 <= start <= end <= last:
            raise ValueError(f"出框帧区间须在 0–{last} 内，起点不能大于终点")
        spec["start_frame"], spec["end_frame"] = start, end
    elif start is not None or end is not None or (spec["pop_mode"] == "border-touch" and pop_at is not None):
        raise ValueError("帧区间和秒数起点须与出框模式对应")
    from .geometry import validate_keyframes
    spec["frame_keyframes"] = validate_keyframes(spec["frame_keyframes"])
    if type(spec["open_with_pop"]) is not bool:
        raise ValueError("open_with_pop 须为 true 或 false")
    for key in ("outframe_anchor", "outframe_haze", "border_temporal_median", "propagated_flicker_guard"):
        if type(spec[key]) is not bool:
            raise ValueError(f"{key} 须为 true 或 false")
    for name, low, high in (("glass_highlights", 0, 1), ("shadow_distance", 0, 4),
                            ("shadow_softness", .1, 4)):
        value = spec[name]
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"{name} 须在 {low}–{high} 内")
    direction = spec["shadow_direction"]
    if (not isinstance(direction, list) or len(direction) != 2
            or any(type(n) not in (float, int) or not -1 <= n <= 1 for n in direction)):
        raise ValueError("shadow_direction 须为两项 −1–1 坐标")
    if info.get("frames_reported") and any(key["frame"] >= info["frames_reported"]
                                          for key in spec["frame_keyframes"]):
        raise ValueError("画框关键帧超出源片")
    return spec


def require_research(spec, model):
    if spec.get("use") == "commercial":
        raise ValueError(f"商业任务请使用锁版 BiRefNet 或导入具备使用权限的逐帧蒙版；当前入口使用 {model}")


def validate_matte_use(spec, report):
    if spec.get("use") != "commercial":
        return
    if (report.get("model") == BIREFNET_REPO and report.get("revision") == BIREFNET_REVISION
            and report.get("license") == "MIT"):
        return
    if report.get("model") == "external-alpha" and str(report.get("rights") or "").strip():
        return
    raise ValueError("商业任务须使用锁版 BiRefNet 蒙版或登记商用权限的外部蒙版")
