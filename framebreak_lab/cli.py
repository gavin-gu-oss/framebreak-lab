"""Command-line entry point for multi-format frame-break shots."""

import argparse
import json
from pathlib import Path

from . import __version__
from .core import CATEGORIES, FORMATS, JOBS, STYLES, inspect, prepare
from .products import POP_MODES, PRESETS, REGION_KINDS, USE_MODES, template


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m framebreak_lab", description="多画幅裸眼 3D 破框制作")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    create = sub.add_parser("init", help="从无边框 MP4 建立任务")
    create.add_argument("job_id")
    create.add_argument("source")
    create.add_argument("--category", choices=CATEGORIES, required=True)
    create.add_argument("--format", choices=FORMATS, required=True)
    create.add_argument("--style", choices=STYLES)
    create.add_argument("--pop-at", type=float, default=None, help="主体开始越框的秒数")
    create.add_argument("--pop-mode", choices=POP_MODES)
    create.add_argument("--start-frame", type=int, help="出框区间首帧，从 0 编号")
    create.add_argument("--end-frame", type=int, help="出框区间末帧，包含本帧")
    create.add_argument("--use", choices=USE_MODES, default="research")
    create.add_argument("--settings", type=Path, help="品类模板或自定义镜头 JSON")
    create.add_argument("--subject-box", help="首帧主体框，归一化左,上,右,下")
    create.add_argument("--subject-point", help="首帧主体点，归一化 x,y")
    create.add_argument("--jobs", type=Path, default=JOBS)

    status = sub.add_parser("status", help="检查任务、蒙版和输出；不调用 GPU")
    status.add_argument("job_dir", type=Path)

    make_template = sub.add_parser("template", help="输出可用于 init 的品类模板和提示词")
    make_template.add_argument("category", choices=PRESETS)

    matte = sub.add_parser("matte", help="用 BiRefNet + MatAnyone2 连续抠图（需要 CUDA）")
    matte.add_argument("job_dir", type=Path)
    matte.add_argument("--first-mask", type=Path, help="人工首帧黑白蒙版；多主体时推荐使用")
    matte.add_argument("--max-side", type=int, default=1280, choices=(960, 1280, 1920),
                       help="模型代理画面的长边；4K 高细节可试 1920，显存需求更高")
    matte.add_argument("--overwrite-mattes", action="store_true")

    biref = sub.add_parser("matte-birefnet", help="锁版 MIT BiRefNet 逐帧抠图并稳定边缘")
    biref.add_argument("job_dir", type=Path)
    biref.add_argument("--first-mask", type=Path, help="人工标注首帧；优先于主体框和点")
    biref.add_argument("--max-side", type=int, default=1280, choices=(960, 1280, 1920))
    biref.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    biref.add_argument("--overwrite-mattes", action="store_true")

    cpu = sub.add_parser("matte-cpu", help="用本地 IS-Net ONNX 在 CPU 上逐帧抠图")
    cpu.add_argument("job_dir", type=Path)
    cpu.add_argument("--weights", type=Path, required=True)
    cpu.add_argument("--overwrite-mattes", action="store_true")

    masks = sub.add_parser("import-mattes", help="导入已有逐帧灰度 PNG，登记来源")
    masks.add_argument("job_dir", type=Path)
    masks.add_argument("directory", type=Path)
    masks.add_argument("--origin", required=True)
    masks.add_argument("--rights", help="商业任务外部蒙版的使用权记录")
    masks.add_argument("--overwrite-mattes", action="store_true")

    regions = sub.add_parser("import-regions", help="导入玻璃、文字保护、细部或镂空的区域蒙版")
    regions.add_argument("job_dir", type=Path)
    regions.add_argument("kind", choices=REGION_KINDS)
    regions.add_argument("source", type=Path, help="单张灰度 PNG 或逐帧 PNG 目录")
    regions.add_argument("--overwrite", action="store_true")

    finish = sub.add_parser("render", help="在原始宽高逐帧合成并输出 H.264 MP4")
    finish.add_argument("job_dir", type=Path)
    finish.add_argument("--crf", type=int, choices=range(14, 24), metavar="14..23", default=18)
    finish.add_argument("--base-plate", type=Path, help="与原片构图、帧率、逐帧时间一致的同尺寸增强底片")
    finish.add_argument("--logo-fixes", type=Path, help="按帧指定原片回贴或 PNG 贴片的 JSON")
    finish.add_argument("--logo-review", choices=("flagged", "all", "none"), default="flagged",
                        help="导出疑似异常及修复帧、所有标注帧或仅报告")

    sign = sub.add_parser("review-logo", help="为当前成片记录 Logo 审片结论")
    sign.add_argument("job_dir", type=Path)
    sign.add_argument("--decision", choices=("pass", "revise"), required=True)
    sign.add_argument("--reviewer", required=True)
    sign.add_argument("--note", required=True)

    finish.add_argument("--master", action="store_true", help="同时输出 10 位 SDR ProRes 422 HQ")
    finish.add_argument("--handoff", action="store_true", help="导出 16 位 PNG 交接层，需要 --master")
    finish.add_argument("--assume-bt709", action="store_true", help="明确确认无标记母版输入为 BT.709 SDR")
    finish.add_argument("--no-corrections", action="store_true", help="临时跳过蒙版精修层")
    finish.add_argument("--no-cache", action="store_true", help="关闭精修蒙版缓存")

    pre = sub.add_parser("preflight", help="检查媒体时间戳并测算出框分镜")
    pre.add_argument("job_dir", type=Path)
    pre.add_argument("--panel", type=Path, help="输出分镜 PNG")
    pre.add_argument("--alternate", type=Path, help="追加另一组镜头配置 JSON 作对照")

    source_pre = sub.add_parser("source-preflight", help="抠图前用锁版 BiRefNet 检查原片构图、节奏、动作与曝光")
    source_pre.add_argument("job_dir", type=Path)
    source_pre.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    source_pre.add_argument("--max-side", type=int, choices=(480, 960, 1280), default=960)
    source_pre.add_argument("--sample-fps", type=int, choices=range(1, 9), default=2)
    source_pre.add_argument("--depth-dir", type=Path, help="可选：按采样帧号保存的相对逆景深 NPY 目录")
    source_pre.add_argument("--depth-rights", help="商业任务外部景深图使用权记录")

    move = sub.add_parser("design", help="修改画框关键帧、时序或玻璃及阴影设置")
    move.add_argument("job_dir", type=Path)
    move.add_argument("settings", type=Path)

    edit = sub.add_parser("edit-matte", help="追加或撤销一次精修动作")
    edit.add_argument("job_dir", type=Path)
    edit.add_argument("action", type=Path)

    review = sub.add_parser("review", help="启动本地同步逐帧审片")
    review.add_argument("job_dir", type=Path)
    review.add_argument("--port", type=int, default=0)

    delivery = sub.add_parser("review-delivery", help="独立记录整片验收或返修")
    delivery.add_argument("job_dir", type=Path)
    delivery.add_argument("--decision", choices=("pass", "revise"), required=True)
    delivery.add_argument("--reviewer", required=True)
    delivery.add_argument("--note", required=True)

    reassemble = sub.add_parser("reassemble", help="用 16 位交接层独立重组代表帧")
    reassemble.add_argument("handoff", type=Path)
    reassemble.add_argument("frame", type=int)
    reassemble.add_argument("output", type=Path)

    doctor = sub.add_parser("doctor", help="检查 CPU、编码器和可选 CUDA 能力")
    doctor.add_argument("--gpu", action="store_true")

    conform = sub.add_parser("conform", help="转换恒定帧率并保存逐帧时间戳映射")
    conform.add_argument("source", type=Path)
    conform.add_argument("destination", type=Path, help="一个新目录")
    conform.add_argument("--fps", required=True, help="例如 24 或 30000/1001")
    conform.add_argument("--assume-bt709", action="store_true")
    qa = sub.add_parser("quality-note", help="为指定报警或不适用项目记录人工判断")
    qa.add_argument("job_dir", type=Path)
    qa.add_argument("--decision", choices=("not_applicable", "false_positive"), required=True)
    qa.add_argument("--check", required=True)
    qa.add_argument("--reviewer", required=True)
    qa.add_argument("--note", required=True)
    qa.add_argument("--frame", type=int)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "init":
            settings = json.loads(args.settings.read_text(encoding="utf-8")) if args.settings else {}
            if not isinstance(settings, dict):
                raise ValueError("镜头设置须为 JSON 对象")
            for name in ("pop_mode", "start_frame", "end_frame", "subject_box", "subject_point"):
                value = getattr(args, name)
                if value is not None:
                    settings[name] = value
            if args.pop_at is not None and args.pop_mode is None:
                settings.update(pop_mode="timed", start_frame=None, end_frame=None)
            out = prepare(args.job_id, args.source, args.category, args.format, args.style, args.pop_at, args.jobs,
                          use=args.use, settings=settings)
            print(json.dumps({"created": str(out), "status": inspect(out)}, ensure_ascii=False, indent=2))
        elif args.cmd == "template":
            print(json.dumps(template(args.category), ensure_ascii=False, indent=2))
        elif args.cmd == "status":
            print(json.dumps(inspect(args.job_dir), ensure_ascii=False, indent=2))
        elif args.cmd == "matte-cpu":
            from .cpu_matte import infer_cpu
            print(json.dumps(infer_cpu(args.job_dir, args.weights, args.overwrite_mattes), ensure_ascii=False, indent=2))
        elif args.cmd == "import-mattes":
            from .annotations import import_masks
            print(json.dumps(import_masks(args.job_dir, args.directory, args.origin, args.overwrite_mattes, rights=args.rights),
                             ensure_ascii=False, indent=2))
        elif args.cmd == "import-regions":
            from .annotations import import_regions
            print(json.dumps(import_regions(args.job_dir, args.kind, args.source, args.overwrite),
                             ensure_ascii=False, indent=2))
        elif args.cmd == "matte-birefnet":
            from .birefnet import infer_birefnet
            print(json.dumps(infer_birefnet(args.job_dir, args.first_mask, args.max_side, args.device,
                                           args.overwrite_mattes), ensure_ascii=False, indent=2))
        elif args.cmd == "matte":
            from .matting import create_mattes
            print(json.dumps(create_mattes(args.job_dir, args.first_mask, args.max_side, args.overwrite_mattes),
                             ensure_ascii=False, indent=2))
        elif args.cmd == "review-logo":
            from .logo import sign_logo
            print(json.dumps(sign_logo(args.job_dir, args.decision, args.reviewer, args.note),
                             ensure_ascii=False, indent=2))
        elif args.cmd == "review":
            from .review import serve_review
            serve_review(args.job_dir, args.port)
        elif args.cmd == "conform":
            from .conform import conform
            print(json.dumps(conform(args.source, args.destination, args.fps, args.assume_bt709),
                             ensure_ascii=False, indent=2))
        elif args.cmd == "doctor":
            from .environment import doctor
            print(json.dumps(doctor(args.gpu), ensure_ascii=False, indent=2))
        elif args.cmd == "reassemble":
            from .handoff import reassemble
            print(json.dumps(reassemble(args.handoff, args.frame, args.output), ensure_ascii=False, indent=2))
        elif args.cmd == "quality-note":
            from .quality_review import record
            print(json.dumps(record(args.job_dir, args.decision, args.check, args.reviewer,
                                    args.note, args.frame), ensure_ascii=False, indent=2))
        elif args.cmd == "review-delivery":
            from .delivery_review import sign_delivery
            print(json.dumps(sign_delivery(args.job_dir, args.decision, args.reviewer, args.note),
                             ensure_ascii=False, indent=2))
        elif args.cmd == "edit-matte":
            from .matte_edits import update_edits
            print(json.dumps(update_edits(args.job_dir, json.loads(args.action.read_text(encoding="utf-8")),
                                         root=args.action.parent), ensure_ascii=False, indent=2))
        elif args.cmd == "preflight":
            from .shot import preflight
            alternate = json.loads(args.alternate.read_text(encoding="utf-8")) if args.alternate else None
            print(json.dumps(preflight(args.job_dir, args.panel, alternate), ensure_ascii=False, indent=2))
        elif args.cmd == "source-preflight":
            from .source_check import preflight_source
            print(json.dumps(preflight_source(args.job_dir, device=args.device, max_side=args.max_side,
                                              sample_fps=args.sample_fps, depth_dir=args.depth_dir,
                                              depth_rights=args.depth_rights), ensure_ascii=False, indent=2))
        elif args.cmd == "design":
            from .shot import design
            print(json.dumps(design(args.job_dir, json.loads(args.settings.read_text(encoding="utf-8"))),
                             ensure_ascii=False, indent=2))
        else:
            from .compositor import render
            print(json.dumps(render(args.job_dir, args.crf, base_plate=args.base_plate, logo_fixes=args.logo_fixes,
                                    logo_review=args.logo_review, master=args.master, handoff=args.handoff,
                                    assume_bt709=args.assume_bt709, corrections=not args.no_corrections,
                                    cache=not args.no_cache), ensure_ascii=False, indent=2))
        return 0
    except (ImportError, OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(2, f"错误：{exc}\n")
