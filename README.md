# FrameBreak Lab 1.0.0 RC3

**1.0.0 RC3** 对照 OutFrame 4.19，新增抠图前素材预检、交付画布上的有效蒙版质检，以及自动传播修笔的闪烁回退。保留 RC2 的移动画框、主体连接保护与观众可见质检。详见 [4.19 对照与验证](docs/OUTFRAME_419_RC3.md)、[4.18 对照和边界](docs/OUTFRAME_ADOPTION.md) 与 [使用说明](docs/V1_WORKFLOW.md)。


面向汽车、腕表、数码产品、其他商品和宠物的多画幅破框制作。合成保留原片、画框与主体前景三层，支持现成 Alpha、锁版 BiRefNet 逐帧抠图和研究模式的 MatAnyone2。发布与测试记录见 [CHANGELOG.md](CHANGELOG.md) 和 [docs/PROJECT_RECORD.md](docs/PROJECT_RECORD.md)。

## 输出规格

| 参数 | 宽 × 高 |
| --- | ---: |
| `portrait-1080` | 1080 × 1920 |
| `portrait-4k` | 2160 × 3840 |
| `landscape-1080` | 1920 × 1080 |
| `landscape-4k` | 3840 × 2160 |

片源按目标画幅构图。原生 4K 使用竖屏 2160×3840 或横屏 3840×2160 原片，按实际输出核对蒙版分辨率及边缘质量。历史 2K 任务可用 v0.5.0 回看，按现行规格输出时另建任务。

OutFrame-GG 使用固定的 720×1280 分析画布，交付固定为 1080×1920。FrameBreak Lab 的内部抠图代理按源片比例计算，默认长边上限 1280。源片足够大时，竖屏约 720×1280，横屏约 1280×720。使用外部蒙版时按实际输入尺寸记录。Logo 对照和签收使用各自成片画布，报告分别列出实际 `source`、`matte`、`delivery` 与可选 `base_plate` 尺寸。

## 建立产品任务

需要 Python ≥3.10、FFmpeg、NumPy 和 OpenCV。GPU 路线另需兼容的 PyTorch、Torchvision 及 `requirements.txt` 中的依赖。有 ffprobe 时可获得更完整的视频元数据。

```bash
python -m framebreak_lab template watch > watch-shot.json
python -m framebreak_lab init WATCH-01 /path/to/source.mp4 \
  --category watch --format portrait-1080 --use commercial --settings watch-shot.json \
  --subject-box 0.22,0.16,0.81,0.89 --subject-point 0.56,0.52 \
  --start-frame 24 --end-frame 65
python -m framebreak_lab source-preflight jobs/WATCH-01 --device cpu
```

模板支持 `car`、`watch` 和 `electronics`，带首帧构图和 Block A 动作脚本。汽车默认触框出框。腕表和数码默认使用帧区间，可按推镜、旋转或手持动作调整。帧号从 0 开始，区间包含末帧。`--pop-mode timed --pop-at 2.5` 可改用秒数，`--pop-mode border-touch` 可改用蒙版触框。主体框坐标依次为左、上、右、下，均取 0–1。精确选择表盘、手腕等对象时，可提交人工首帧灰度 PNG。

三种出框方式共用触框保护。程序预读已有蒙版，找出主体与画框的连续接触区间。某次接触被选中出框时，淡入移到触框前，主体离框后再淡出。手动帧区间覆盖接触的一部分时，实际效果可能延伸至该段接触的起止位置。`render-report.json` 的 `contact_guard` 记录初次触框、调整帧号和修复前后的半透明叠框帧数。

## 生成或导入蒙版

- **外部蒙版**适合 AE 人工精修、绿幕和 Blender 原生 Alpha。输入为单通道 8 或 16 位灰度 PNG，从 `00000.png` 连号，与原片逐帧匹配。商业任务用 `--rights` 记录实际使用权限。
- **自动抠图**用 `matte-birefnet` 运行已锁定的 MIT BiRefNet。可指定 `--device cuda` 或 `--device cpu`，用 `--first-mask` 提供人工首帧。推理输出采用现有光流算法做时序稳定。商品小零件、遮挡与半透明细节适合人工审片。
- **研究抠图**用 `--use research` 创建任务，再用 `matte` 运行 MatAnyone2，或用 `matte-cpu --weights …` 运行本地 IS-Net ONNX。历史用法见 [公开样片说明](examples/public_qa/SOURCES.md)，模型条款见 [UPSTREAM.md](UPSTREAM.md)。

```bash
python -m framebreak_lab import-mattes jobs/WATCH-01 /path/to/alpha \
  --origin "AE 逐帧精修" --rights "本镜头的蒙版授权记录"
```

采用自动抠图时，对新任务运行 `python -m framebreak_lab matte-birefnet jobs/WATCH-01`。要替换已有蒙版，加入 `--overwrite-mattes`（自动抠图和导入均支持）。

## 玻璃、标识与终片质检

```bash
python -m framebreak_lab import-regions jobs/WATCH-01 glass /path/to/glass-masks
python -m framebreak_lab import-regions jobs/WATCH-01 protect /path/to/logo-masks
python -m framebreak_lab render jobs/WATCH-01
python -m framebreak_lab status jobs/WATCH-01
```

区域可用一张静态灰度 PNG，也可用与原片逐帧对齐的 PNG 目录。跟随旋转或位移的区域使用逐帧输入。

| 区域 | 用途 |
|---|---|
| `glass` | 在越框时对标注的窗玻璃或表镜合成干净色层，使新画框透过。色调与不透明度来自模板。屏幕显示区域通常按实心表面处理。 |
| `protect` | 保护商标、刻度和小字。固定构图可用镜头设置里的 `protect_boxes`。可传入由 SeedVR2 或其他工具生成的 `render --base-plate /path/to/enhanced.mp4`，保护区取原片像素。增强底片须与原片逐帧对齐，且尺寸等于目标画布。 |
| `details` | 标注应保留的区域，例如表针、后视镜、天线，检查漏抠。 |
| `holes` | 标注应保留为背景的区域，例如轮毂孔洞，检查是否填实。 |

`render-report.json` 记录蒙版来源、画布、首次触框、越框区间、终片 SHA256 和产品质检。质检按品类加权，重新解码最终 MP4。边缘粗糙、细部覆盖和镂空是可疑帧提示。商品文字、车标、玻璃折射和反射以人工审片为准。

### Logo 修帧与签收

在任务目录放置 `logo-fixes.json`，或用 `render --logo-fixes` 指定文件。按从 0 开始的帧号填写，`box` 依次为左、上、右、下的比例坐标。省略 `image` 时回贴原片。填写 `image` 时使用已经匹配该帧透视的品牌批准 RGB／RGBA PNG，路径相对修复清单。`canvas` 和 `source_sha256` 可用于约束清单的适用范围。

```json
{
  "canvas": [2160, 3840],
  "fixes": [
    {"frame": 33, "box": [0.42, 0.48, 0.57, 0.58]},
    {"frame": 34, "box": [0.43, 0.48, 0.58, 0.58], "image": "patches/0034.png"}
  ]
}
```

```bash
python -m framebreak_lab render jobs/WATCH-01 --logo-review all
python -m framebreak_lab review-logo jobs/WATCH-01 --decision pass \
  --reviewer "验收人" --note "逐帧核对标志、刻度和修复帧"
python -m framebreak_lab status jobs/WATCH-01
```

修复在增强底片之后、画框合成之前执行，读取现有逐帧蒙版并重编整条 MP4。终片会把标注中完全可见的像素与原片或批准贴片对比，并分别报告编码前偏差、编码偏差和终片偏差。逐帧的 `box_px` 为输出上的左、上、宽、高。画框遮挡导致的不可比帧单独记录。默认导出修复帧与异常帧的左右对照图，`all` 导出全部标注帧，`none` 只保留报告。

文字、方向与商标真伪由验收人核对。签收只覆盖 Logo，记录实际画幅和成片 SHA256。重渲染、更换区域或蒙版后重新签收。横竖构图应各自标注，采样尺寸按最终画幅计算。低清片源放到 4K 画布后，文字的原生细节仍取决于源片或批准贴片。

## 样片与回退

- [腕表原有对比样片](examples/watch/FrameBreak-AB.mp4) 使用原创 CG 透明度，左侧窗口框、右侧展台框。
- 本版验证结果和商用验收状态见 [项目记录](docs/PROJECT_RECORD.md)。需要回退时使用保留的 `framebreak-lab-v0.5.0.zip`。

