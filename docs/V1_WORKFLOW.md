# FrameBreak Lab 1.0 RC3 使用说明

候选版从 v0.6.0 直接升级。画布保留竖屏 1080×1920、2160×3840，横屏 1920×1080、3840×2160。预览可缩放。输入与目标画幅应提前构图。帧号从 0 开始，区间包含末帧，笔画和角点均为归一化画幅坐标。

## CPU 环境与复现

Python 3.10–3.12，安装软件包并检查编码器。建议把 FFmpeg 和 ffprobe 加到 PATH。预览可由 imageio-ffmpeg 提供 FFmpeg。缺少 ffprobe 时，以 OpenCV 和 FFmpeg 首帧解码补足元数据。音轨起点、时长等缺项由 ffprobe 提供。

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-preview.txt
python -m framebreak_lab doctor --gpu
python -m unittest discover -s tests -v
python tests/smoke_video.py
PYTHONPATH=. python examples/watch/run_1_0.py /tmp/fb-watch-portrait
PYTHONPATH=. python examples/watch/run_1_0.py /tmp/fb-watch-landscape --landscape
```

CG 腕表采用仓库已有的 3D 生成图和 Alpha，不调用抠图权重。每条 6 秒，12 fps，可复现把出框提前 6 帧并检查表盘字样的返修。脚本的测试签收只验证状态变化。

GPU 路线仍需与 CUDA 匹配的 torch、torchvision 和 `requirements.txt`。商业任务使用 `matte-birefnet --device cuda` 或导入有记录的授权蒙版。模型代码和权重锁到固定版本。推理报告在实际加载成功后记录权重 SHA-256、设备和 CUDA 峰值分配显存。MatAnyone2 和 IS-Net 继续走研究任务。

## 从新建项目到签收

下列示例先从自有原片和合法外部蒙版开始。横屏请选 landscape，4K 请选对应 4k 档。

```sh
python -m framebreak_lab init watch01 source.mp4 --category watch --format portrait-1080 --use commercial
python -m framebreak_lab source-preflight jobs/watch01 --device cpu
python -m framebreak_lab import-mattes jobs/watch01 alpha/ --origin "项目制作记录" --rights "登记蒙版授权"
python -m framebreak_lab preflight jobs/watch01 --panel storyboard.png
python -m framebreak_lab design jobs/watch01 frame-design.json
python -m framebreak_lab edit-matte jobs/watch01 subtract.json
python -m framebreak_lab review jobs/watch01
python -m framebreak_lab render jobs/watch01 --master --handoff
python -m framebreak_lab reassemble jobs/watch01/handoff 42 rebuilt.png
python -m framebreak_lab review-logo jobs/watch01 --decision pass --reviewer "审核人姓名" --note "填写可比对帧、遮挡与字样结论"
python -m framebreak_lab review-delivery jobs/watch01 --decision pass --reviewer "审核人姓名" --note "填写成片、音画、边缘和客户要求"
python -m framebreak_lab status jobs/watch01
```

按命令输出打开本机审片地址。切换到蒙版加笔或减笔，输入半径和传播帧数，按住画面绘制。左右键逐帧，J 跳报警，U 撤销，空格按源帧率循环。100% 模式以完整像素 PNG 显示。对照可切换修笔前和上次生成的解码成片。预览按时间定位，主机忙时可以跳过中间屏显帧。精修后重新渲染才可完成签收。若没有可比 Logo 帧，整片仍可单独签收。

`preflight --alternate second-design.json --panel comparison.png` 可同源比较两组画框位置。预检曲线使用 960 长边分析画布，最终报告也保留该口径。报告同时提供正式画布的有效越框像素，以便核对视觉阈值。

`source-preflight` 独立于蒙版，在抠图前每秒抽取默认 2 帧，按任务画框检查开场提前越框、破框节奏、画框可见度、后续运动和首帧曝光。全程使用固定版本的 MIT BiRefNet；第一次运行需事先安装模型依赖并获取锁版权重。检查针对宠物与商品分别设定时间窗；结论是候选、需审片或信息不全，不是客户自动验收。若有合法授权的相对**逆**景深图，可通过 `--depth-dir` 输入 `00000.npy` 等采样帧号文件，并在商业任务提供 `--depth-rights`；不提供则前景遮挡标记未测量。输出 `source-preflight.json` 保留素材与配置指纹，修改镜头设置后须重新运行本命令，才可渲染。

新任务默认启用 `outframe_anchor` 与 `outframe_haze`：前者要求框外蒙版连到框内的不透明主体，避免遮挡后露出孤立部位提前触发；后者只减弱框外远离主体的淡色残影。预检和成片的框位均按对应帧计算，开场已越框时仍可设置 `open_with_pop`。在 `render-report.json` 查看 `outframe_visibility` 和 `quality_audit.viewer_visible`：可见帧、闪烁帧与最差一秒的报警比率分别报告。`viewer_visible` 是复核优先级提示，不是商业验收或 12 维人工画质分。框内蒙版像素保持不变。

`propagated_flicker_guard` 默认开启：仅回退光流传播或区间精修在某帧新造出的越框面积闪烁；人工直接在该帧绘制及替换的蒙版保留，并在质检中报警。启用 `border_temporal_median` 且使用固定画框时，已接受的传播修笔也会在修笔后通过框边中值。报告 `matte_edits.propagation_rollbacks` 和 `post_repair_median_frames` 列出实际处理帧。

`quality_audit.delivery_qc` 在正式宽高按有效蒙版检查破框面积、半透明边缘与逐帧闪烁；碎块拓扑限定在最长边 960 的代理图，且明确标注口径。闪烁超过 2 帧、与缩图预览偏差过大或出现碎块时设 `needs_review`，仍需看最终编码画面与 Logo 对照。

`border_temporal_median` 默认关闭。仅在固定画框、没有直接人工蒙版修改且主体在框边移动较小时考虑开启，逐帧检查细表针、字样和快速运动边缘；移动画框与直接修改的帧会自动跳过。需要对照 RC1 行为时可用 `design` 写入 `{"outframe_anchor":false,"outframe_haze":false,"border_temporal_median":false}` 再预检、渲染，签收将按既有依赖规则失效。开关只影响当前任务，不会修改原片或蒙版。

有可变帧率时先转换，再用规范化素材和相应的蒙版建任务。输出目录含恒定帧率 MP4 及每帧对应的原片帧号和秒数。对齐后应抽查声音与动作同步。

```sh
python -m framebreak_lab conform phone.mp4 conformed --fps 30000/1001
```

对已确认是 BT.709 SDR 的未标记源可显式加 `--assume-bt709`。母版和恒帧率转换会拒绝已标记为其他色彩空间的源片。请先完成色彩变换。普通 MP4 仍兼容 v0.6 的 8 位合成路径。

## 镜头、精修和品牌配置

下面是可用于 `design` 的镜头配置。画框关键帧的 box 表示整块画框在画布上的位置和尺寸。ease 支持 `linear`、`smoothstep` 和 `hold`。`open_with_pop` 为开场已经越框的镜头保留初次连续接触段。

```json
{"frame_keyframes":[{"frame":0,"box":[0.08,0.05,0.92,0.95],"ease":"smoothstep"},{"frame":42,"box":[0,0,1,1]}],
 "open_with_pop":true,"glass_opacity":0.18,"glass_highlights":0.60,
 "shadow_direction":[0.65,0.8],"shadow_distance":1.1,"shadow_softness":1.5}
```

精修操作以一项 JSON 为一次可撤销动作。

| 操作 | 输入 |
| --- | --- |
| 加减笔 | `{"op":"subtract","frame":42,"points":[[0.53,0.24],[0.55,0.25]],"radius":0.008,"reach":5}` |
| 锁定帧区间 | `{"op":"lock","frame":42,"end":44}` |
| 指定修正蒙版 | `{"op":"replace","frame":42,"image":"fix42.png"}` |
| 引导精修 | `{"op":"refine","frame":40,"end":45,"box":[0.3,0.1,0.7,0.5],"radius_px":7,"strength":0.75}` |
| 软边去色污染 | `{"op":"decontaminate","strength":0.3}` |
| 撤销上一步 | `{"op":"undo"}` |

分段切镜、双向流不一致或低置信时，传播停止并给出帧号。锁定在先的帧保留当时修正。开关 `render --no-corrections` 可核对粗蒙版。玻璃透射使用 `glass` 区域蒙版，`glass-highlights` 提供高光区域，`occlusion` 标明前景遮挡。区域支持静态 PNG 或逐帧序列。玻璃高光启发式依赖人工复核。

Logo 平面跟踪读任务内 `logo-track.json` 及相对路径贴片。四角依次为左上、右上、右下、左下。遮挡帧跳过贴片；长遮挡后用手工关键帧重启跟踪。曲面和跟踪低置信帧用 v0.6 保留的逐帧 `logo-fixes.json` 修补。下例要求素材至少 66 帧。

```json
{"tracks":[{"image":"label.png","start":12,"end":65,
 "quad":[[0.32,0.36],[0.53,0.35],[0.54,0.45],[0.33,0.46]],
 "occluded":[[35,42]],"motion_blur":0.35,
 "keyframes":[{"frame":43,"quad":[[0.38,0.38],[0.58,0.37],[0.58,0.47],[0.39,0.47]]}]}]}
```

有报警时用 `quality-note --decision false_positive --check motion_boundary --frame 42 --reviewer 姓名 --note 理由`。检测项可记录 `not_applicable`，适用权重随人工结论更新，原检测覆盖不变。更换素材、蒙版、画框、贴片、底片或重新渲染后，应重新复核关联签收。

## 交接、回退和已知边界

- `finished.mp4` 是 BT.709 H.264 播放件，`master.mov` 为 BT.709 ProRes 422 HQ 10 位。母版使用 16 位源解码、高位深蒙版和线性光合成。普通播放件的原片输入与交付复检均经 FFmpeg 转为 8 位 BGR，以遵循 BT.709 元数据并避免高饱和 Logo 的解码误报。对照历史结果时选普通播放件。源片比输出小会由报告标记。
- `handoff/timeline.json` 记录 16 位直通道 PNG、原片引用、帧率、摘要、色彩及三层重组顺序。bgr/RGBA 图层需按 BT.709 转线性，按 base、frame、foreground 顺序合成。PNG 单层按文件 SHA-256 复验。交接包包含渲染时的修复及质检信息；正式送片需同时保留成片和签收文件。
- 旧合法 1080p/4K 任务可打开。旧 2K 继续使用原版回看。回退本版时恢复 RC1 程序和修改前保存的任务副本；若退回 v0.6，须按 v0.6 的配置处理。渲染先写临时目录，成功通过解码后才更新结果。
- 清除任务中的 `.framebreak-cache` 可清理派生精修数据。正在运行的任务应先退出。可用 `render --no-cache` 复核确定性。
- 当前候选在 CPU、CG、程序化素材与已有外部蒙版上验证。真 GPU、品牌实拍原生 4K、人工盲评、客户和平台数据是待补验收项。
