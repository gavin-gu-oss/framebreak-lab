# FrameBreak Lab 1.0.0 RC1 验收回执

基线来自 v0.6.0 发布包，SHA-256 为 `6b9e21a5a35e26e9c133c2bf0bbd63a0de2aaf5faf3ba70118fd1b036d43403c`。该包和本机项目副本无 Git 元数据。账号可见的同名 GitHub 仓库未定位到，`naked-eye-3d-pipeline` 按记录作为独立上游。候选基于独立副本，待绑定正确远端。

| 工作包 | 本轮已验证 | 仍需验收 |
| --- | --- | --- |
| A 镜头预检 | `shot.py`、`geometry.py`、`timing.py`、`conform.py`。竖屏 CG 可见出框从第 50 帧提前到 44，横屏从 63 提前到 57。同源两框对照，预检峰值与成片报告一致。VFR 夹具已转为 71 帧恒帧率，保留时间戳映射。 | 手机实拍长镜头的旋转元数据及逐帧运动与声音复核。 |
| B 局部精修 | `matte_edits.py`、`motion.py`。加减笔、锁帧、双向传播、撤销、重新打开、局部引导和命令入口。回归验证锁帧像素一致、传播进入邻帧并在锁帧前停止。历史猫片可复跑。 | 猫毛、细表针及真实交叉遮挡在黑色、白色和最终背景上的独立目测。 |
| C 品牌与材质 | `tracking.py`、`logo.py`、`studio.py`。合成标识平面跟踪、遮挡禁用、重现手动重启、运动模糊、玻璃透射、高光和阴影参数。腕表横竖两版，修前后每版均有 72 个可比字样帧，均无 Logo 报警。 | 实拍腕表反光与玻璃、手指盖标、曲面移动车标。 |
| D 审片与返修 | `review.py`、`review.html`。同步原片、蒙版、前后版本、解码成片，逐帧、100%、循环和问题帧跳转。HTML 脚本通过 Node 语法检查。进程内验证真实处理器返回五类画面，三次修改、撤销及重开有效。 | 当前沙盒禁止绑定本机 HTTP 端口，真实浏览器点选和操作者试用待补。 |
| E 质检与签收 | `quality.py`、`quality_review.py`、`delivery_review.py`。实车覆盖 40%，实测得分 10。猫片覆盖 30%，面积变化保留 7 条报警，新增运动轮廓指标另报 23 个疑似帧。两条片的半透明触框计数均为 4→0。测试签收在编辑后变为 stale。 | 专业人工判断运动提示的误报率，品牌审核人独立签收。 |
| F 母版与交接 | `master.py`、`compositor.py`、`handoff.py`。四档带测试音轨 MP4/ProRes 编码解码，分辨率、三帧、12 fps、10 位 BT.709、声音和亮帧对齐通过。16 位渐变保留亚 8 位级差，独立 PNG 图层重组误差不超过两个 16 位码值。 | 横竖原生 4K 客户实拍、专业后期软件交接和带标记相机实拍颜色比对。 |
| G 环境、性能与复现 | `doctor`、`requirements-preview.txt`、`tests`。24 项历史基线及 4 项新增测试全通过，每档母版作为子用例；四档传统 MP4 烟测通过。事务恢复、同时签收拒绝、编码失败保留上个版本、关缓存输出一致均通过。 | 真 BiRefNet CUDA、权重实跑 SHA、显存和完整干净环境复现。 |

## 实际运行

CPU 为 Apple Silicon Mac。执行环境是 Python 3.12.16、NumPy 2.3.5、OpenCV 5.1.0、FFmpeg 7.1，Pillow 13.0.0。此环境复用了本机既有二进制依赖，版本与预览依赖声明范围不同。独立环境安装时 PyPI DNS 不可达；ffprobe 本轮不可用，色彩使用 FFmpeg 首帧解码确认。torch、CUDA 和真实模型权重没有在本机运行。

```sh
python -m framebreak_lab doctor --gpu
python -m unittest discover -s tests -v
python tests/smoke_video.py
python -m framebreak_lab render ../regressions/car-contact
python -m framebreak_lab render ../regressions/pet-contact
PYTHONPATH=. python examples/watch/run_1_0.py /tmp/fb-watch-portrait
PYTHONPATH=. python examples/watch/run_1_0.py /tmp/fb-watch-landscape --landscape
```

三轮 72 帧竖屏 CG、1080p 播放件、620px 预览，首次帧中位 0.199 秒，热预览 0.049 秒，修三帧后的三帧预览 0.225 秒，整片重新编码 2.803 秒。两者交付范围不同。逐轮数据见 `evidence/preview-benchmark.json`。尚无人工分钟或客户工时数据。

## 证据索引及外部验证

- `evidence/watch-portrait`、`evidence/watch-landscape` 各含两次 CG 导出、分镜及报告。可用作能力演示。没有客户项目或真实品牌审核承诺。
- `evidence/car-report.json`、`evidence/pet-report.json` 是已有外部蒙版研究样片的本轮报告。输入指纹写入报告，研究素材未随包外发。
- `evidence/master-sample` 提供程序化亮帧与测试音轨的横屏 1080p 母版、报告和 16 位重组帧。四档其他输出由测试现制。
- `evidence/vfr-frame-map.json` 为不等间隔时间戳到恒定时间轴的映射；`evidence/unittest.txt` 记录 CPU 全量测试。
- 比较全自动、软件加人工和专业后期，应冻结 12 条授权实拍及 4 条留出样本，按边缘、时序、遮挡、材质盲评，记录人工分钟及品牌是否接收。本候选尚未做这项盲评。暂无客户成本、投放、询盘或销量数据，市场领先和商业画质达标尚无证据。
