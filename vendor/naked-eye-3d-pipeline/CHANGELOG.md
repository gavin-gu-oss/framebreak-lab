# Changelog

All notable changes to `naked-eye-3d-pipeline` (Plan B GPU post-production pipeline) are documented here.
For per-push audit records (time, author, reason, files, scope & rollback), see [docs/UPDATE_LOG.md](docs/UPDATE_LOG.md).

---

## [4.9.0] - 2026-11-30

### Changed & Added
- **正式版投产策略（直出成品 + 按需全帧检验）**：3D-03～07 共 8 份全帧视觉终审全 PASS 验证通过后，Plan B 正式升级为生产方案。
  - `scripts/plan_b_render_v4.py` 新增 `--export-review-sheets` / `--no-export-review-sheets`（CLI 默认 `False`，常规正式批次直接交付成品 MP4、封面与机器质检报告，跳过 `{ep}-全帧复核/` 6 张全帧接触表与三联图导出；Python API 默认 `True` 保持向后兼容）。
  - 仅当成品目检不合格或出现明显异常时，再开启 `--export-review-sheets`（或在 Colab Notebook 勾选 `EXPORT_REVIEW_SHEETS = True`）导出全帧复核表排障并配合 `--patch-frames` 定点修补。
  - 同步更新 `notebooks/PlanB_Colab_Runner.ipynb`、`SKILL.md`、`README.md` 及 11 项视觉终审新口径（片源问题单列不作唯一否决项；第 10 项脸宽 ≥40% 与上下双向破框改参考项，总结论以其余 10 项为准）。

## [4.8.1] - 2026-11-29

### Improved
- **运行日志与批次状态收口至 `_logs/` 子目录**：`scripts/plan_b_render_v4.py` 新增 `LOGS_SUBDIR = "_logs"`，将 `_planb_batch_state.json` 统一写入 `{BASE_DIR}/_logs/_planb_batch_state.json`（读取时向后兼容旧根目录路径）；`notebooks/PlanB_Colab_Runner.ipynb` 同步将 `_planb_run_{ts}.log` 和 `_planb_resource_monitor_{ts}.txt` 写入 `{BASE_DIR}/_logs/`，保持剧集根目录整洁。

## [4.8.0] - 2026-11-29

### Added
- **Kaggle T4 临时渲染通道（Temporary Render Channel）**：新增 `docs/kaggle-temp-render-channel.md`，把 Kaggle Tesla T4 确立为 Colab L4 无空位时的临时并行渲染通道。Colab 仍是主通道；Kaggle 仅在 Colab L4 持续无空位时启用。
  - **为什么**：2026-11-29 晚 Colab 重试循环 10 轮一次 L4 都没分到（4 次无后端、6 次分到 T4 按铁律终止），五集批量（3D-03~07）从未开始渲染；Colab 没有「只接受指定 GPU」的开关，选了 L4 没空位时会静默降级给 T4。用户 20:48 拍板 Kaggle 用 T4 是当次授权的特殊情况（T4 禁令只管 Colab），21:27 再令停 Colab 重试、改走 Kaggle。
  - **实测依据**：3D-04 在 Kaggle T4 上 17.6 分钟完整跑通（Stage 1–5 全过，无 OOM，QC 通过，1080×1920/24fps/10.0s），证明 T4（14.6 GB 显存）跑 Plan B 可行。
  - **注意点（见文档全文）**：Kaggle 并发上限 2 个 GPU 任务；Kaggle 会剥掉数据集文件名的中文字符（暂存后须重命名回 `3D-XX-初版成片[-R*].mp4`）；数据集挂在 `/kaggle/input/datasets/<用户>/<slug>/`（须递归 glob）；VRAM 闸门绕过只动 Kaggle 侧副本、仓库本体不动；测试版不带 BGM、正式交付须补；Kaggle GPU 排队可能拥堵；Kaggle GPU 额度（每周 30 小时）与 1 号竞赛共享；不顺则凌晨恢复抢 Colab。
  - **版本说明**：管线渲染逻辑未改动（仅版本号递增至 4.8.0 以标记工作流新增）；仓库本体「T4 禁止」口径保持不变（仅指 Colab），Kaggle T4 是用户特批的临时例外。

## [4.7.6] - 2026-11-29

### Fixed
- **Stage 5 CUDA Optical Flow Crash (`raft_small` FP16/FP32 `grid_sample` mismatch)**: Switched `OpticalFlowEngine` (`pipeline/qc.py`) from `.half()` (FP16) to native FP32 (`torchvision_raft_small_fp32`) for both weights and inputs. `torchvision` RAFT constructs FP32 coordinate grids internally, so FP16 caused an immediate cuDNN `grid_sample` dtype crash on the first GPU optical-flow call. Added a regression test in `tests/test_plan_b_v47.py`.

## [4.7.5] - 2026-11-29

### Fixed & Improved
- **CI Regression & 3-Mode Isolation**: Fixed all 4 CI failures (`torch.nn` stub, Stage 3.5 unexpected GPU trigger in offline subprocess tests, `stage35` cache-key dependency assertion, and `v46` test clip length). Explicitly separated `full_render`, `cpu_patch`, and `gpu_patch` modes so `cpu_patch` never touches GPU models.
- **Unified Model Version Lock (`models/model_lock.json`)**: Centralized version pins for MatAnyone2/1, BiRefNet, SAM2.1, Video-Depth-Anything, RAFT Small, and Real-ESRGAN (with optional SHA256 verification). Recorded resolved commits for Stage 3.5 & Stage 5 and added explicit VRAM unloading between repair models.
- **On-Demand Forward-Backward Optical Flow**: Prevented fast cat motion, occlusions, and scene cuts from triggering false `alpha_flicker` vetoes without doubling normal-frame compute; added `flow_guided_interpolate` for motion-compensated span repair.
- **Auto-Repair Closed-Loop Fixes**: Removed premature `round_accepted == 0` early break so Round 1->2->3 escalation always executes; unified `refine_alpha` baseline before/after repair; added dual-neighbor (prev + next) optical-flow non-degradation checks and anti-BiRefNet self-verification bias guard.
- **Single Final MP4 Encoding**: When `--auto-repair` is enabled, the initial pass runs as a fast in-memory preview + 100% QC audit without launching `ffmpeg`, encoding the final MP4 only once after all repairs finish.
- **Non-Blocking 12D Targets, 4 Coverage Metrics & Quality Summary**: Clarified `visual_score_blocks_delivery: false` in `profiles/*.json`, split 4 coverage metrics, and emitted `{ep}-quality-summary.json`.

## [4.7.0] - 2026-11-29

### 1. 6 大核心模块解耦（`pipeline/`）+ 双质量档位配置（`profiles/`）
- 将核心逻辑拆分为职责清晰的 6 个模块：`pipeline/config.py`（配置与档位）、`pipeline/overlays.py`（三层合成与破框区域）、`pipeline/matting.py`（BiRefNet 独立交叉复核 + SAM2 懒加载异常重定位）、`pipeline/qc.py`（RAFT/DIS 光流时序质检 + 12 维 S/A/B/C/D 评分卡 + 全帧复核表）、`pipeline/repair.py`（连续异常区间合并 + 自动修复规划 + 回滚守卫 + 审计日志）、`pipeline/delivery.py`（`-16 LUFS` 音频与 3:4 封面/原子投递）；`scripts/plan_b_render_v4.py` 保持 100% 向后兼容的统一 CLI 与导出门面。
- 新增 `profiles/standard.json`（10 秒普通版，最多 3 轮自动修复）与 `profiles/premium.json`（20 秒精品版，最多 5 轮自动修复，启用懒加载 SAM2），所有 12 维权重、等级阈值与一票否决红线均外置可调。

### 2. 生产模型与复核模型分离（Stage 3.5 BiRefNet 全帧独立交叉复核）
- 在 Stage 3（MatAnyone2 连续时序抠图）之后新增独立子进程阶段 **Stage 3.5（`--birefnet-verify` / `--no-birefnet-verify`）**，使用 BiRefNet 1024×1024 FP16 批量推理（`batch=8`，0 新增依赖）对全部帧逐帧比对 `core_iou`、`recall`、上半区耳/头 `upper_recall`、`fp_ratio` 与 `border_iou`，专治 MatAnyone2 连续多帧稳定漏抠耳朵/爪子或稳定误抠背景却不触发时序跳变的盲区；仅对差异帧落盘参考蒙版 `ref_pha/`。

### 3. 稠密光流运动补偿时序质检（`OpticalFlowEngine`）
- CUDA GPU 环境优先使用 PyTorch/torchvision 原生内置 **`raft_small` FP16**（0 新增 pip 依赖），离线 CPU / `--patch-frames` 自动切换为 OpenCV `DISOpticalFlow`；将上一帧 Alpha 沿光流 warp 对齐到当前帧再计算 `flow_warp_mae`，精准区分“猫咪高速运动”与“真实抠图闪烁”。

### 4. 十二维可解释评分卡（S / A / B / C / D）+ 一票否决红线（Veto-First）
- `score_frame_12d` 基于全部真实测量值计算 12 维评分（主体完整性 15%、帧间一致性 15%、背景误抠 10%、主体漏抠 10%、边缘精度 10%、毛发细节 10%、破框准确性 10%、空间遮挡 5%、原片保真度 5%、清晰度 4%、光影自然度 3%、合成自然度 3%），并强制执行 **Veto-First 一票否决**（严重漏抠/误抠/闪断/鬼影直接判 `D / FAIL`，绝不被高均分掩盖）；等级徽章直接印在 100% 编号复核接触表上。

### 5. `--auto-repair` 多轮自动修复闭环 + 劣化自动回滚 + SAM2 懒加载异常重定位
- 新增 `--auto-repair`、`--max-repair-rounds`、`--enable-sam2`：自动将相邻异常帧合并为连续区间（`merge_anomaly_spans`），按轮次递增修复强度（Round 1 插值/收边/填洞/参考蒙版融合 → Round 2 BiRefNet 重抠 → Round 3+ SAM2 懒加载重定位，不可用时显式告警并干净回退 BiRefNet）。
- 严格执行**修复前后 + 相邻帧不劣化验收**（`evaluate_repair_acceptance`），不达标自动回滚原 Alpha；每轮每次决策永久写入 `{ep}-repair-history.jsonl`；有采纳修复时自动重编码终版 MP4 并刷新复核表与封面。

### 6. 按需跳过深度估计 + 局部破框区域（`pop_region`）
- 当配置 `pop_t`、`pop_frame_start` 或 `pop_trigger="border_touch"` 时，`should_skip_depth_stage` 自动跳过 Stage 4 Video-Depth-Anything（省约 30% GPU 耗时）。
- `planb_config.json` 新增 `pop_frame_start` / `pop_frame_end`（按帧区间破框）及 `pop_region`（`all` | `top_only` | `bottom_only`，支持顶部单独破框/底部保留边框）。

---

## [4.6.0] - 2026-11-29

### 1. 手法收敛与 25 集重排（仅保留 A 与 F）
- **仅保留 `A`（上下纯黑边）与 `F`（`F1` 手机圆角框 + `F2` 四角取景框）**，彻底移除 `B` / `C` / `D` / `E` 手法、相关辅助函数（`make_photographic_window_frame`、`make_polaroid_overlay`、`D_WINDOW` 等）以及全管线 `tech != "E"` 死分支。
- **25 集重排表落地**：`B → A`、`C → F1`、`D → F1`、`E → A`（合计 **A 13 集、F1 11 集、F2 1 集**；`z` 统一对齐目标手法默认值 `A/F1 = 0.50`、`F2 = 0.52`）。

### 2. 全帧 100% 复核 + 按问题帧序号直接修复（替代原 2fps 抽样与每 2 秒分组）
- **全量 0..N-1 帧程序化硬扫（`{ep}-frame-qc.json`）**：Stage 5 逐帧计算相邻帧遮罩 IoU 跳变（`alpha_flicker`）、前景面积突变（`fg_area_jump`）、边框半透明鬼影（`border_ghosting`，专治黑框版 A 边缘发虚/渗色）、边框孤立碎块（`floating_blob`）与破框回缩（`pop_drop`），自动生成按严重度排序的 `suspect_frames` 清单。
- **100% 全帧编号视觉复核包（`{ep}-全帧复核/`）**：输出 6 张 `8×5`（40 帧/张，240 帧全覆盖）高清编号接触表（每帧醒目标注 `#000`–`#239`，异常帧红框标 `!`、已修帧绿框标 `*FIX`），并对标红帧额外导出原分辨率 `[Raw | Alpha | Composited]` 三联诊断图（`suspects/suspect_XXXX.jpg`）。
- **按问题帧序号定点修复（`frame_fixes.json` + `--patch-frames`）**：支持按单帧或区间（如 `[142, 143]`、`"150-152"`）执行 7 种定点修复动作：`interpolate_alpha`、`tighten_edge`、`fill_holes`、`override_pop`、`re_segment_birefnet`、`replace_alpha`、`replace_frame`。好帧一像素不动；纯 CPU 修复（不含 `re_segment_birefnet` 时）跳过 GPU 检查与依赖安装，数秒完成重合成与硬 QC。
- **持久化修图缓存（`--export-review-cache`）**：将 Stage 1–4 底材（`stage1` 视频、`pha.tar`、`stage4_depth.json`）暂存到单集 `_review_cache/`，Colab 断开重连后运行 `--patch-frames` 自动恢复并跳过 Stage 1–4。

### 3. 音频响度统一规范化（解决 `3D-07` 音量偏热）
- `build_audio_args` 默认启用 `-16 LUFS` 响度规范化（`loudnorm=I=-16.0:TP=-2.0:LRA=11.0`，可通过 `planb_config.json` 的 `loudnorm_enabled` / `target_lufs` 覆盖），随后接 `-3 dB` 硬限幅器，拉平 25 集听感音量并确保 AAC 后 True Peak `<= -1.0 dBTP`。

### 4. 测试、Notebook 与留痕规范
- 更新 `tests/test_plan_b_v41.py`、`v44.py`、`v45.py` 适配 A/F，新增 `tests/test_plan_b_v46.py` 并全部接入 `.github/workflows/cpu-regression.yml`。
- 更新 `notebooks/PlanB_Colab_Runner.ipynb` 新增 `EXPORT_REVIEW_CACHE` / `PATCH_FRAMES` 开关与全帧复核展示。
- 新建 `docs/UPDATE_LOG.md` 确立每次 GitHub 更新的 8 项标准留痕台账。

---

## [4.5.0] - 2026-11-29

### 问题根因（从 Google 云盘 `_planb_batch_state.json` 实证定位）

`v4.4.0` 在 Google Colab L4（Python 3.13）连跑 `3D-03 + 3D-06` 约 14.5 分钟后返回 `Exit code: 1` 且单元格无输出，经核查 `_planb_batch_state.json` 与源码，确认**并非主进程被 Linux OOM Killer 杀死（否则返回码应为 `-9` / `137`）**，而是由以下 3 个确定性问题叠加导致：

1. **Colab 吞掉子进程全部输出**：`PlanB_Colab_Runner.ipynb` Cell 3 使用裸 `subprocess.run(cmd)`，Jupyter/Colab 不会将子进程底层 OS fd 1/2 转发到单元格输出，导致所有 `[PROOF]` / `[HEARTBEAT]` / Python Traceback 全部不可见，最终只打印父进程的 `Exit code: 1`。
2. **Colab Python 3.13 下 `omegaconf` 内存/磁盘版本撕裂崩溃**：Colab 预装了 `omegaconf 2.4.0`，`v4.4.0` 的 `ensure_dependencies()` 先用 `__import__("omegaconf")` 将 `2.4.0` 加载进 `sys.modules`，随后安装 `hydra-core 1.3.x` 时 `pip` 将磁盘上的 `omegaconf` 降级覆写为 `2.3.0`。Stage 3 解析模型配置 `${model.embed_dim}` 时，内存中的 `2.4.0` 尝试懒加载 `omegaconf.vendor.antlr4.LL1Analyzer` 失败，直接抛出 `ModuleNotFoundError`。
3. **`MatAnyone2` 安装失败且报错被吞**：`pip install --no-deps git+...` 在 Python 3.13 下触发 `hatchling` 构建失败，`ensure_dependencies()` 又用后续 `ModuleNotFoundError` 覆盖了原始安装报错；而 `MatAnyone2` / `MatAnyone1` 实际均为 100% 纯 Python 代码库，无需走 wheel 构建。

### 架构升级（替代“50 帧硬切片”，零画质损失 + 恒定 O(1) 内存）

针对内存防爆与断点续跑需求，**刻意不采用“每 50 帧清零状态硬切片”**（硬切片会破坏 `MatAnyone2` 的时序记忆导致每 2 秒毛发边缘跳变，并破坏 `Video-Depth-Anything` 全局深度 `scale/shift` 尺度导致破框时机算崩），而是落地 **「Stage 级子进程物理隔离 + 整集连续流式落盘 + Stage 磁盘缓存」**：

- **Stage 级子进程物理隔离（`--run-stage stage1..stage5`）**：
  - Stage 1（1080P 源片复用 / 批量 `RealESRGAN_x2plus` FP16 超分，默认 `batch=4` 并在 CUDA OOM 时自动降级 `batch=1`）
  - Stage 2（`BiRefNet` 1024 FP16 首帧锚点）
  - Stage 3（`MatAnyone2` / `MatAnyone1` **整集连续流式推理**，不再在 RAM 中分配 `(N, 1920, 1080)` 数组，每帧无损对齐后直接流式写入磁盘 `pha/00000.png..`，主机内存恒定有界；同时**默认关闭静默回退到高内存上游 `process_video`**，需显式 `--allow-upstream-matting-fallback` 才启用）
  - Stage 4（`Video-Depth-Anything-Small` FP16 以 `max_res=960`（9:16 精确半分辨率 `540×960`，短边 `>= 518` 匹配 ViT 输入且省 ~44% 内存）运行，流式读取磁盘 `pha/*.png` 单遍算出 `z_med`/`z_p90`，仅落盘轻量的 `stage4_depth.json` 并立即删除原始 `depths.npy`；配置了 `pop_t` 时继续跳过）
  - Stage 5（**纯轻量 CPU 独立子进程**，0 VRAM 占用、恒定 `< 300 MB` RAM，逐帧读 1 帧 1080P 原片 + 1 帧磁盘 `pha/*.png`，1080P 精度绘制破框线/边框与去色溢、直通 `ffmpeg` 编码、3:4 封面评分、硬 QC 与完整产物原子投递）
  - 每个 Stage 退出后由操作系统 100% 回收全部 RAM、VRAM 与 CUDA 分配器碎片，杜绝跨阶段、跨集内存累积。
- **Stage 级磁盘缓存与断点续跑（`--cache-dir` / `--keep-cache` / `--clear-cache`）**：
  - 按 `source_sha256 + 模型/配置指纹` 生成分阶段缓存键（`stage1..stage4`）。修改 `pop_t`、`pop_trigger`、`tech`、BGM 或 QC 失败重跑时，已完成的 Stage 1–4 秒级命中缓存跳过，不再重烧 GPU；
  - 单集失败时**自动保留缓存**以便 `--only-failed` 断点续跑；单集成功投递云盘后自动清理本地缓存（除非指定 `--keep-cache`），防止 25 集批跑撑爆 Colab 本地盘。
- **Colab Python 3.13 依赖与安装修复**：
  - `ensure_dependencies()` 改用 `importlib.util.find_spec` 检查缺包（不提前污染 `sys.modules`），一次 `pip install` 统一解析版本；并在全新子进程中自检 `OmegaConf` `${...}` 插值，异常时自动重装修复；
  - 直接 `git clone` 并检出锁定提交的 `MatAnyone2`（`0079197`）与 `MatAnyone`（`e5ddc53`）源码目录注入 `sys.path` / `PYTHONPATH`，彻底绕开 `hatchling` 构建失败，且分别完整保留 clone 报错与 import 报错。
- **全链路可观测性（Colab 实时日志 + 5 秒资源探针）**：
  - `PlanB_Colab_Runner.ipynb` Cell 3 改为 `python -u` + `subprocess.Popen(stdout=PIPE, stderr=STDOUT)` 实时逐行打印到单元格，并同步 `tee` 写入云盘 `_planb_run_{ts}.log`；
  - 新增内置 `ResourceMonitor`（`--monitor-log` / `--monitor-interval 5`），每 5 秒 `fsync` 落盘主机 RAM、GPU 显存/利用率、磁盘剩余空间到 `resource_monitor.txt`（并在 Cell 3 结束/异常时归档回云盘），峰值水位写入 `render-manifest.json`。
- **其他细节优化**：
  - 技法 A 纯黑边跳过无效的阴影高斯模糊（结果逐像素一致，合成提速）；
  - 新增离线回归测试 `tests/test_plan_b_v45.py`（覆盖 `DiskMatteSource`、Stage 缓存键与断点命中、真实子进程 `--run-stage stage1/stage5` 端到端集成、`ResourceMonitor`、依赖卫生与 Notebook 实时日志检查），接入 GitHub Actions `cpu-regression`。

---

## [4.4.0] - 2026-11-29

- 实测源片 Preflight（`ffprobe` + 首尾帧解码检查），`planb_config.json` 与源片冲突在烧 GPU 前即中止；制作笔记不再覆盖渲染参数。
- 硬 QC 增补真实视频流帧数校验、真实破框面积与持续时长校验（Tech E 走自然遮挡规则）。
- 完整音频滤镜图（兼容无音轨/短 BGM 循环/精确对齐时长去 `-shortest`/`alimiter` 关自动增益设 `-3 dB`、AAC 后复测 True Peak）。
- 统一单层 RGBA 虚拟边框模型（修复 Tech D 拍立得内描边与 Tech F2 取景框白线被削半、Tech C 软边去重、Tech F1 抗锯齿圆角）。
- 流式 `MatAnyone` 推理（去除全片 float32 张量与无用 `fgr` 产物）、色彩感知 `stabilize_alpha`、内部小洞填补、衰减式小连通域保留、多触发候选（`median`/`p90`/`border_touch`/`pop_t`）、动态 3:4 封面选框与框内计分、完整产物集原子投递、`--only-failed` 与 `render_key` 复用。

## [4.3.0] - 2026-11-29

- 无损 PNG matte 读取（替换有损 `quality=7` `_pha.mp4`）、Forte & Pitié blur-fusion 前景去色溢、温和 `refine_alpha`、迟滞状态机消除弹出闪烁、原生 1080p 跳过 Real-ESRGAN、弹出状态切换次数硬 QC。

## [4.2.0] - 2026-11-29

- 对象级平滑深度弹出门控 + 连通域杂点清理。

## [4.1.x] - 2026-11-28

- 禁用 Colab T4（强制 L4 起步，L4 两次不可用才降级 A100）；`1088 -> 1080` matte 宏块对齐；硬 QC + staging 原子投递；`torchvision.io.read_video` 兼容垫片；版本锁定与 `render-manifest.json`。
