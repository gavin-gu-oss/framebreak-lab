# GitHub 更新留痕记录（Update Audit Log）

> **硬性规范（2026-11-29 确立）**：每次向本仓库推送更新前，必须在本文件顶部追加一条留痕记录，完整填写以下字段：
> - **更新时间**（北京时间 `YYYY-MM-DD HH:MM`）
> - **更新人**（执行者及审批/提出人）
> - **版本 / Commit**
> - **更新内容**（具体改了什么）
> - **更新原因**（为什么改、解决了什么问题）
> - **变更文件**（涉及路径）
> - **影响范围与回滚点**（是否影响云盘已成片、Notebook、CI 或历史参数）
> - **验收状态**（单测 / CI / Colab L4 实跑情况）

---

## 留痕总表（按时间倒序）

### [2026-11-30 13:45] v4.9.0 正式版投产策略升级：默认直出成品、按需触发全帧检验并同步 11 项终审新口径
- **更新时间**：2026-11-30 13:45（UTC+8）
- **更新人**：Gemini（按顾朋指令实施）
- **版本 / Commit**：`v4.9.0`（基于 `2a2a7e5` 提交并推送至 `main`）
- **更新内容**：
  1. `scripts/plan_b_render_v4.py` 新增 `--export-review-sheets` / `--no-export-review-sheets`（CLI 默认 `False`）：常规正式批次直接产出成品 MP4、封面与机器质检报告，跳过 `{ep}-全帧复核/` 接触表与三联图导出；仅成品不合格时再按需开启全帧复核。Python API `process_episode(..., export_review_sheets=True)` 保持向后兼容。
  2. `notebooks/PlanB_Colab_Runner.ipynb` 升级至 `v4.9.0`，Cell 3 新增 `EXPORT_REVIEW_SHEETS = False` 开关，并在说明栏同步正式版直出成品策略。
  3. 同步更新 `pipeline/__init__.py`、`README.md`、`SKILL.md`、`CHANGELOG.md`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v47.py`（新增 `test_v490_direct_delivery_skips_review_sheets_when_disabled` 回归测试）及云盘《视频制作全流程.md》，固化 2026-11-30 11 项终审新口径（片源问题单列；第 10 项脸宽与破框改参考项）。
- **更新原因**：3D-03～07 共 8 份（Colab + Kaggle）全帧视觉终审已全部 PASS，方案稳定性达到正式版生产标准；用户决定后续常规批次不再全量做全帧检验，直接出成品，仅在成品不合格时再触发全帧复核，大幅降低送审耗时与额度消耗。
- **变更文件**：`pipeline/__init__.py`、`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v47.py`、`README.md`、`SKILL.md`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`（另同步云盘《视频制作全流程.md》）
- **影响范围与回滚点**：仅新增 `--export-review-sheets` 开关（CLI 默认直出成品，Python API 默认兼容）与文档/版本同步至 `v4.9.0`，不改变核心渲染画质、模型锁与云盘已成片；回滚点 `2a2a7e5`（v4.8.1）。
- **验收状态**：本机全量 `py_compile` 与全部离线回归单元测试通过；推送后由 GitHub Actions `cpu-regression` 自动复验。

### [2026-11-29 23:06] v4.8.1 日志目录收口：运行日志、监控与批次状态统一写入 `_logs/` 子目录
- **更新时间**：2026-11-29 23:06（UTC+8）
- **更新人**：Gemini（按顾朋确认实施）
- **版本 / Commit**：`v4.8.1`（基于 `6dd3546` 提交并推送至 `main`）
- **更新内容**：
  1. `scripts/plan_b_render_v4.py` 新增 `LOGS_SUBDIR = "_logs"`，`save_batch_state` 自动建目录并写入 `{BASE_DIR}/_logs/_planb_batch_state.json`；`load_batch_state` 优先读 `_logs/` 并向后兼容旧根目录 `_planb_batch_state.json`。
  2. `notebooks/PlanB_Colab_Runner.ipynb` Cell 3 将 `_planb_run_{ts}.log` 和 `_planb_resource_monitor_{ts}.txt` 统一写入 `{BASE_DIR}/_logs/`；Cell 4 优先读取 `{BASE_DIR}/_logs/_planb_batch_state.json` 并兼容旧路径。
  3. 递增补丁版本号至 `4.8.1`，同步更新 `pipeline/__init__.py`、`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v47.py`（含新增 `_logs/` 与旧路径兼容单元测试）、`CHANGELOG.md`、`README.md` 与本留痕台账。
- **更新原因**：避免每次 Colab 渲染在 `裸眼 3D 大系列-第一批 25 条` 根目录平铺大量 `_planb_run_*.log`、`_planb_resource_monitor_*.txt` 和 `_planb_batch_state.json` 干扰剧集目录浏览。
- **变更文件**：`pipeline/__init__.py`、`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v47.py`、`CHANGELOG.md`、`README.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：仅调整运行日志与批次状态文件的存放子目录并递增补丁版本号 `v4.8.1`，向后兼容旧根目录状态文件，不影响云盘已成片与核心渲染逻辑；回滚点 `6dd3546`（v4.8.0）。
- **验收状态**：本机全量 `py_compile` 与离线单元测试通过；推送后由 GitHub Actions `cpu-regression` 自动复验。

### [2026-11-29 21:35] v4.8.0 新增 Kaggle T4 临时渲染通道文档并递增小版本
- **更新时间**：2026-11-29 21:35（UTC+8）
- **更新人**：Muse 2 号（按顾朋指令记录并推送）
- **版本 / Commit**：`v4.8.0`（基于 `26ede37` 提交并推送至 `main`）
- **更新内容**：
  1. 新增 `docs/kaggle-temp-render-channel.md`，把 Kaggle Tesla T4 确立为 Colab L4 无空位时的临时并行渲染通道，写清启用原因（Colab 10 轮抢不到 L4、Colab 无「只接受指定 GPU」开关、3D-04 在 Kaggle T4 上 17.6 分钟跑通）与 10 项注意点（2 并发上限、中文文件名被剥、数据集挂载路径、VRAM 闸门只动 Kaggle 侧副本、BGM 待补、排队拥堵、额度与 1 号共享、不顺则凌晨回 Colab、归档质检不变）。
  2. 递增版本号至 `4.8.0`，同步更新 `pipeline/__init__.py`、`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v47.py`、`CHANGELOG.md`、`README.md` 与本留痕台账。
- **更新原因**：Colab L4 当晚 10 轮（20:29–21:28）一次都没分到，五集批量无法开始；用户 20:48 特批 Kaggle 用 T4（T4 禁令只管 Colab）、21:27 令停 Colab 重试改走 Kaggle，并令把 Kaggle 作为临时方案写进项目流程、升一个小版本、线上线下都推。3D-04 已在 Kaggle T4 上跑通，证明该通道可行，需以版本化文档沉淀下来。
- **变更文件**：新增 `docs/kaggle-temp-render-channel.md`；更新 `pipeline/__init__.py`、`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v47.py`、`CHANGELOG.md`、`README.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：仅版本号标识与文档新增；管线渲染逻辑未改动（`scripts/plan_b_render_v4.py` 的 VRAM 闸门与「T4 禁止」口径保持不变，仅指 Colab）；不影响云盘已成片、Notebook 执行逻辑与 CI；回滚点 `26ede37`（v4.7.6 文档同步）。
- **验收状态**：本机全量 `py_compile` 通过；版本断言已同步至 4.8.0；推送后由 GitHub Actions `cpu-regression` 自动复验。Kaggle 通道本身已由 3D-04 实跑验证（T4、17.6 分钟、PASSED、无 OOM）。

### [2026-11-29 20:10] 文档同步：更新 SKILL.md、README.md 与云盘《视频制作全流程.md》至 Plan B v4.7.6
- **更新时间**：2026-11-29 20:10（UTC+8）
- **更新人**：Gemini（按顾朋指令同步视频流程文档）
- **版本 / Commit**：`v4.7.6` 文档同步（基于 `2765ebc` 提交并推送至 `main`）
- **更新内容**：
  1. `SKILL.md` 从 `v4.5.0` 完整升级至 `v4.7.6`：同步 6 模块架构、`models/model_lock.json`、双质量档位、手法收敛 `A/F1/F2` + `pop_region`、Stage 3.5 BiRefNet 交叉复核、RAFT 原生 FP32 按需双向光流、12 维非阻断评分与 4 种覆盖率、`--auto-repair` 一次性最终编码、三模式隔离（`full_render/cpu_patch/gpu_patch`）、`-16 LUFS` 响度规范化与 `{ep}-quality-summary.json`。
  2. `README.md` 修正 `raft_small` 精度说明为原生 FP32，补充 `models/model_lock.json`、`--gpu-patch`、一次性最终编码与 `{ep}-quality-summary.json` 交付说明。
  3. 同步更新 Google 云盘权威操作手册《视频制作全流程.md》顶部版本元信息、第二节工具表与第八节四大硬闸门至 `v4.7.6`。
- **更新原因**：消除仓库 `SKILL.md` / `README.md` 与云盘《视频制作全流程.md》仍停留在旧版 `v4.1.2` / `v4.5.0` / `RAFT FP16` 的口径漂移，确保 Gemini 与 Muse/二哈严格按 `v4.7.6` 最新规范执行。
- **变更文件**：`SKILL.md`、`README.md`、`docs/UPDATE_LOG.md`（另同步 Google 云盘《视频制作全流程.md》）
- **影响范围与回滚点**：仅文档更新，不改动渲染代码与缓存指纹；回滚点 `2765ebc`。
- **验收状态**：文档内容与 `v4.7.6` 源码 100% 对齐。

---

### [2026-11-29 19:30] v4.7.6 热修复：修复 Stage 5 RAFT 光流 FP16/FP32 grid_sample 类型冲突崩溃
- **更新时间**：2026-11-29 19:30（UTC+8）
- **更新人**：Gemini（按顾朋反馈的 Colab L4 第三轮实跑根因修复）
- **版本 / Commit**：`v4.7.6`（基于 `27ccbe3` 提交并推送至 `main`）
- **更新内容**：
  1. `pipeline/qc.py` 中 `OpticalFlowEngine` 加载 `torchvision.models.optical_flow.raft_small` 时移除 `.half()`，模型权重与输入张量统一使用原生 **FP32**（`torchvision_raft_small_fp32`），避免与 RAFT 内部 FP32 采样坐标在 cuDNN `grid_sample` 中产生 `Half vs Float` 类型冲突崩溃。
  2. `tests/test_plan_b_v47.py` 新增 `test_raft_small_uses_fp32_not_half` 回归守卫，防止后续误改回 `.half()`。
  3. 递增版本号至 `4.7.6`，同步更新 `pipeline/__init__.py`、`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`CHANGELOG.md`、`README.md` 与本留痕台账。
- **更新原因**：Colab L4 实跑 `v4.7.5` 时，Stage 5 首次调用 RAFT 光流质检即因 FP16 特征与内部 FP32 采样网格不匹配导致 cuDNN `grid_sample` 必现崩溃；`raft_small` 在 `272×480` 下 FP32 显存与耗时极低，改为原生 FP32 即可彻底根治。
- **变更文件**：`pipeline/qc.py`、`pipeline/__init__.py`、`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v47.py`、`CHANGELOG.md`、`README.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：仅修复 Stage 5 GPU 光流推理精度与版本标识，不影响 Stage 1–4 缓存（Colab 可直接复用既有缓存重跑 Stage 5）；回滚点 `27ccbe3`（v4.7.5）。
- **验收状态**：本机全量 `py_compile` 与防退化断言检查通过；推送后由 GitHub Actions `cpu-regression` 自动复验，随后在 Colab L4 直接重跑 `3D-07` 验证 Stage 5 通过。

---

### [2026-11-29 18:30] v4.7.5 工程稳定性、统一模型锁、光流防误判、修复闭环与一次性编码升级
- **更新时间**：2026-11-29 18:30（UTC+8）
- **更新人**：Gemini（综合第三方源码/CI 审查意见与顾朋确认方案实施）
- **版本 / Commit**：`v4.7.5`（基于 `2439f03` 提交并推送至 `main`）
- **更新内容**：
  1. **修复全部 4 类 CI 回归测试问题与三模式严格隔离**：明确划分 `full_render` / `cpu_patch` / `gpu_patch` 三种运行模式，`cpu_patch` 严禁静默加载 BiRefNet/SAM2/RAFT CUDA；修复 `test_plan_b_v47.py` `torch.nn` 依赖问题、`test_plan_b_v45.py` 缓存指纹按真实 `stage35(tech)` 依赖断言与离线子进程关闭 `birefnet_verify`、`test_plan_b_v46.py` 离线子进程与时长边界，新增 V4.7.5 专项单测。
  2. **统一模型版本锁与全链路留痕**：新增 `models/model_lock.json` 统一管理 MatAnyone2/1、BiRefNet、SAM2.1、Video-Depth-Anything、RAFT Small 与 Real-ESRGAN（支持 SHA256 校验）；Stage 3.5 与 Stage 5 记录实际解析的模型 Commit SHA，并在模型切换时显式卸载防 VRAM 共驻。
  3. **按需双向光流防高速运动/遮挡/镜切误判**：常规帧保持单向光流零额外开销，仅疑似帧触发前向-后向一致性校验与镜头切换检测；可靠光流确认运动平滑时不再因原始 `alpha_iou_prev` 误判为 D 级闪烁。
  4. **自动修复闭环 4 项核心修复**：取消 `round_accepted == 0` 提前 `break` 允许 Round 1→2→3 分级升级；统一修复前后 `refine_alpha` 标准化蒙版评价基准；补全前后双邻帧光流不劣化检查；增加 BiRefNet 自我验证偏差拦截守卫；新增 `flow_guided_interpolate` 运动补偿插值。
  5. **取消冗余中间视频编码**：启用 `--auto-repair` 时，初遍仅做逐帧三层合成预览与全帧质检（不启动 `ffmpeg` 编码），全部修复完成后统一一次性编码最终 MP4。
  6. **非阻断目标字段、4 种覆盖率与质量总表**：`profiles/{standard,premium}.json` 明确 `visual_score_blocks_delivery: false` 及 `target_average_score`/`target_frame_score`；输出 `decode / programmatic_qc / independent_model_verify / human_or_vlm_review` 4 种覆盖率及 `{ep}-quality-summary.json`。
- **更新原因**：
  1. 解决 V4.7.0 在 GitHub Actions CI 中的 4 类回归失败及 `cpu_patch` 误触 GPU 隐患；
  2. 消除自动修复单轮无采纳提前终止、蒙版基准错位、高速运动误报与 BiRefNet 自我验证偏差；
  3. 避免 `--auto-repair` 开启时的二次 `libx264` 冗余编码，为 `3D-07` Colab L4 同源盲测与批量生产做好工程收口。
- **变更文件**：
  - 新增：`models/model_lock.json`
  - 更新：`pipeline/__init__.py`、`pipeline/config.py`、`pipeline/matting.py`、`pipeline/qc.py`、`pipeline/repair.py`、`profiles/standard.json`、`profiles/premium.json`、`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v45.py`、`tests/test_plan_b_v46.py`、`tests/test_plan_b_v47.py`、`CHANGELOG.md`、`README.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：核心管线升级至 `v4.7.5`（100% 向后兼容历史 CLI 与产物，不影响云盘已成片）；回滚点 `2439f03`（v4.7.0 基线）。
- **验收状态**：全量 107 项离线回归测试（`v41/v44/v45/v46/v47`）已全部通过（0 fail, 0 error），本机全量 `py_compile` 通过；推送后触发 GitHub Actions `cpu-regression` 复验，随后在 Colab L4 执行 `3D-07` 实跑与 `model_lock.json` SHA 固化。

---

### [2026-11-29 17:30] v4.7.0 工程质量架构升级：6 模块拆分 + BiRefNet 独立交叉复核 + RAFT 光流 + 12 维 S/A/B/C/D 评分 + 自动修复闭环
- **更新时间**：2026-11-29 17:30（UTC+8）
- **更新人**：Gemini（按顾朋审定方案设计与实施）
- **版本 / Commit**：`v4.7.0`（基于 `9a7ffc8` 提交并推送至 `main`）
- **更新内容**：
  1. **6 大核心模块解耦与双质量档位配置**：新建 `pipeline/`（`config.py`、`overlays.py`、`matting.py`、`qc.py`、`repair.py`、`delivery.py`）与 `profiles/standard.json`（10s/3 轮修复）、`profiles/premium.json`（20s/5 轮修复+懒加载 SAM2），保留 `scripts/plan_b_render_v4.py` 作为 100% 向后兼容 CLI 与导出门面。
  2. **Stage 3.5 BiRefNet 全帧独立交叉复核**：严格分离生产模型（MatAnyone2）与复核模型（BiRefNet 1024 FP16 批量推理，0 新增依赖），逐帧比对核心 IoU、召回率、耳/头上区召回率与背景误抠率，差异帧自动落盘参考蒙版。
  3. **光流运动补偿时序质检**：GPU 优先启用 `torchvision.models.optical_flow.raft_small` FP16（0 新增依赖），CPU 自动切换 OpenCV `DISOpticalFlow`，通过光流 warp MAE 区分猫咪快速运动与真实抠图闪烁。
  4. **12 维 S/A/B/C/D 评分卡 + Veto-First 一票否决**：逐帧输出 12 维得分与等级（`S/A/B/C/D`），严重缺陷一票否决强制判 `D/FAIL`，等级印在 100% 编号复核接触表上。
  5. **`--auto-repair` 多轮自动修复闭环 + 回滚守卫 + 懒加载 SAM2**：合并连续异常区间、按轮递增策略、修复前后及相邻帧不劣化自动回滚、永久写入 `{ep}-repair-history.jsonl`，并在重度持续漏抠时支持懒加载 SAM2 重定位（不可用时显式告警并干净回退 BiRefNet）。
  6. **按需跳过深度估计 + 局部破框区域**：`pop_t` / `pop_frame_start` / `border_touch` 自动跳过 Stage 4 深度估计；新增 `pop_region`（`all` | `top_only` | `bottom_only`）。
  7. **Notebook 与全套离线回归测试**：更新 `notebooks/PlanB_Colab_Runner.ipynb` 接入 v4.7.0 全部参数与 12 维评分展示；新增 `tests/test_plan_b_v47.py` 并挂载到 `tests/test_plan_b_v44.py` 供 CI 自动执行。
- **更新原因**：
  1. 吸收第三方 v4.6 工程化方案中的高价值设计（生产/复核分离、光流运动补偿、12 维分级+一票否决、连续区间自动修复闭环与回滚、模块化配置、按需深度与局部破框），在不引入脆弱依赖、不牺牲稳定性的前提下大幅提升工程质量与自动化成片率；
  2. 解决单模型自查无法发现稳定漏抠耳朵/误抠背景的盲区，以及单文件过长不利维护的问题。
- **变更文件**：
  - 新增：`profiles/standard.json`、`profiles/premium.json`、`pipeline/__init__.py`、`pipeline/config.py`、`pipeline/overlays.py`、`pipeline/matting.py`、`pipeline/qc.py`、`pipeline/repair.py`、`pipeline/delivery.py`、`tests/test_plan_b_v47.py`
  - 更新：`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v44.py`、`CHANGELOG.md`、`README.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：核心管线升级至 `v4.7.0`（100% 向后兼容 `v4.1`–`v4.6` CLI 与测试接口，不影响云盘已成片）；回滚点 `9a7ffc8`（v4.6.0 基线）。
- **验收状态**：本机 `py_compile` 全量模块/脚本/测试及 Notebook 编译通过；推送后由 GitHub Actions `cpu-regression` 自动执行全套 5 份离线回归测试（`v41/v44/v45/v46/v47`），随后在 Colab L4 对 `3D-07` 实跑验收。

---

### [2026-11-29 16:40] v4.6.0 完整代码落地：手法收敛 A/F + 全帧 100% 复核 + 按帧序号修复 + `-16 LUFS` 响度规范化
- **更新时间**：2026-11-29 16:40（UTC+8）
- **更新人**：Gemini（按顾朋拍板设计与完整实施）
- **版本 / Commit**：`v4.6.0`（基于 `fbc7249` 提交并推送至 `main`）
- **更新内容**：
  1. **手法收敛与 25 集重排**：`scripts/plan_b_render_v4.py` 仅保留 `A` / `F1` / `F2`，彻底删除 `B` / `C` / `D` / `E` 分支及冗余辅助函数，落地 25 集重排表（A 13 / F1 11 / F2 1）。
  2. **全帧 100% 程序化硬扫与编号复核包**：Stage 5 逐帧审计全部 `0..N-1` 帧输出 `{ep}-frame-qc.json`（5 项指标：`alpha_flicker` / `fg_area_jump` / `border_ghosting` / `floating_blob` / `pop_drop`），生成 6 张 `8×5` 带 `#000`–`#239` 序号的全帧复核接触表（`{ep}-全帧复核/sheet_*.jpg`）及疑似问题帧原分辨率 `[Raw | Alpha | Composited]` 三联诊断图。
  3. **按问题帧序号定点修复与修图缓存**：新增 `frame_fixes.json` 解析与 7 种定点修复动作（`interpolate_alpha`、`tighten_edge`、`fill_holes`、`override_pop`、`re_segment_birefnet`、`replace_alpha`、`replace_frame`），新增 `--export-review-cache`（持久化 Stage 1–4 缓存与 `pha.tar`）及 `--patch-frames`（免重跑 Stage 1–4，纯 CPU 秒级局部修复）。
  4. **音频响度统一**：`build_audio_args` 默认接入 `-16 LUFS` 响度规范化 + `-3 dB` 硬限幅器，解决 `3D-07` 音量偏热（`-2.8 dBTP`）问题。
  5. **测试、CI、Notebook 与文档留痕**：更新 `tests/test_plan_b_v41/v44/v45.py`，新增 `tests/test_plan_b_v46.py` 并接入 `.github/workflows/cpu-regression.yml`；更新 `notebooks/PlanB_Colab_Runner.ipynb`、`CHANGELOG.md`、`README.md`、`docs/v4.6.0-requirements.md`、`docs/v4.5.0-usage-issues.md` 及本留痕台账 `docs/UPDATE_LOG.md`。
- **更新原因**：
  1. 解决原 `2fps` 抽样质检漏帧误差大、以及「每 2 秒一组按时间修图」粒度过粗易误伤正常帧的问题；
  2. 清理已放弃的 B/C/D/E 手法死代码，收敛维护成本并提升 A/F 全帧精检准确率；
  3. 统一 25 集听感音量（修复 `3D-07` 偏热）；
  4. 建立每次 GitHub 更新必记的文档留痕机制。
- **变更文件**：
  - `scripts/plan_b_render_v4.py`
  - `notebooks/PlanB_Colab_Runner.ipynb`
  - `tests/test_plan_b_v41.py`、`tests/test_plan_b_v44.py`（已自动引入 v4.5/v4.6 全套测试供 CI 执行）、`tests/test_plan_b_v45.py`、`tests/test_plan_b_v46.py`
  - `CHANGELOG.md`、`README.md`、`docs/UPDATE_LOG.md`、`docs/v4.6.0-requirements.md`、`docs/v4.5.0-usage-issues.md`
- **影响范围与回滚点**：核心渲染管线升级至 `v4.6.0`（破坏性移除 B/C/D/E 手法；不影响云盘已成片文件）；回滚点 `fbc7249`（v4.5.0 + 需求文档基线）。
- **验收状态**：本机 `py_compile` 全量脚本/测试及 Notebook 编译通过；推送后由 GitHub Actions `cpu-regression` 自动执行全套 4 份离线回归测试（含端到端 `--export-review-cache` + `--patch-frames`）。

---

### [2026-11-29 15:00] 补录 v4.5.0 实跑问题清单与 v4.6.0 初版需求文档
- **更新时间**：2026-11-29（对应提交 `fbc7249`）
- **更新人**：Muse 2 号（按顾朋看片反馈记录）
- **版本 / Commit**：`fbc7249`（基线 `d37d5ff`）
- **更新内容**：
  - 新增 `docs/v4.5.0-usage-issues.md`，汇总 2026-11-29 v4.5.0 两轮实跑（`3D-03/06` 与 `3D-07/08/09/10/13`）的 16 项使用与代码观察。
  - 新增 `docs/v4.6.0-requirements.md`，记录仅保留手法 A 与 F（删除 B/C/D/E）、25 集重排表及初版每 2 秒修图设想。
- **更新原因**：沉淀 v4.5.0 实跑暴露的驱动、渲染、黑框细节及代码冗余问题，作为 v4.6.0 规划输入。
- **变更文件**：
  - `docs/v4.5.0-usage-issues.md`
  - `docs/v4.6.0-requirements.md`
- **影响范围与回滚点**：仅文档新增，无代码与产物影响；回滚点 `d37d5ff`。
- **验收状态**：已推送至 `origin/main`（`fbc7249`）。

---

### [2026-11-29] v4.5.0 阶段隔离磁盘缓存、Colab Python 3.13 修复与全链路可观测性
- **更新时间**：2026-11-29（对应提交 `d37d5ff`）
- **更新人**：顾朋 / Gemini
- **版本 / Commit**：`v4.5.0` / `d37d5ff`
- **更新内容**：落地 Stage 1–5 子进程物理隔离、`pha/00000.png..` 磁盘流式无损遮罩缓存、Colab Python 3.13 `omegaconf` 与 `MatAnyone2` 纯源码加载修复、实时日志流式输出与 5 秒资源探针。
- **更新原因**：彻底解决 v4.4.0 在 Colab L4 连跑时的日志吞没、`omegaconf` 版本撕裂崩溃及跨阶段内存累积问题。
- **变更文件**：`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v45.py`、`CHANGELOG.md` 等。
- **影响范围与回滚点**：核心渲染管线升级，已通过离线回归测试及 Colab L4 实跑（7 集全部 `passed`）；回滚点 `cce5fba`。
- **验收状态**：CI 回归通过 + Colab L4 实跑 7 集通过（3D-03/06/07/08/09/10/13）。
