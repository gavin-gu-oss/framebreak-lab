# Kaggle T4 临时渲染通道（Temporary Render Channel）

> **状态：临时方案（2026-11-29 启用）**
> **适用版本：v4.8.0（管线代码仍为 v4.7.6，未改动）**
> **主通道仍是 Colab L4；Kaggle 仅为 Colab L4 无空位时的临时并行通道。**

---

## 为什么这么做（原因）

2026-11-29 晚，Colab L4 持续无空位：

- 当晚 20:29–21:28 的重试循环共 10 轮，**一次 L4 都没分到**（4 次根本没后端 `NO_BACKEND`，6 次分到 T4、按铁律立即终止断开），五集批量（3D-03~07）从未开始渲染。
- Colab 没有「只接受指定 GPU、不接受其他」的开关：选了 L4 但没空位时，它会静默降级给 T4，只在页面顶上弹横幅提示。驱动只能事后查端点、分到 T4 就断开，无法从源头拒绝。
- 当晚 Colab 积分余额 117.49，10 轮失败均在 25–50 秒内检出、**0 积分消耗**，但时间在空转。

用户 2026-11-29 20:48 拍板：「我拒绝 T4 是在 Colab 这边，特殊情况以我意见为准，现在立刻在 Kaggle 跑起来」——即 **T4 禁令只管 Colab；Kaggle 用 T4 是用户当次授权的特殊情况**。随后 21:27 用户再令：停止 Colab 重试，改走 Kaggle；顺利则五集全在 Kaggle 做完，不顺则凌晨再抢 Colab。

## 实测结论（为什么 Kaggle T4 可行）

- **3D-04 在 Kaggle Tesla T4 上完整跑通（v3，2026-11-29 21:24）**：17.6 分钟，Stage 1–5 全过，无 OOM，QC 通过，成片 1080×1920/24fps/10.0s。**T4（14.6 GB 显存）跑 Plan B 是可行的**，至少 3D-04 这一集。
- 因此 Kaggle 可作为 Colab 之外的并行渲染通道，专用于消化 Colab L4 无空位时的积压批次。

## 怎么做（执行方式）

- **平台与工具**：Kaggle 官方云平台（kaggle.com），内核跑在 Kaggle 云上的 Tesla T4；控制用官方 `kaggle` CLI（pip 安装），非第三方工具。
- **源片数据集**：`gavin409477287/planb-3d0307-source`（5 个源片，约 24 MB），每集一个内核（`planb-kaggle-t4-3d-03` … `planb-kaggle-t4-3d-07`），`enable_gpu=true`、`enable_internet=true`、`is_private=true`。
- **管线版本**：跑的是仓库 `main` HEAD 的 v4.7.6 代码（克隆后在 Kaggle 侧运行），仓库本体未改动。
- **执行脚本**：本地 `/tmp/kaggle-planb-run*/run-3dXX.py`（执行工具，不进仓库）；只改 Kaggle 侧副本，**仓库本体一律不动**。

## 注意点（必读）

### 1. T4 禁令的适用范围
- **Colab 侧 T4 依然禁用**：Colab 只接受 L4（实在没有才用 A100），分到 T4 立即终止，这条铁律不变。
- **Kaggle T4 是用户特批的临时例外**，仅限本次五集批量（2026-11-29 20:48 授权）。不要把「T4 可用」推广回 Colab，也不要默认以后都用 Kaggle T4。

### 2. Kaggle 并发上限：同时最多 2 个 GPU 任务
- 推送第 3 个会直接报错：`Maximum batch GPU session count of 2 reached`。
- 五集只能 2 个 2 个地跑：先推 2 个，等其中一个完成（COMPLETE）空出位置再推下一个。不要并行推 3 个以上。

### 3. Kaggle 会剥掉数据集文件名的中文字符
- 源片原名如 `3D-04-初版成片-R2.mp4`，上传到 Kaggle 数据集后变成 `3D-04--R2.mp4`（「初版成片」被去掉）。
- 管线预检要求源片文件名匹配 `3D-XX-初版成片[-R*].mp4`（含中文），直接拷过去会预检失败（`No approved raw clip found`）。
- **修复**：暂存后把文件重命名回带中文的原名再跑渲染（脚本里已做）。各集原名：03=`3D-03-初版成片-R5.mp4`、04=`3D-04-初版成片-R2.mp4`、05=`3D-05-初版成片-R3.mp4`、06=`3D-06-初版成片.mp4`、07=`3D-07-初版成片.mp4`。

### 4. 数据集挂载路径不是 `/kaggle/input/<slug>/`
- 实际挂在 `/kaggle/input/datasets/<用户名>/<数据集 slug>/`（如 `/kaggle/input/datasets/gavin409477287/planb-3d0307-source/`）。
- 找源片必须用递归 glob（`/kaggle/input/**/*.mp4`），单层 glob（`/kaggle/input/*/3D-*.mp4`）会返回空、导致 `FATAL: no source video`。

### 5. VRAM 闸门绕过只动 Kaggle 侧副本，仓库本体不动
- 管线 `scripts/plan_b_render_v4.py` 自带断言 `"T4" not in GPU_NAME and VRAM_GB >= 22.0`（注释称 T4 16GB 会 OOM），Kaggle T4 实测 14.6 GB。
- 绕过方式：克隆仓库后，**只改 Kaggle 侧副本**的闸门断言，仓库本体（GitHub `main`）的断言与「T4 禁止」口径保持不变。不要把绕过提交进仓库。

### 6. BGM：测试版不带 BGM，正式交付要补
- 本次 Kaggle 测试为验证 T4 能力，`--bgm-dir` 指向空目录，成片只有源音频（manifest 里 `audio.bgm: null`）。
- 按 Plan B 硬规则，正式成片应混 `_BGM库` 纯器乐（-15 dB，尾段 0.5s 淡出）。补 BGM 的两种做法：重跑时带上 BGM 数据集，或成片出来后本地用 ffmpeg 混音。归档前须确认 BGM 已补。

### 7. Kaggle GPU 排队可能拥堵
- 3D-03 v4 曾连续排队 30 分钟以上未分到卡（`KernelWorkerStatus.QUEUED`），不是代码失败，是 Kaggle GPU 队列拥堵。
- 排队久不等于挂了，先查状态、不要反复重推（重推会重新排队）。

### 8. Kaggle GPU 额度与 1 号共享
- Kaggle 免费档每周 GPU 30 小时（2×T4）+ TPU 20 小时，**全账号与 1 号竞赛共享一池**。
- 原规则是 Kaggle 只做 alpha/评测（48 小时内 ≤3 小时、给 1 号让路）；本次五集批量是用户特批的例外。跑批量前注意剩余额度，跑完及时汇报消耗，避免挤占 1 号竞赛用量。

### 9. 失败时回 Colab 的约定
- 若 Kaggle 这边不顺（排队过久、连续失败、爆显存等），按用户 2026-11-29 21:27 的令，**凌晨再抢 Colab L4**（恢复每 5 分钟重试循环），不要在 Kaggle 上无限重推硬扛。

### 10. 归档与质检不变
- 每集交付仍按 Plan B 规范：成片 + 封面底图 + 封面 3 选 1 + 质检拼图 + manifest 等 5 件套归档回云盘对应目录；成片须经 ffprobe 自证（1080×1920/24fps/10.0s）与 Gemini 11 项终审，终审不过不标已完成。
- Kaggle 只是换了个跑渲染的地方，不改变质检、归档与台账规则。

## 本次批量状态（2026-11-29 21:30）
- 3D-04：PASSED（Kaggle T4，17.6 分钟，无 OOM，成片已下载本地，待补 BGM 后归档）。
- 3D-03 v4、3D-05 v1：已推，在排队/运行中（Kaggle 限 2 并发）。
- 3D-06、3D-07：已备好，空位出来即推。
- Colab 重试循环：已停（10 轮全空，0 积分消耗）；若 Kaggle 不顺，凌晨恢复抢 Colab。
