# V16 云端训练接力指南（给另一台电脑上的 Antigravity）

> **用途**：把本文件直接发给另一台电脑上的 Antigravity，即可无缝继续指导用户启动、监控、排错并回收 V16 全部云端训练产物。

---

## 一、当前状态与阻塞原因（截至 2026-12-02 21:11 CST）

1. **代码与同步包已全部就绪并验证**：
   - `optimized/v16_r2plus1d.py` 与 `tools/v16_night/exp01..exp10` 已完成编译、冒烟测试、Codex 只读审计及 P1 修复，并打成同步包上传至 Google Drive。
   - 已有封存好的 V15 冠军基线（不可改动）：`75.9657%` 原始 PNG 验证准确率（354/466），`73.8640%` Macro-F1，`91,567,844` 参数。
2. **云端尚未开跑的原因**：
   - 先前多次尝试连接及旧笔记本秒断，触发了 Colab 账号的**临时 GPU 分配冷却**。
   - 已验证 `CPU` 运行时可秒连，但 `L4` / `G4` / `A100` 暂卡在 `Connecting...`。
   - **不要频繁反复点击连接 GPU**，建议让账号静置 **20–30 分钟**（或在非高峰时段连接）再只点一次连接。

---

## 二、Google Drive 现有文件清单（目录 `wujie-action-colab`，ID: `1mrtNDzvF0WBOuh91Agv6DKcAjunVaMt8`）

| 文件 / 文件夹 | Drive ID | 大小 / 说明 |
| :--- | :--- | :--- |
| `wujie_raw_data.tar` | `1eOhC6WPdVqlXrdTOPhxf8eys_lROiphp` | `4.7 GB`，解压出 `data/raw/...` |
| `wujie_code_weights.tar` | `1-V-rJgfFPU82R1zqZ48WsAbamefAS12m` | `1.9 GB`，解压出 `weights/...` 与基础代码 |
| `v16_sync.tar.gz` | `1e90bRPBshUROPtY-CXET82Q9H3rBJnhe` | `1.78 MiB`（31 个文件），含全部 `tools/v16_night/*.py`、`Super-V15` OOF、噪声权重等最新代码 |
| `v16_runs/` | `1DDTWQJOhyXq6yxACQbQr4Qr5CPRtlyaf` | 云端输出目录（训练时会实时写入 `heartbeat.txt`、`night_all.log`、各 `v16_*` 目录与 `v16_eval/`） |
| **`V16_Colab_L4_Safe_Night.ipynb`** | `11Grwydz0bmtF2B_INqnfMUD5Ngtp8-Tp` | **推荐主入口（安全防秒断单卡全量过夜版）**：https://colab.research.google.com/drive/11Grwydz0bmtF2B_INqnfMUD5Ngtp8-Tp |

> 注意：不要覆写 `wujie_raw_data.tar`、`wujie_code_weights.tar` 或历史 `v15_runs` 文件夹；也不要再使用早期带 `machine_shape: hm` 的旧笔记本。

---

## 三、GPU 选型与启动操作规范

1. **硬件加速器选择**：
   - **首选：`L4 GPU`（关闭 High-RAM，用标准内存）** —— 24 GB 显存、原生 `bf16`、约 3 CU/小时，整套全量串行约 **8.5–9.5 小时（26–30 CU）**，最稳最省点数。
   - **加速备选：`A100 GPU`** —— 若刚好能抢到，全套约 3.5–4.5 小时即可跑完（代码完全兼容）。
   - **兜底备选：`G4 GPU`** —— 若 L4 冷却未过且 G4 可连，可用。
   - **禁用：`T4 GPU`（16 GB 易 OOM 且无原生 bf16）、`CPU`、`v5e-1 TPU`、`v6e-1 TPU`**。
2. **启动步骤**：
   1. 若先前连过 CPU，先在 Colab 右上角 **管理会话 (Manage sessions)** 终止所有旧会话，等待 20–30 分钟冷却期结束。
   2. 打开 `V16_Colab_L4_Safe_Night.ipynb`，右上角选 **L4 GPU（标准内存）**，点击 **全部运行 (Run All)** 并批准 Google Drive 挂载授权。
   3. **确认开跑后再关机**：观察 Cell 1 输出 `CELL1_OK ...`，且 Cell 2 开始打印 `[0a/9] Cache v16_32f_128_irc` 并写入 `v16_runs/heartbeat.txt` 后，用户即可安全关机（Colab 付费后台会继续运行）。
3. **安全门禁机制**：
   - 该笔记本采用纯 Python `Popen` 逐行流式刷写 `night_all.log` 与 `heartbeat.txt`。
   - Cell 3 只有在检测到 `heartbeat.txt` 包含 `FINISHED_OK` 且 `v16_runs/` 下至少有 1 个 `v16_*` 目录时，才会在 30 秒后调用 `runtime.unassign()` 自动停机；若失败则保留现场不释放。

---

## 四、`V16_Colab_L4_Safe_Night.ipynb` 内部完整任务队列

1. **阶段 0（建缓存，失败即终止）**：
   - `exp01_build_miw_and_32f_caches.py --targets v16_32f_128_irc --workers 8`
   - `tools/v15_build_caches.py --targets v15_16f_224_full140_irc v15_16f_224_upper_irc v15_16f_224_hand_irc v15_32f_192_irc --workers 8`
2. **阶段 1–8（每跑完一项立刻 `--drive-backup` 到 `v16_runs/`）**：
   - `[1/9]` `exp03_train_kuokuant_vits_readout.py`：5 区域多模态 VideoMAEv2 ViT-S 特征 + 纯 PyTorch `LBFGS` 读出
   - `[2/9]` `exp02_train_r2plus1d34_frozenbn.py`：32 帧 128x128 `R(2+1)D-34`（Frozen Deep BN + Stem BN 重估 + Super-V15 KD）
   - `[3/9]` `exp07_train_focus_handroi_vitb.py`：全身 1.4x + 姿态手部 ROI `FocusQueryResidual` ViT-B
   - `[4/9]` `exp06_train_hetero_swin_mvit.py --arch swin3d_t`：四通道 Swin3D-T
   - `[5/9]` `exp04_train_dualview_vits.py`：DualView VideoMAEv2 ViT-S
   - `[6/9]` `exp06_train_hetero_swin_mvit.py --arch mvit_v2_s`：四通道 MViTv2-S
   - `[7/9]` `exp05_train_falcons_masked_dualview.py`：Team Falcons 20% tube masking + 双时间窗 ViT-S
   - `[8/9]` `exp08_train_rla_anchor_soup.py`：自动在 `v15_runs*` 中查找 `c4_seed*` 锚点并做 RLA + WiSE-FT Soup（未找到则跳过）
3. **阶段 9（融合评估）**：
   - `exp09_eval_v16_twintower_and_agent.py`：输出 `v16_runs/v16_eval/v16_showdown_report.json`

> **断点续跑提示**：如果训练中途虚拟机被回收或重启，先列出 Drive `v16_runs/` 下已完整产出的 `v16_*` 目录，重跑时跳过已完成项（或直接在原本地 `/content/wujie-action/runs/` 存在时利用 `--resume` 跳过已完成的 fold）即可，避免重复消耗计算单元。

---

## 五、另一台电脑上的监控与收尾指令

1. **查询进度（用 `gdrive` 命令行，不要高频轮询以防触发 Drive API 每分钟 403 `rateLimitExceeded` 限流）**：
   ```powershell
   gdrive readonly ls 1DDTWQJOhyXq6yxACQbQr4Qr5CPRtlyaf
   ```
   若里面出现 `heartbeat.txt` 或 `night_all.log` 的文件 ID，用 `gdrive readonly download <FILE_ID> --out <本地路径>` 下载查看最新进度。
2. **硬性比赛约束（不可违反）**：
   - 模型推理参数总量严格 `<= 100M`；
   - `code.zip` 严格 `<= 20 MiB`（解压 `<= 64 MiB`，文件数 `<= 256`）；
   - 严禁使用 466 条官方验证集参与训练、挑 epoch、拟合融合权重或调路由阈值 `tau`（全部拟合必须仅在 1,995 条 4-fold OOF 上完成）；
   - 官方环境离线运行，禁止依赖 `transformers`、`sklearn`、`pytorchvideo`。
3. **最终收尾（全部跑完后）**：
   - 从 `v16_runs/` 下载新模型与 `v16_eval/v16_showdown_report.json`；
   - 若出现明确超越 V15 冠军（`75.9657%`）的 `<= 100M` 单模型或 Twin-Tower 组合，再使用 `exp10_hardened_packager.py` 打包并执行离线全量核验。
