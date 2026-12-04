# V16 剩余任务本地 RTX 5070 Ti 执行方案（供 Codex 直接执行）

> 生成时间：2026-12-03 08:20 CST
> 目标工作目录：`E:\SNN\wujie-action`
> 专用解释器：`E:\SNN\wujie-action\.venv\Scripts\python.exe -X utf8`

---

## 一、云端与本地现状盘点（已核对真实日志，勿重复试错）

### 1. 云端 Colab（`wujie-action-colab/v16_runs`）昨晚真实记录
- **`exp03`（kuokuant 5-region ViT-S Readout）**：**已跑完**，OOF `54.09%`（F1 `40.51%`），Full Val `50.86%`（F1 `37.35%`），精度过低，**放弃，勿重跑**。
- **`exp02`（R(2+1)D-34 32f FrozenBN）**：**已证伪崩坏**，云端跑了 3.5 折（每折 16 轮），因深层 BN 锁死导致全程不收敛，准确率卡在 `9.9%~19.1%`（F1 `0.56%~3.51%`），**直接剔除，严禁在本地重跑**。
- **`exp07`（Focus-Query Hand-ROI DualView ViT-B）**：**全场最强新信号，但半路断联未落盘**。云端实测单折极强：`fold_0` `72.52%`（F1 `65.57%`）、`fold_1` `71.19%`（F1 `66.86%`）、`fold_2` `74.27%`（F1 `66.62%`）、`fold_3` 跑到 `ep08` `72.05%` 时 Colab 会话断开，因备份逻辑写在全流程末尾导致权重丢失；今早重连仅分到禁用的 T4 停在 `CELL1_OK`。**必须在本地完整跑完**。
- **`exp04 / exp05 / exp06 / exp08 / exp09`**：云端因前面阻塞与断联**完全未执行**。

### 2. 本地昨晚队列（`runs/v16_local_queue`）现状
- 4 个模型已全部跑完：`miw_uniformer`（21.22M, OOF `60.35%`）、`depth_ir_tsm`（23.59M, OOF `51.53%`）、`ir_x3d`（3.06M, OOF `63.56%`）、`hand_x3d`（3.06M, OOF `58.75%`）。
- 昨晚 `fusion_report.json` 仅在这 4 个弱模型内部融合（最高 `68.03%`），**尚未将 3.06M 的 `ir_x3d` / `hand_x3d`（及 `runs/v15_x3d_superv15`）与 91.57M 的 V15 冠军主力做 `<= 100M` 联合融合/路由测试**。

### 3. 两个现有标杆（不可覆盖修改）
- **V15 双视图冠军**：`submission/v15-champion-20261202`，原图验证 **`354/466 (75.97%)`**，Macro F1 **`73.86%`**，总参数 **`91,567,844`**（剩余预算 **`8,432,156`**）。
- **V8 三分支标杆**：`submission/v8-vitb-3branch-7639-20261130`，原图验证 **`356/466 (76.39%)`**，Macro F1 **`73.51%`**，总参数 **`98,973,064`**。

---

## 二、执行前必须规避的 3 个代码坑与裁剪决策

1. **砍掉无效耗时任务（省下约 3.5 小时）**：
   - **不跑 `exp02`**（已崩坏证伪）、**不跑 `exp03`**（已跑完过弱）、**不跑 `exp06`（`swin3d_t` 27.9M / `mvit_v2_s` 34.5M）**——前期已多次验证单模仅 `59%~63%`，且参数量超过 `8.43M`，根本无法与 `91.57M` 的 ViT-B 主塔组成合法 `<=100M` Twin-Tower。
2. **严禁直接按默认参数跑 `exp08` 的 4-fold OOF（严重数据泄漏 Bug）**：
   - `tools/v16_night/exp08_train_rla_anchor_soup.py` 默认 `--anchor-ckpt submission/v15-champion-20261202/model.pt` 是在**全量 1,995 条训练集**上训出来的模型！用它初始化跑 `fold_0..3` 会造成验证折受试者严重泄漏，产生虚高 OOF 并污染 `exp09` 融合权重。**本次队列跳过 `exp08` OOF**（若想做 RLA Full Soup，只能单独对 `c4_seed*` 各折对应权重做，勿混入 `v15-champion/model.pt`）。
3. **12 GB 显存安全参数与缓存路径**：
   - 本地 `E:\SNN\wujie-action\cache\` 下所有缓存（`crop16-224-irc-v13`、`crop16-224-upper-irc-v14`、`v15_16f_224_hand_irc`、`v15_32f_192_irc`、`v16_16f_224_miw`）均已就绪，**无需运行 `exp01` 或 `v15_build_caches.py`**。
   - 跑 `exp07`（双视图 ViT-B）在 12 GB 5070 Ti 上**必须用 `--batch 2 --grad-accum 8`**（不要用云端 L4 的 `--batch 4 --grad-accum 4`，避免爆显存触发共享内存降速）；Windows 下保持 `num_workers=0, pin_memory=False`。

---

## 三、Codex 按序执行清单（预计总耗时 4.5–5.5 小时）

请编写一个带实时状态落盘（如 `runs/v16_remaining_local_queue/status.json`）与异常隔离的顺序编排器，依次执行以下 4 步：

### Step 0：零训练即时融合探针（约 3 分钟，立刻出首批结果）
编写轻量评测脚本 `tools/v16_night/eval_v15_plus_light_experts.py`：
1. 读取 V15 主力无泄漏 4-fold OOF（`runs/v15_from_colab/c1_4fold_oof.npz` 或对应双视图 OOF）与 V15 在 466 验证集上的预测 logits；
2. 联合本地已就绪且能塞进剩余 `8,432,156` 参数预算的 3 个轻量专家：
   - `runs/v15_x3d_superv15`（`3,056,634` 参数，复用已有 `yolo11n.pt`，零额外检测器参数）
   - `runs/v16_local_ir_x3d`（`3,056,634` 参数，复用已有 `yolo11n.pt`）
   - `runs/v16_local_hand_x3d`（`3,056,850` 参数 + 额外 `yolo11n-pose.pt` `2,874,462` 参数 = 新增 `5,931,312` 参数；`91,567,844 + 5,931,312 = 97,499,156 <= 100,000,000` 合法！甚至 `V15 + ir_x3d` 仅 `94,624,478` 参数）
3. **严格仅在 1,995 条 4-fold OOF 上**拟合温度缩放、非负融合权重（Simplex）以及低置信度 margin 路由阈值 `tau`（重点观察 `18_Write, 22_Turn_pages, 24_Use_a_mobile_phone, 26_Play_games, 35_Do_lunges`），输出 `runs/v16_eval/step0_v15_light_probe.json` 记录 OOF 与 466 验证集表现。

### Step 1：头号主力 `exp07` Focus-Query Hand-ROI DualView ViT-B（约 2.2 小时）
云端已验证单折 `71.2%~74.3%` 的最强新模型（全身 `1.4x` + 姿态手腕 ROI + 8 个 `FocusQueryResidual`）：
```powershell
E:\SNN\wujie-action\.venv\Scripts\python.exe -X utf8 tools\v16_night\exp07_train_focus_handroi_vitb.py `
  --full-cache cache\crop16-224-irc-v13 `
  --hand-cache cache\v15_16f_224_hand_irc `
  --out-dir runs\v16_focus_handroi_vitb `
  --epochs 12 `
  --batch 2 `
  --grad-accum 8 `
  --lr 6e-5 `
  --train-full `
  --resume
```
- **检查点**：确认产出 `runs/v16_focus_handroi_vitb/oof.npz`、`oof_metrics.json`、`full/swa_top3.pt`、`full/val_eval.npz`。
- **注意参数核算**：该模型分类器约 `88.94M` + `yolo11n.pt (2.62M)` + `yolo11n-pose.pt (2.87M)` = 约 `94.44M <= 100M`（剩余约 `5.56M` 仍可再挂 1 个 `3.06M` 的 `X3D-M` 专家！）。

### Step 2：高性价比双视图副塔 `exp04` DualView ViT-S（约 1.4 小时）
全身 `1.4x` + 上半身双视图 `VideoMAEv2 ViT-S`（分类器约 `22M`）：
```powershell
E:\SNN\wujie-action\.venv\Scripts\python.exe -X utf8 tools\v16_night\exp04_train_dualview_vits.py `
  --full-cache cache\crop16-224-irc-v13 `
  --upper-cache cache\crop16-224-upper-irc-v14 `
  --out-dir runs\v16_dualview_vits_superv15 `
  --epochs 14 `
  --batch 4 `
  --grad-accum 4 `
  --train-full `
  --resume
```

### Step 3：高时序互补副塔 `exp05` Falcons Masked Dual-Window ViT-S（约 1.2 小时）
基于 32 帧缓存的均匀 16 帧 + 中心密集 16 帧双时间窗 + 20% tube token masking（分类器约 `22.1M`，专补瞬态翻页/看表动作）：
```powershell
E:\SNN\wujie-action\.venv\Scripts\python.exe -X utf8 tools\v16_night\exp05_train_falcons_masked_dualview.py `
  --cache32 cache\v15_32f_192_irc `
  --arch vit_s `
  --out-dir runs\v16_falcons_masked_dualwin `
  --epochs 14 `
  --batch 4 `
  --grad-accum 4 `
  --train-full `
  --resume
```

### Step 4：全量合法组合严格 OOF 融合与 466 原图端到端终极对决（约 15 分钟）
升级并运行 `exp09`（建议新建 `tools/v16_night/exp09b_full_legal_showdown.py`，不要破坏原文件）：
1. **汇总全部无泄漏候选池**：
   - ViT-B 主塔级：`V15_anchor`（`91.57M`）、`v16_focus_handroi_vitb`（`~94.44M` 含双检测器）；（额外测试：若将 `V15` 与 `focus_handroi_vitb` 共享底层 ViT-B 主干是否可行，或各自独立带轻量副塔）
   - 20M 级中型专家：`v16_dualview_vits_superv15`（`~22M`）、`v16_falcons_masked_dualwin`（`~22.1M`）、`v16_local_miw_uniformer`（`21.22M`）
   - 3M 级超轻专家：`v15_x3d_superv15`（`3.06M`）、`v16_local_ir_x3d`（`3.06M`）、`v16_local_hand_x3d`（`3.06M`）
2. **精确参数门禁**：对任意子集组合，精确计算 `sum(classifier_numel) + unique_detectors_numel <= 100,000,000`（其中 `person=2,624,080`，`pose=2,874,462`，同种检测器在单包内共享只计一次）。
3. **零泄漏拟合**：仅在 1,995 条 4-fold OOF（按 `sample_id` 严格对齐）上拟合温度与融合权重 / 路由阈值 `tau`（最大化 `OOF_acc + 0.25 * OOF_macro_f1`）。
4. **466 段原始图像端到端复验（硬性门槛）**：
   - 缓存 `val_eval.npz` 有 `uint8` 量化偏差，不能作为最终结论。
   - 取 OOF 排名前 3 的合法组合，在 `data/raw/validation` 466 段原始 PNG 目录上跑真实 `Model.predict` 端到端评测，对比 `v15-champion-20261202`（`354/466, F1 73.86%`）与 `v8-vitb-3branch-7639-20261130`（`356/466, F1 73.51%`）。
   - 仅当原图端到端结果在准确率或综合比赛得分上明确超越现有标杆时，使用 `exp10_hardened_packager.py` 打包至全新目录 `submission/v16-champion-20261203` 并跑通 `tools/offline_probe.py` 离线校验。

---

## 四、给 Codex 的硬性合规提醒
- 严禁读取或触碰任何测试集；严禁在 466 验证集上挑 epoch、调融合权重或调路由阈值 `tau`。
- 严禁引入 `transformers`、`sklearn`、`pytorchvideo` 依赖，保持官方环境（PyTorch 2.5.1+cu118 / Python 3.10）100% 兼容。
- 严禁修改或覆盖 `submission/v15-champion-20261202` 与 `submission/v8-vitb-3branch-7639-20261130`。
- 长任务运行期间每 5–10 分钟更新一次进度日志/状态文件，便于随时查看。
