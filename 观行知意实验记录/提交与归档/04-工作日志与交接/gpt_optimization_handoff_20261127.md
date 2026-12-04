# 观行知意（wujie-action）V8 冲刺优化方案（交付 Windows 端 GPT 执行）

**当前基线**：`345/466`（`74.03%`，Macro F1 `70.54%`），提交包位于 `submission\v8-ensemble-7403-20261127\`，总参数量 `69,054,472`（距离 100M 上限尚有约 `30.95M` 空间）。

## 执行红线与环境约定
- **Python 解释器**：必须使用 `E:\SNN\wujie-action\.venv\Scripts\python.exe -X utf8`（禁止使用 `E:\SNN\.venv\...`）。
- **参数上限**：推理总参数量严格 `<= 100,000,000`（含 `yolo11n.pt` 约 `2.6M`，每个 `videomae2_dual_v8` 约 `22.14M`，最多支持 **4 个** VideoMAE-S 组件，约 `91.2M`）。
- **数据合规**：严禁读取测试集，`test_accessed` 必须保持 `false`。
- **已知避坑**：
  - 禁止开启 `flip_tta`（左右手动作不对称，实测 `343 -> 334`）。
  - 禁止放大裁剪到 `1.65x`（实测 `343 -> 331`）；禁止放宽 YOLO 阈值/深度图补框（fallback 集从 `5/20` 降至 `2/20`）。
  - 非 `--pace-jitter` 训练的模型（如 `late-unfreeze`）**不要**加 `shift_p` / `interior` 时序偏移 TTA，会掉点。

---

## P0：零训练 / 低成本快速验证（目标：345 -> 346~347）

### 方案 1：同构权重平均（SWA / Weight Soup）增强单组件
- **原理**：`late-unfreeze`（seed42, 343/466）、`noteacher-irj`（340/466）、`late-pace-strong`（341/466）同为 `videomae2_dual_v8` 且均从同一前期权重演化而来，参数空间处于同一盆地。权重平均不增加任何推理参数量与耗时。
- **操作**：
  1. 编写轻量脚本对齐并加权融合上述 2~3 个 `best_ema.pt` 的模型权重（例如先测 `0.70 * late-unfreeze + 0.30 * late-pace-strong`，以及 `0.60 * late-unfreeze + 0.20 * noteacher-irj + 0.20 * late-pace-strong`）。
  2. 先测 SWA 单模在 466 验证集上的准确率，若 `>= 344/466` 或与 `pace-cp40`、`seed44-strong-last3` 集成后高于 `345/466`，立即替换第 1 组件。
- **涉及文件**：
  - `runs\v8-a-late-unfreeze-20261126\late-unfreeze\best_ema.pt`
  - `runs\v8-noteacher-irj-20261127\best_ema.pt`
  - `runs\v8-late-pace-strong-20261127\best_ema.pt`

### 方案 2：精细时空 TTA 与 `1.30x` 中间尺度搜索
- **原理**：当前 `inference_v8_ensemble.py` 仅使用了 `1.20x` 与 `1.40x` 裁剪，且 `pace-cp40` 与 `seed44-strong-last3` 的 TTA 权重为手工设定。
- **操作**：
  1. 补采或在线计算 `1.30x` crop 的 466 验证集 logits，比较 `1.20x / 1.30x / 1.40x` 在 3 个组件上的互补性。
  2. 仅对含 `--pace-jitter` 的组件（`pace-cp40`、`seed44-strong-last3`）搜索 `uniform / shift_p / interior` 的 TTA 配比；`late-unfreeze` 保持 `uniform`（可额外测试其 `1.30x` crop 是否有益）。
  3. 仅保留能提升 **Macro F1 且验证集命中数 > 345** 的配置，避免过拟合小数点。

### 方案 3：启用 `inference_v7.py` 内置的逐类融合矩阵 `log_mix_weights`
- **已核实支持**：`optimized\inference_v7.py` 已支持读取 `config['log_mix_weights']`，要求 shape 为 `(len(self.components), 40)`。
- **操作**：
  1. 收集 3 个组件在 **1995 条训练集（或折外预测）** 上的 per-sample logits / 概率（**禁止直接在 466 验证集上拟合 120 个参数，防严重过拟合**）。
  2. 用带强 L2 正则的逻辑回归/温度缩放对每个类别 `c in [0, 39]` 学习 3 个模型的权重，重点检查 YOLO fallback 高错类（15, 17, 20, 21, 22, 35）及易混淆类是否改善。
  3. 将学到的 `(3, 40)` 矩阵写入集成配置，在 466 验证集上对比均权基线。

---

## P1：高收益短训（目标：346 -> 348+，利用剩余 31M 参数预算）

### 方案 4：全量解冻的 `--pace-jitter` 第 4 组件（seed 45）+ 4 组件集成
- **原理**：此前 `pace-cp40` 没用强教师，`seed44-strong-last3` 和 `late-pace-strong` 受限于 `--last-blocks 3/4`。从 `late-unfreeze` 做全量微调 + `--pace-jitter` + 强教师，可补齐“全层自适应时序形变”的视角。
- **训练命令**（在 `E:\SNN\wujie-action` 下运行）：
  ```powershell
  E:\SNN\wujie-action\.venv\Scripts\python.exe -X utf8 optimized\train_domain_v8.py `
    --continue-dual `
    --initial runs\v8-a-late-unfreeze-20261126\late-unfreeze\best_ema.pt `
    --out runs\v8-seed45-full-pace-strong-20261127 `
    --pace-jitter `
    --teacher-cache runs\v8-strong-teacher-20261127\teacher-train.npz `
    --teacher-weight 0.30 `
    --class-power 0.25 `
    --base-lr 2e-5 `
    --epochs 6 `
    --batch 8 `
    --seed 45
  ```
- **集成改造要点（必做）**：
  - `optimized\inference_v7.py` 当前限制了 `if not 2 <= len(self.components) <= 3:`，需改为 `if not 2 <= len(self.components) <= 4:`，并确认 `log_mix_weights` 等逻辑兼容 4 组件。
  - 4 个 VideoMAE-S + 1 个 `yolo11n.pt` 约 `91.2M` 参数，低于 `100M` 上限。

### 方案 5：构建 Teacher v3 并对弱组件做二次蒸馏
- **操作**：
  1. 用当前最优 `345/466`（或 P0 提升后的）集成 + 时空 TTA，对 1995 条训练集重新生成软标签 `teacher-train-v3.npz`。
  2. 用 `teacher-train-v3.npz` 对 `pace-cp40` 或 `seed44-strong-last3` 做 4~6 epoch 短微调，观察单模是否突破 `344/466`。

---

## P2：补充探索与最终交付校验

### 方案 6：32 帧模型续训（仅作时间允许时的多样性补充）
- 从 `runs\v8-32f-192-strong-20261127\best_ema.pt` 配合 `--pace-jitter` 续训 10~12 epoch，验证能否从 `71.24%` 提升至 `72.5%+` 并对 16 帧集成产生正向互补。

### 方案 7：打包与端到端验收（每次破纪录后必做）
- 参考 `optimized\package_ensemble_7403.py` 生成新的提交包。
- 必须全部通过：
  1. 466 条原始验证集端到端推理结果 `> 345/466`；
  2. `metrics.json` 中总参数量 `<= 100,000,000` 且 `test_accessed == false`；
  3. `offline-check.json` 离线自检通过；
  4. 最终提交前在目标 Linux 评测环境跑通一次完整端到端验证。
