# V12 Colab L4 + 本地 RTX 5070 Ti 双卡冲刺实验报告（2026-12-01）

## 1. 总结与当前基线状态

- **未替换线上最优提交包**：[submission/v8-vitb-3branch-7639-20261130](file:///E:/SNN/wujie-action/submission/v8-vitb-3branch-7639-20261130) 保持完整未改，FP32 原始验证集 **356/466（76.39%）**、Macro F1 **73.51%**（`user1: 108/149, user16: 153/186, user23: 95/131`），总推理参数 **98,973,072**（`model.pt = 96,348,992` + `yolo11n.pt = 2,624,080`，`<= 100M` 上限）。
- **合规审计**：所有 `v12_*` 本地与云端训练运行均设置 `"test_accessed": false`，未使用测试集任何样本或统计信息；验证集仅用于离线指标评估。
- **核心突破**：在 Colab L4 上从 Kinetics-710 预训练权重从头端到端训练的 **`D2`（`v12_d2_k710_dynjet22`，87,177,515 参数）** 彻底打破 `swa_6a4b` 同源骨干瓶颈，与 `7639` 联合 Oracle 从 `368` 跃升至 **383/466（+15）**；再叠加上下文微调 `D1`（`352/466`）与 32 帧高密度 `D3`（`348/466`），四体系联合 Oracle 高达 **388/466（83.26%）**。

---

## 2. 7639 基线错误解剖（110 例错误分布）

对 [v8_7639_fp32_baseline.npz](file:///E:/SNN/wujie-action/runs/v10-dumps/v8_7639_fp32_baseline.npz) 的混淆矩阵分析显示：

- **最易错类别**：`20_Check_the_time`（7/15，错 8）、`23_Listen_to_music_with_headphones`（7/14，错 7）、`35_Do_lunges`（4/11，错 7）、`32_Stand_up`（15/21，错 6）、`7_Eat_food`（21/26，错 5）、`6_Drink_water`（14/19，错 5）、`21_Read_documents`（7/12，错 5）、`17_Tap_the_keyboard`（6/11，错 5）、`26_Play_games`（1/6，错 5）。
- **高频混淆对**：`39_Take_body_temperature -> 7_Eat_food`（3 次）、`35_Do_lunges -> 29_Do_squats`（3 次）、`29_Do_squats -> 28_Jog_in_place`（3 次）、`23_Headphones -> 27_Take_a_selfie`（3 次）、`21_Read_documents <-> 22_Turn_pages`（各 3 次）、`9_Pour_drinks -> 10_Stir_drinks`（3 次）。
- **结构归因**：约 **60% 以上**为手部/面部/手持小物体细粒度动作，约 **25%** 为速度、幅度或起止方向相关的下肢与姿态动作。

---

## 3. 实验总账（严格 FP32 `allow_tf32=False` 验证）

| 实验 ID | 硬件 / 缓存 / 结构 | 参数量 | 验证准确率 (Hits / Acc / F1) | 分人命中 (u1/u16/u23) | 与 7639 联合 Oracle | 融合峰值 / 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `7639` Baseline | 3 分支 `swa_6a4b` (`b0+b1+b2`) | 98,973,072 (含 YOLO) | **356/466 (76.39%)**, F1 **73.51%** | 108 / 153 / 95 | 368 | 当前冠军提交包 |
| `D1` (`best_ema`, ep1) | L4 / `irc16_140+120` / `swa_6a4b` 全参数 18ep | 86,754,152 | `1.4x_3v`: **352/466 (75.54%)**, F1 **72.67%** | 107 / 152 / 93 | 368 (`1.2x swa`: 370) | 单分支逼近 `b2` (353)，无 >=357 融合 |
| `D2` (`best_ema`, ep17) | L4 / K710 从头 + `TemporalSpatialDynamicHead` 22ep | 87,177,515 | `1.2_uniform`: 349/466; `1.2x_3v`: 348/466 (74.68%), F1 70.15% | 104 / 151 / 93 | **383 (+15)** | 强正交骨干 |
| `D2` (`last_ema`, ep22) | 同上第 22 轮 | 87,177,515 | `1.4+1.2_6v` 均权: 347/466 (74.46%), F1 70.23% | 107 / 149 / 91 | 382 (+14) | +7639 (`w=0.36`) 达 **357/466, F1 74.04%**（超 100M 不可直接并包） |
| `D2` (`--hflip-tta`) | `D2 best_ema` 水平翻转 TTA (6×2 视角) | 87,177,515 | `6v`: 347/466 (74.46%), F1 68.34% | 105 / 149 / 93 | 382 | 负增益，不建议用于翻转敏感类 |
| `D3` (`swa_top3`, [5,4,8]) | L4 / `irc32_120` / `D1` 全参数 14ep | 86,754,152 | `1.2x_3v`: **348/466 (74.68%)**, F1 **71.94%** | 106 / 153 / 89 | 371 (+3) | 高帧率补强 `user16` |
| `LOCAL-A` (`swa_top3`) | 5070 Ti / `D2` 转 `VelocitySpatialDynamicHead` 10ep | 87,277,355 | `6v`: 340/466 (72.96%), F1 68.95% | 105 / 147 / 88 | 378 | 重置 `temporal_proj` 导致损失 `~2.2%` |
| `S1` (`best_acc_ema`, ep11) | 5070 Ti / `mdiff` + `swa_6a4b` + `QVLoRA24` | 87,417,704 (+798,824) | cache 1v: 327/466 (70.17%), F1 65.24% | 92 / 147 / 88 | 371 (+3) | 挂入 7639 (`99.77M`) 峰值 354/466 |
| `S2` (`best_ema`, ep2) | 5070 Ti / `timepyramid` + `swa_6a4b` + `QVLoRA24` | 87,417,704 (+798,824) | cache 1v: 342/466 (73.39%), F1 **71.26%** | 105 / 147 / 90 | **374 (+6)** | 挂入 7639 (`99.77M`) 峰值 354/466 |
| `S4` (`best_ema`, ep5) | 5070 Ti / `upper` + `swa_6a4b` + `QVLoRA24` | 87,417,704 (+798,824) | cache 1v: 343/466 (73.61%), F1 70.09% | 104 / 150 / 89 | 370 (+2) | 替换 `b1` (`94.2M`) 峰值 352/466 |
| `P1–P3` 零参数后处理 | 幂锐化 / 熵加权 / 几何平均 / `b2` 多尺度 1.2x | +0 | 最高 356/466 (`P1` 原权重即最优) | — | — | 未达 `>=358` 打包门槛 |

---

## 4. 关键工程发现与坑位记录

1. **`DomainVideoMAE` 内部固定缩放到 `224×224`**：在 [videomae_model.py](file:///E:/SNN/wujie-action/optimized/videomae_model.py#L120-L125) 中 `forward` 与 `normalized_clip` 会先将任意输入（`192×192` 或 `224×224`）插值到 `(224, 224)` 再做 patch embedding，因此 encoder 输出 token 数恒为 `T' × 14 × 14`（16 帧为 `1568`，32 帧为 `3136`）。`TemporalSpatialDynamicHead(spatial_grid=14)` 在 `192×192` 下同样完整生效，而 `VelocitySpatialDynamicHead` 已修正为按 `spatial_tokens = n // t_prime` 动态推算。
2. **Windows 12 GB WDDM 训练稳定性**：在 [v12_colab_train.py](file:///E:/SNN/wujie-action/tools/v12_colab_train.py) 中，Windows 下应使用 `--workers 0`（已自动禁用 `pin_memory`）、`va_loader` 批次上限 `max(4, args.batch)` 并在验证后执行 `torch.cuda.empty_cache()`，可彻底避免 Epoch 1→2 切换时的 `CUDAEvent::record` C++ 异常。
3. **原始视频多线程评估内存上限**：在 [v12_colab_eval_raw.py](file:///E:/SNN/wujie-action/tools/v12_colab_eval_raw.py) 中，`ThreadPoolExecutor.map` 若不限制批大小会预先堆积全部 466 条视频解码数组导致主机内存溢出，已改为每批 8 条分块并发（`max_workers=4`），评估耗时稳定在 `153s–187s`。
4. **参数空间诊断**：`7639` 当前 [model.pt](file:///E:/SNN/wujie-action/submission/v8-vitb-3branch-7639-20261130/model.pt) 分配为 `base (86,754,160) + branches.0/split32 (8,796,008) + branches.1/lora24 (798,824)`，总参数距 100M 还剩 `1,026,928`；但冻结 `swa_6a4b` 的单支 `0.80M` LoRA 分支（`S1/S2/S4`）均无法进一步抬升 `356/466` 的上限。

---

## 5. 下一步最高收益路线（下一轮算力直接执行）

由于 `7639 + D1 + D2 + D3` 的跨骨干联合 Oracle 已达 **388/466（83.26%）**，单纯在 `swa_6a4b` 上加小 LoRA 已见顶，突破 `<=100M` 上限的最佳路径是 **Cross-Backbone 知识蒸馏（Born-Again 多骨干合一）**：

1. **云端制作强 OOF 教师**：在 Colab 上完成 `D2`（`K710 + dyn_jet`）的 4-fold subject-disjoint OOF（复用 [folds_4subject.json](file:///E:/SNN/wujie-action/runs/v9-oof/folds_4subject.json)），与现有 `teacher-v5` 以及 `D3` OOF 融合为多体系 `super_teacher.npz`。
2. **蒸馏单体系 `<= 100M` 冠军模型**：使用 `v12_colab_train.py --teachers <super_teacher>` 在 `16 帧 1.4x/1.2x + 32 帧` 上端到端训练一个新 `base (87.18M)`，再挂载 `TimePyramid` / `Upper` / `32f` `QVLoRA24` 分支（总计约 `90–95M <= 100M`）。

### 已留存资产路径
- Google Drive 持久化目录：`wujie-action-colab/v12_runs/`（含 `v12_d1_irc_full18`、`v12_d2_k710_dynjet22`、`v12_d3_full32_irc14` 权重、日志与 eval `.npz`）。
- 本地同步备份：[runs/v12_drive](file:///E:/SNN/wujie-action/runs/v12_drive)（含 `d1_best_eval.npz`、`d2_best_eval.npz`、`d2_last_eval.npz`、`d2_swa_eval.npz`、`d2_best_ema.pt`、`d3/best_ema.pt`、`d3/swa_top3.pt`、`d3/eval_best.npz`、`d3/eval_swa.npz`）。
- 本地扩展脚本：[optimized/v9_heads.py](file:///E:/SNN/wujie-action/optimized/v9_heads.py)、[tools/v12_colab_train.py](file:///E:/SNN/wujie-action/tools/v12_colab_train.py)、[tools/v12_colab_eval_raw.py](file:///E:/SNN/wujie-action/tools/v12_colab_eval_raw.py)。
