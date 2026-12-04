# 观行知意（wujie-action）夜跑冲刺总结报告（2026-11-30）

## 1. 核心突破（结论先行）

打破持续数天的 `VideoMAEv2-Small`（384 维）同构瓶颈，直接启用 OpenGVLab 同源姐妹版 **`VideoMAEv2-Base`（768 维、12 注意力头）** 配合 **强教师非目标蒸馏 + 无损冻结双流适配 + SWA 权重平均 + FP32 轻量三视角时序 TTA**，在严格满足 `<= 100M` 参数上限与 `test_accessed=false` 合规前提下，刷新全项目端到端验证集最高纪录：

| 指标 | 旧最优基线（3-ViT-S 集成） | 本轮最新提交包（ViT-B SWA） | 变化 |
|---|---:|---:|---:|
| 提交包目录 | `submission\v8-ensemble-7403-20261127` | **`submission\v8-vitb-swa-7468-20261130`** | — |
| 端到端命中数 | `345 / 466` | **`348 / 466`** | **+3 样本** |
| 验证集准确率 | `74.03%` | **`74.68%`** | **+0.65%** |
| Macro F1 | `70.54%` | **`71.68%`** | **+1.14%** |
| 总推理参数量 | `69,054,472` | **`89,378,232`** | <= 100M 合规 |
| 单次验证耗时 | — | **`248.08s` (~4.1 min)** | 单模提速 |
| 分受试者 (`user1 / user16 / user23`) | `108 / 145 / 92` | **`105 / 150 / 93`** | `user16` 破 80.6% |

- **校验状态**：`offline-check.json` 通过（`passed: true`, 40 类全覆盖，无 NaN/Inf）；`weights_sha256`: `9c8a9750e8ff796b2911664e1b00d0edcb53dcb58c613a74e857df59d0bba960`；`code_sha256`: `97ebbe78db1ba97e1161b3768993da623343c03560b293faedfcec1f84eeac0c`。
- **尚未验证**：`linux_verified: false`（需在目标 Linux 评测环境完成最终端到端验收）。

---

## 2. 本轮实验完整台账

### 2.1 有效突破路径（`ViT-B` 升维与无损双流路线）
1. **下载官方预训练权重**：从 `hf-mirror.com` 下载 `OpenGVLab/VideoMAE2/distill/vit_b_k710_dl_from_giant.pth` 至 `weights\videomae2_vit_b_k710_dl_from_giant.pth`（173.5 MB，`missing: []`, `unexpected: []`）。
2. **构建标准 `16×192` 缓存**：从 `cache\crop32-192-v8` 偶数帧切出 `cache\crop16-192-std-v8`（1995/466）。
3. **Stage-1（`runs\videomae2_b-kd-std16-20261130`）**：
   - 使用新增的 `optimized\train_videomae_kd.py`，从 K710 从零起训 20 轮（`lr=6e-5`, `drop_path=0.2`, `mixup=0.3`, `erase=0.15`, `temporal-jitter`, `no-flip`, `teacher-weight=0.45`）。
   - `best_ema.pt`（第 16 轮）达 `339/466 (72.75%)`，原图单模双视图已达 `343/466`，且 `s1_swa (0.6*best_ema + 0.4*last_ema)` 双视图达 `344/466 (73.82%)`。
4. **Stage-2a 无损冻结双流适配（`runs\videomae2_b-v8-frozen-staged-20261130`）**：
   - 教训对照：此前未加 `--keep-blocks-frozen` 的 `videomae2_b-v8-staged-20261130` 在第 2 轮用 `3e-5` 解冻主干后掉至 `71.67%`。
   - 修正方案：从 `s1_swa.pt` 出发，加上 **`--keep-blocks-frozen --base-lr 1.5e-5 --epochs 2`**，全程冻结主干仅适配 `1.71M` 双流参数。原图 `u14` 即达 `346/466 (74.25%)`，3 时序视图 `temp3` 达 **`347/466 (74.46%, F1=71.24%)`**。
5. **Stage-2b 无损跨人精调（`runs\videomae2_b-v8-safe-late3-r2-20261130`）**：
   - 接上一步，启用 `--continue-dual --last-blocks 3 --pace-jitter --mixup-partners cross-person --base-lr 4e-6 --epochs 5 --teacher-weight 0.35`。
   - 原图 `u14` 达 `346/466 (74.25%)`，Macro F1 升至 **`71.47%`**。
6. **SWA 权重融合 + FP32 端到端定型**：
   - `swa_6a4b.pt`（`0.6 * Stage-2a + 0.4 * Stage-2b`，零额外参数）单视图 `u14` 即达 `347/466 (74.46%, F1=71.94%)`；
   - 配合三视角时序 TTA（`0.65*uniform + 0.15*shift_p + 0.20*interior`）并关闭 `amp`（`amp: False` 纯 FP32 消除半精度误差），端到端 `validate()` 实测 **`348/466 (74.68%), Macro F1 71.68%`**。

### 2.2 证伪与已排查方向（避免后续重复尝试）
- **低置信度门控仲裁（Confidence-Gated Routing）**：在 `margin < 0.20` 的 42 条犹豫样本上，多弱模型委员会投票（11/42）未超过原基线（15/42）。
- **运动差分增强 K710 从零起训（`runs\videomae2_s-mdiff-kd-v7-20261130`）**：在 `crop16-192-mdiff-v8` 上训 18 轮达 `308/466 (66.09%)`，因抹除原 `Depth_B` 丢失深度信息，混合至 `ctrl` 后哪怕 `0.03` 权重也掉至 `342/466`。
- **`ViT-B` + `x3d_m` (5.68M)**：联合 FP32 混合（`0.02~0.05` 权重）从 `348` 掉回 `347`，故未启用。

---

## 3. 代码改动清单
- `optimized\videomae_model.py`：向后兼容新增 `dim=384, depth=12, heads=6` 参数。
- `optimized\videomae_v8.py`：`DomainVideoMAE` 向后兼容透传 `dim, depth, heads`。
- `optimized\train_domain_v8.py`：自动依据 `head.1.weight` 维度推断 `dim/heads`（同时支持 384 与 768）。
- `optimized\train_videomae_kd.py`：基于 `train_videomae.py` 新增 `--teacher-cache`、`--teacher-weight`、`--no-flip` 与 `videomae2_b` 支持。
- `optimized\inference_v8_ensemble.py`：放宽 `1 <= len(components) <= 4`，新增 `videomae2_dual_b_v8`。
- `optimized\package_vitb_7468.py`：正式打包并验证 `submission\v8-vitb-swa-7468-20261130` 的脚本。

---

## 4. 下一步建议（醒来后可继续）
1. **必做：Linux 端最终验收**：在目标赛事 Linux 环境跑通 `submission\v8-vitb-swa-7468-20261130` 的端到端测试（`amp: False` 下 Windows 466 条耗时 248s，需确认 Linux 下满足单条/全量耗时要求；若需提速亦可切回 `amp: True` 的 347/466 版）。
2. **若想继续冲 `350~355+`**：
   - 新包（348）与旧包（345）的 **Oracle 并集高达 `369/466 (79.18%)`**（新包修复 24 题，旧包独对 21 题）；
   - 可用“新包 `ViT-B` + 旧包 `3-ViT-S`”在 1995 条训练集上生成 **Teacher-v4 软标签**，再用 `ViT-B`（仍有约 `10.6M` 参数余量，或微调一个带局部空间/时序分支的 `ViT-B` 32 帧模型）吸收两者交集知识，同时重点补充 `user1`（旧 108 vs 新 105）样本覆盖。
