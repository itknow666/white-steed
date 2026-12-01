# analysis/ —— 评分标尺（CPU only）

不训练、不碰提交目录、不写根目录。全部产物落在 `analysis/out/`。

## 为什么有这个目录

前几轮的训练集是固定的，提交模型是「`crop16-v2/best_ema.pt` → 续训 6 轮 → 融合」。
续训起点已经在全部 1995 段上训练过，所以**严格 OOF 在这条链路上做不出来**：
任何一折的留出部分对起点而言都是 in-sample。要用 OOF，必须每折从 IG65M 从零训 30 轮，
那样得到的又是另一条链路，给不了当前权重任何背书。

因此这里的定位是**「当前权重在给定划分上的抽检尺」**，不是「泛化估计尺」：

- 它能量化准确率/macro-F1 的**抽样不确定度**（bootstrap CI）
- 它能定位**长尾与易混类**（per-class 表）
- 它能零成本试**后处理纠偏**（logit 调整 τ 扫描）
- 它**不能**消除「验证集被用于选型」的选择偏差——那个只能在报告里如实说明

## 快速开始

```powershell
cd "D:\scientific research\CNN\观行知意_第四轮模型与源码_20261027\开发源码"
$py = ".\.venv\Scripts\python.exe"

# 一条龙：概率导出（约 10 分钟）+ 报告 + τ 扫描
& $py analysis\scoreboard.py all

# 或分步
& $py analysis\scoreboard.py predict --split validation --name validation-466
& $py analysis\scoreboard.py report --probs analysis\out\validation-466.npz
& $py analysis\scoreboard.py tau    --probs analysis\out\validation-466.npz --taus 0,0.5,0.75,1.0

# 冒烟（只跑前 40 段，约 1 分钟）
& $py analysis\scoreboard.py predict --split validation --limit 40 --name smoke-40
```

## 三个子命令

| 命令 | 做什么 | 需要 GPU | 耗时 |
|---|---|---|---|
| `predict` | 逐个样本跑赛事融合模型，导出 40 维概率（`.npz` + `.csv`） | 否 | 约 1.4 s/段，466 段约 11 分钟 |
| `report` | per-class 表、accuracy/macro-F1 的 bootstrap 95% CI、最差 5 类、两张图 | 否 | 几秒 |
| `tau` | `log p − τ·log π` 扫描，π 取 **train** 类别先验 | 否 | 几秒 |

## 产物

```
analysis/out/
  validation-466.npz            # 概率矩阵（复用于 report/tau，不必重复推理）
  validation-466.csv            # 逐样本：id / label / 预测类 / 置信度 / 是否正确 / p_0..p_39
  validation-466-report/
    report.md summary.json per-class.csv
    per-class-recall.png  train-count-vs-recall.png
  validation-466-tau/
    tau-sweep.md  tau-sweep.csv  tau-sweep.json
```

## 口径（必须与项目一致，否则对不上账）

1. **macro F1 用 40 类固定分母**，没有样本的类记 0——与 `tools/project.py::_macro_f1` 逐位相同。
   所以 `report` 的 macro F1 应当正好等于包内 `63.04%`。副指标 `macro_f1_present_only`
   只统计验证集里有样本的类，方便横向比较，**不要**拿它和 63.04% 比。
2. **概率已经是 softmax 输出**（实测 `sum=1.0000`），所以 `log p` 当作 logit 用是合法的：
   logit 调整只依赖 log 概率的相对差，加常数不影响 argmax。
3. **类别先验只从 train 清单计数**，绝不用验证集计数，否则就是泄漏。
4. bootstrap 固定 `seed=42`、默认 2000 次，可复现。

## 两条纪律

- 每次看 `report` / `tau` 的结果并据此改方案，都算一次「验证集决策」。按行动指南 L4 的预算，
  **提交前最多 3 次**，请在实验表里记一笔。τ 的选择会占掉其中一次。
- 子集（`--limit`）上的 macro F1 会严重虚低（40 段时约 6%），因为 40 类固定分母里大量类没有样本。
  冒烟只看「能否跑通」，不要看数字。

## 已知结果（2026-11-20，本机 CPU 实测）

466 段验证集，1.33 s/段，共 619 s：

```
accuracy 68.24%   95% CI [63.95, 72.53]
macro F1 63.04%   95% CI [57.45, 66.03]
最差 5 类均值召回 10.30%
```

- 与包内 `validation.csv` **466/466 逐条一致**，与 `verification.json` 的 68.24% / 63.04% 完全吻合。
- 最差 5 类：`18_Write` 0%（n=5）、`25_Watch_TV` 0%（n=3）、`24_Use_a_mobile_phone` 17%（n=6）、
  `26_Play_games` 17%（n=6）、`35_Do_lunges` 18%（n=11）。
- **τ 扫描没有收益**：τ=0.5/0.75/1.0 的 macro F1 分别降到 61.78/62.18/62.10，accuracy 也降 1.5–2.4 点，
  只有最差 5 类召回从 10.30% 升到 17.12%。原因：训练时 `train_ablation.py` 已经用了
  `class_power=0.25` 的类别权重，模型输出本就偏向弱类，再减一次先验就是**过度纠偏**。
  结论：R4 在这份权重上不成立；要让它有意义，得先训一个**不带类别权重**的模型。

## 与更完整评估的关系

- 若后续拿到**被试 ID**，可在本目录加一个 `group_holdout` 子命令：留出约 20% 被试、
  从 IG65M 从零训 30 轮（约 2.5 GPU·h），给出一个「未见被试」的无偏估计。
- 若拿不到被试 ID，就退到「验证集 + 配对 bootstrap + 3 次决策预算」，并在报告风险段落
  写明未做 subject-level 交叉验证的原因。
