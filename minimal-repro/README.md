# 最小复现包（v4 · 75.54%）

这个目录只解决一件事：**让别人能在自己的机器上把 466 段验证集的结果跑出来，和我们的 352/466 对上**。

不含原始数据（4.9 GB）与主权重（254 MB，GitHub 单文件上限 100 MB），其余全部自带。

## 内容

```
minimal-repro/
├── package/                    ← 运行时，与提交到评测机的 运行代码/ 完全一致
│   ├── config.json             3 分量：双视角 0.8 + 192 单视角 0.1 + 224 单视角 0.1
│   ├── inference.py            含双视角（videomae2_s_dual）与 IR 兜底（crop_fallback="ir"）
│   ├── videomae_dual.py        双视角模型 + 上半身窗口算法
│   ├── videomae_model.py       VideoMAE V2 ViT-S/16 四通道适配
│   ├── depth_ir_io.py / build_cache.py / crop_policy.py     读帧与人物裁剪
│   ├── raw_model.py / ig65m_backbone.py / video_swin.py     备用架构（非本包必需，保持可加载）
│   ├── classes.json / predict.py / requirements.txt
│   ├── yolo11n.pt              人物检测器（5.3 MB，sha256 0ebbc80d…，与训练缓存同一份）
│   └── *LICENSE.txt
├── reference/
│   ├── verify-expected.json    我们那次运行的 466 条逐段预测（可逐条对比）
│   └── expected.json           汇总指标：75.54% / 71.34% / 352 对 / 69,210,568 参数
├── scripts/
│   ├── verify_deliverable.py   评测脚本（只依赖 package/ 与数据目录）
│   └── run_verify.sh           一键：检查环境 → 校验文件 → 跑 466 段 → 对比参考结果
└── SHA256SUMS.txt              本包内所有文件的校验和
```

## 你需要自备的两样东西

| 需要 | 大小 | 说明 |
|---|---:|---|
| `model.pt` | 254 MB | 主权重。`sha256 = 64dd593872014d7fb8edc650846d004727e5d2e73fe28b441486e46d9e8af6f6`（266,466,171 字节）。**不入库** |
| 原始验证集 | 1.0 GB | 466 段，每段一个目录，含 `Depth_Color/` 与 `IR/` 两个子目录 |

`model.pt` 的三个来源权重（双视角 d43 / v7-seed44 / v10-seed44）与打包脚本在训练仓库里；
三份权重本身各约 85 MB，也可用 `tools/pack_final.py` 重新合并：

```bash
python tools/pack_final.py --out pkg \
  --member d43=<path>/best_ema.pt:224:dual:0.8 \
  --member v7s44=<path>/best_ema.pt:192:global:0.1 \
  --member v10s44=<path>/best_ema.pt:224:global:0.1
```

## 跑起来

```bash
# 1) 放好 model.pt
cp /path/to/model.pt minimal-repro/package/model.pt

# 2) 指定验证集根目录（其下应有 466 个样本目录）
export VALIDATION_ROOT=/path/to/validation

# 3) 一键复现
bash minimal-repro/scripts/run_verify.sh
```

脚本会依次做：检查 `torch / ultralytics / cv2` → 校验 `package/` 内文件与 `SHA256SUMS.txt` 一致 →
按 `config.json` 构造模型并打印参数量（应为 **69,210,568**）→ 逐段推理 → 输出准确率/macro F1 →
与 `reference/expected.json` 对比，不一致就非零退出。

## 预期结果

```
accuracy  = 75.54%   (352 / 466)
macro F1  = 71.34%
parameters= 69,210,568   （含 YOLO 2,624,080，100M 上限内）
latency   = p50 306 ms 空载（RTX PRO 6000 / 4080 实测；并发训练时会升到约 600 ms）
```

推理是确定性的（无 TTA、无随机采样），所以**同一份权重 + 同一份数据应当逐段一致**；
若只有个别样本不同，先检查 `crop_fallback` 是否为 `"ir"`、以及 YOLO 权重是否为本包这一份。

## 这套东西为什么长这样（三段改动）

| 改动 | 作用 | 单模型/整包 |
|---|---|---|
| 双视角共享主干（全身 + 上半身，门控融合） | 多一个「看的尺度」，参数只 +0.34M | 单模型 71.89% → **74.25%** |
| 三模型概率加权（0.8 / 0.1 / 0.1） | 跨视角族的互补集成 | → 75.11% |
| IR 亮度兜底裁剪（仅当 YOLO 框不到人） | 那 20 段错误率 80%，改框后 4/20 → 6/20 | → **75.54%** |

**诚实声明**：整包相对上一版提交（72.96%）的 +2.58 点，McNemar 25/13、**p = 0.073，未达显著**；
集成权重是在这 466 段上从 2940 组里搜的，存在选择偏差。详见 `deliverables/v4/README.md` 与
仓库根的 `实验记录.md`（E25–E38）。
