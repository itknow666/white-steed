深度+IR四通道 ensemble，16 帧。model.pt 与 config.json 配套使用，离线运行，依赖用 requirements.txt 提前准备。

## 当前默认：v3 = 三 seed 参数平均（soup）+ R34（2026-11-21 起）

| 项 | **v3（默认）** | v2（v7 seed42） | v1（v4 swin，最旧） |
|---|---|---|---|
| 分量 | `videomae2_s`（三 seed 平均）@192（0.75）+ `r34` @128（0.25） | `videomae2_s` @192（0.75）+ `r34` @128（0.25） | `r34` @128（0.5）+ `swin3dt` @192（0.5） |
| 权重文件 | `model.pt`（326.9 MB） | `model-v7-seed42.pt`（326.9 MB） | `model-v4-swin.pt`（363.1 MB） |
| 配置 | `config.json` | `config-v7-seed42.json` | `config-v4-swin.json` |
| 参数量 | 88,230,724 | 88,230,724 | 93,293,343 |
| 466 段 accuracy / macro F1 | **72.96% / 70.30%** | 71.89% / 68.33% | 68.24% / 63.04% |

v3 的做法：三个 seed（42/43/44）的 VideoMAE 权重逐层平均（weight soup，不新增训练），
再与 R34 按 0.75/0.25 融合。相对 v2 **+1.07 acc / +1.97 macro F1**，
但该差值在 466 段上未达统计显著（95% CI [−1.07,+3.22]，McNemar p=0.442）——报告里应如实写成
「方向一致、幅度在噪声范围内」。

**为什么不用三路概率平均（73.82%）**：那需要 3 个 VideoMAE + R34 + YOLO = 132,414,612 参数，
超过赛题 100M 上限；soup 只有 88,230,724，合规。

## 回滚

```powershell
# 退回 v2（71.89%）
Copy-Item .\model-v7-seed42.pt .\model.pt -Force
Copy-Item .\config-v7-seed42.json .\config.json -Force

# 退回 v1（68.24%）
Copy-Item .\model-v4-swin.pt .\model.pt -Force
Copy-Item .\config-v4-swin.json .\config.json -Force
```

三套的 `components` 顺序与网络都不同（v1：`r34 + swin3dt`；v2/v3：`videomae2_s + r34`），
**权重文件与 config 必须成对替换**，混用会直接 shape mismatch。

## 其它

- `inference.py` 通过 `build_classifier()` 按 `architecture` 分派，支持 `r34` / `swin3dt` / `videomae2_s`，
  ensemble 支持 2–3 个分量，并在初始化时强制检查 100M 参数上限。
- `videomae_model.py` 是 VideoMAE V2 蒸馏 ViT-S/16 的四通道适配（权重 OpenGVLab/VideoMAE2，Apache-2.0），
  用一维正弦位置编码并把 192 上采样到 224；与 v1 的 `video_swin.py` 是两个不同网络，**不能互换**。
- YOLO 人物裁剪使用官方配套 YOLO11n，权重随包，许可证一并保留。
- 端到端延迟 169 ms/段（4080 SUPER），其中解码 152 ms、模型前向 17 ms——**效率瓶颈在解码**。
