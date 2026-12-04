# V16 今晚训练与实验全目录 (`v16_night_catalog.md`)

所有脚本均已按官方镜像环境（Python 3.10.20, PyTorch 2.5.1+cu118, torchvision 0.20.1+cu118, timm 1.0.27, ultralytics 8.3.228, opencv-python-headless 4.13.0.92, numpy 2.2.6）去除了 `transformers` / `sklearn` / `pytorchvideo` 依赖，并统一接入 `Super-V15` 4-fold OOF (`super_oof_v15.npz`) 与噪声样本权重 (`noise_weights_v15.json`)，严禁使用 466 条验证集调参。

## 一、全部独立脚本清单（10 项实验 + 1 个底层模型）

| 编号 | 脚本 / 文件 | 来源论文 / 方案 | 核心机制 | 运行位置 | 预计耗时 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 核心模型 | `optimized/v16_r2plus1d.py` | IG-65M R(2+1)D-34 + MiyakoHAR | 修复 `momentum=0.9` 震荡；`layer1..4` BN 锁定 `eval()`；`stem` BN 支持 `reestimate_stem_bn` | 通用模块 | - |
| `exp01` | `tools/v16_night/exp01_build_miw_and_32f_caches.py` | Lazyshu / Noah MIW + 32f | 向量化 Jet 伪彩逆向解算 + 运动能量加权窗口 (MIW) + 边缘复制填充；构建 `v16_32f_128_irc` 与 `v16_16f_224_miw` | 本地 + Colab 1 | ~2-4 分钟 |
| `exp02` | `tools/v16_night/exp02_train_r2plus1d34_frozenbn.py` | MiyakoHAR / YE Mao R(2+1)D-34 | 32 帧 128x128 4 通道 `R(2+1)D-34` + Frozen Deep BN + Super-V15 KD + Top-3 SWA + Stem BN 重估 | Colab L4 #1 | ~1.2 小时 |
| `exp03` | `tools/v16_night/exp03_train_kuokuant_vits_readout.py` | kuokuant 5-region 多模态读出 | 纯 PyTorch 提取 `[IR, Depth, I⊙D, \|I-D\|]` × 5 空间区域特征 + `LBFGS` 多项 Logistic 回归（零 sklearn） | 本地 5070 Ti | ~12 分钟 |
| `exp04` | `tools/v16_night/exp04_train_dualview_vits.py` | CUHK-X DualView + Super-V15 | `VideoMAEv2 ViT-S` 双视图（全身 1.4x + 上半身）+ `TemporalSpatialDynamicHead` + Super-V15 KD | 本地 5070 Ti | ~1.5 小时 |
| `exp05` | `tools/v16_night/exp05_train_falcons_masked_dualwin.py` | Team Falcons Masked DualWin | 训练期 20% tube token masking 正则 + 评估期双时间窗（均匀 16 帧 + 中心密集 16 帧） | Colab L4 #2 | ~1.2 小时 |
| `exp06` | `tools/v16_night/exp06_train_hetero_swin_mvit.py` | 异构 3D 主干 (Swin3D-T / MViTv2-S) | 严格加载 `swin3d_t-7615ae03.pth` 与 `mvit_v2_s-k400-v6.pth`，四通道扩维 + Super-V15 KD | `swin3d_t` 本地 / `mvit_v2_s` Colab L4 #1 | 各 ~1.2 小时 |
| `exp07` | `tools/v16_night/exp07_train_focus_handroi_vitb.py` | Focus-Query Hand-ROI ViT-B | 全身 1.4x + 姿态手部 ROI (`v15_16f_224_hand_irc`) + `FocusQueryResidual` (8 queries) + Super-V15 KD | Colab L4 #2 | ~1.8 小时 |
| `exp08` | `tools/v16_night/exp08_train_rla_anchor_soup.py` | RLA 层级锚定 + WiSE-FT Soup | 以 V15 冠军为锚点施加 L2 参数锚定微调，在 OOF 折内搜索最优权重插值系数 `alpha` | Colab L4 #2 | ~1.0 小时 |
| `exp09` | `tools/v16_night/exp09_eval_v16_twintower_and_agent.py` | Twin-Tower + Agentic Routing | 仅在 1,995 条 4-fold OOF 上拟合 `merge-v16` 权重与路由阈值 `tau`，在 466 验证集做 `<=100M` 合法对决 | 本地收尾 | ~1 分钟 |
| `exp10` | `tools/v16_night/exp10_hardened_packager.py` | 加固提交打包器 | 生成干净 `requirements.txt`、CUDA->CPU 回退、坏帧回退并校验 `<=20 MiB` zip / `<=256` 文件 | 本地收尾 | <1 分钟 |

## 二、一键启动命令

1. **本地 RTX 5070 Ti（12 GB）**：
   ```powershell
   E:\SNN\wujie-action\.venv\Scripts\python.exe E:\SNN\wujie-action\tools\v16_night\run_night_local.py
   ```
2. **Colab L4 #1 / #2**：直接打开下方提供的 `v16_colab_l4_1.ipynb` 与 `v16_colab_l4_2.ipynb` 在线链接，选择 L4 GPU，点击 **全部运行（Run all）** 即可。运行结束后会自动 `os.sync()` 并调用 `runtime.unassign()` 释放计费。
