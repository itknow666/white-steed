# Codex 本地 RTX 5070 Ti（10 小时过夜训练）接管指南

> **背景**：云端 Colab L4 已启动，正在跑 `exp01(32f_128)`、`exp02(R2+1D-34)`、`exp03(kuokuant ViT-S)`、`exp04(DualView ViT-S)`、`exp05(Falcons Masked ViT-S)`、`exp06(Swin3D-T / MViTv2-S)`、`exp07(Hand-ROI ViT-B)`、`exp08(RLA Soup)`。
> **你的任务**：接管本地 **RTX 5070 Ti（12 GB VRAM，Windows `.venv`）**，**不要重复云端已经在跑的模型**，而是基于尚未在云端实验的 CUHK-X 精华方案与本地独有未用权重，跑出高互补性的异构模型与 `<=100M` 轻量专家（总耗时约 8–10 小时）。

---

## 一、评分细则、比赛规则与环境文件位置

1. **模型评分细则（核心必读）**：
   - `E:\SNN\wujie-action\competition\official\scoring-rules.pdf`（官方评分细则原件）
   - `E:\SNN\wujie-action\competition\当前详细规则.md`（规则整理版：自动表现 50% + 技术说明 10% + 现场答辩 40%；自动原始分 = 基准 60 + 提升 20 + 40 类 Macro-F1 10 + 效率 10；总推理时限 1800s，首样本预热不计入平均延迟但计入准确率）
   - `E:\SNN\wujie-action\competition\official\evaluation_adapters\classification_runner.py`（官方测评接口适配器）
2. **比赛硬性红线（不可违反）**：
   - **数据隔离**：训练 1,995、验证 466、封闭测试 470，按人物隔离。**严禁**用 466 条验证集参与参数训练、挑 epoch、调阈值或拟合融合权重（一切选择与拟合必须只在 1,995 条 4-fold OOF `runs/v9-oof/folds_4subject.json` 上完成）。
   - **参数与包体**：全部推理参数（含检测器、分类器、冻结参数）**`<= 100,000,000`（100M）**；`code.zip <= 20 MiB`（解压 `<= 64 MiB`，`<= 256` 文件）；`weights_file` 放包外/配置指定路径。
   - **禁止外部 CUHK-X 数据/权重**：只能用赛题提供的数据及通用公开预训练（Kinetics / ImageNet / COCO YOLO 等）。
   - **推理接口与环境**：`Model(config, device)` + `predict(sample_path) -> list[float]`（40 类有限数值）。官方环境见 `E:\SNN\wujie-action\competition\official\environment-reference.json`（Python 3.10.20, torch 2.5.1+cu118, torchvision 0.20.1+cu118, timm 1.0.27, ultralytics 8.3.228, cv2 4.13.0.92, PIL 12.2.0, numpy 2.2.6；**禁止依赖 `transformers`、`sklearn`、`pytorchvideo`**）。

---

## 二、本地模型文件、权重、缓存与参考笔记位置

1. **已封存冠军基线（只读参考，严禁修改）**：
   - `E:\SNN\wujie-action\submission\v15-champion-20261202\`
     - `metrics.json`：验证集 `354/466 = 75.9657%` Acc，`73.8640%` Macro-F1，`91,567,844` 参数，Win 延迟 `61.57 ms`。
     - 5 个最低 F1 弱项类（突破重点）：`18_Write` (18.18%)、`22_Turn_pages` (16.67%)、`24_Use_a_mobile_phone` (30.77%)、`26_Play_games` (50.0%)、`35_Do_lunges` (50.0%)。
2. **蒸馏教师与样本权重（本地已就绪）**：
   - `E:\SNN\wujie-action\runs\v15_from_colab\super_oof_v15.npz`（1,995 条 4-fold OOF，`74.8371%` Acc）
   - `E:\SNN\wujie-action\runs\v15_from_colab\noise_weights_v15.json`（噪声样本降权）
   - `E:\SNN\wujie-action\runs\v9-oof\folds_4subject.json`（4 折跨被试划分）
3. **本地可用预训练权重（`E:\SNN\wujie-action\weights\`）**：
   - **云端未用过的新权重（本地重点）**：
     - `uniformer_s-k400-v6.pth`（UniFormer-S，21M 左右，兼容 `competition/candidates-v6/uniformer.py`）
     - `tsm_r50-k400-v6.pth`（TSM ResNet50，~24M，兼容 `competition/candidates-v6/TSM-models.py`）
     - `x3d_m-k400-v6.pth`（X3D-M，仅 `3.06M` 参数，兼容 `optimized/x3d_vendor.py`）
     - `c3d-sports1m-ucf101-openmmlab.pth`（C3D，参考 `competition/c3d-20261110/UPSTREAM_C3D.py`）
   - **其余通用权重**：`pretrained.pth` (IG-65M R(2+1)D-34)、`videomae2_vit_s_k710_dl_from_giant.pth`、`videomae2_vit_b_k710_dl_from_giant.pth`、`videomae_base_ssv2.bin`、`swin3d_t-7615ae03.pth`、`mvit_v2_s-k400-v6.pth`、`yolo11n-pose.pt`、`competition/official/yolo11n.pt`。
4. **本地已建好的缓存（`E:\SNN\wujie-action\cache\`）**：
   - 全身 1.4x 16f：`crop16-224-irc-v13`
   - 上半身 16f：`crop16-224-upper-irc-v14`
   - 姿态手部 ROI 16f：`v15_16f_224_hand_irc`
   - 全身 32f 192：`v15_32f_192_irc`
   - 待建 MIW 缓存：用 `tools/v16_night/exp01_build_miw_and_32f_caches.py --targets v16_16f_224_miw` 约 2 分钟建成 `cache/v16_16f_224_miw`。
5. **CUHK-X 获奖仓库精华笔记（`E:\SNN\wujie-action\runs\cuhkx_ref_notes\`）**：
   - 全部 15 份本地整理文本均在此目录，可直接读取。

---

## 三、尚未在云端实验的逐仓库精华拆解（本地 10 小时作战方案）

以下 4 套方案**云端完全没跑**，且全部针对提分短板（Macro-F1、手部细粒度、异构特征、<=100M 轻量化搭配）：

### 方案 A：Lazyshu `MIW` 运动加权视角 + `UniFormer-S`（~2.5 小时）
- **来源精华**：`runs/cuhkx_ref_notes/lazyshu_tut.txt` & `lazyshu_neg.txt` + `competition/candidates-v6/uniformer.py`。
- **做法**：
  1. 先运行 `tools/v16_night/exp01_build_miw_and_32f_caches.py --targets v16_16f_224_miw --workers 4` 生成 `cache/v16_16f_224_miw`（运动能量加权窗口 + 边缘复制填充）。
  2. 用 `weights/uniformer_s-k400-v6.pth`（四通道扩维）在 `v16_16f_224_miw` 上以 `Super-V15` KD + `noise_weights_v15.json` 训 4-fold OOF + full。
- **避坑**：Lazyshu 负结果已证明 16-bit 原始深度阈值不适用于本题伪彩，且过重随机丢帧会破坏短动作时序。
- **价值**：`UniFormer-S`（局部 3D 卷积 + 全局注意力混合）+ `MIW` 动态窗口与云端纯 ViT/CNN 完全异构，参数仅 ~21M，可轻松塞进 Twin-Tower。

### 方案 B：NoahOksuz 冠军“伪彩解算 + 帧间差分流”四通道 `TSM-R50`（~2.0 小时）
- **来源精华**：`runs/cuhkx_ref_notes/noah_readme.txt` + `competition/candidates-v6/TSM-models.py` + `exp01` 里的 `decode_jet_depth`。
- **做法**：
  - 不直接喂原始伪彩 RGB，而是用 `decode_jet_depth` 还原标量深度 $D_t$，构造 **4 通道时空差分输入**：
    `[D_t, |D_{t+1} - D_t|, IR_t, |IR_{t+1} - IR_t|]`。
  - 用 `weights/tsm_r50-k400-v6.pth`（Temporal Shift Module，通道时移零参数开销）在 `crop16-224-irc-v13` 上实时构造该 4 通道并训 4-fold OOF + full。
- **价值**：`TSM` + 显式帧间差分流对细微手部运动（写字、翻页、玩手机）极其敏感，且和所有直接看静态外观的模型形成最强互补。

### 方案 C：RuihanJia 铜牌“纯 IR 单模态专家支路” `X3D-M` / `ViT-S`（~1.5 小时）
- **来源精华**：`runs/cuhkx_ref_notes/ruihan_readme.txt` + `optimized/x3d_vendor.py`。
- **做法**：
  - 只取缓存第 4 通道（增强灰度 IR），复制或构造 `[IR_t, IR_{t+1}-IR_t, laplacian/edge(IR_t)]` 3 通道（完全不看 Depth_Color 伪彩噪声），用轻量 `weights/x3d_m-k400-v6.pth`（**仅 3.06M 参数**）或 `ViT-S` 训练纯 IR 专家。
- **价值**：专门修正 Depth 伪彩受背景桌面/反光干扰的错分样本；3.06M 参数几乎不占 100M 预算，随时可与 `91.6M` 级大模型组成合法 Twin-Tower（总参数 `94.6M <= 100M`）。

### 方案 D：17hand-object 手部弱项专攻 + Logit-Adjusted / 尾类加权 `X3D-M` 轻量专家（~1.5 小时）
- **来源精华**：`runs/cuhkx_ref_notes/hand17_readme.txt` + V15 `hard_class_f1` 诊断 + `cache/v15_16f_224_hand_irc`。
- **做法**：
  - 直接在 `cache/v15_16f_224_hand_irc`（姿态手腕 ROI）上训练 `X3D-M`（3.06M），损失函数采用 **Class-Balanced / Logit-Adjusted CE**，并对 5 个极弱类（18, 22, 24, 26, 35）及低频长尾类提高样本/类别权重，专攻 **40 类 Macro-F1（占自动分 10 分）**。
- **价值**：3.06M 参数专门服务手部动作与长尾 Macro-F1，和全局 91M 主力模型互补。

### 方案 E（最后 1 小时）：本地 OOF 校准（Noah 温度缩放）+ 跨模型融合预演
- 利用 `runs/v9-oof/folds_4subject.json` 仅在 1,995 条 4-fold OOF 上对 A/B/C/D 产出的 `oof.npz` 做温度缩放与非负融合搜索，记录验证集无泄漏对照表现；留好各模型的 `oof.npz` 与 `full/val_eval.npz`，明早直接与云端拉回的 8 个模型合并入 `exp09_eval_v16_twintower_and_agent.py`。

---

## 四、RTX 5070 Ti（12 GB / Windows）实操注意事项

1. **Python 解释器**：务必使用 `E:\SNN\wujie-action\.venv\Scripts\python.exe`。
2. **Windows DataLoader 约定**：必须设 `num_workers=0, pin_memory=False`，防止 Windows 多进程/共享内存卡死。
3. **12 GB 显存安全设置**：`bf16` 混合精度，`batch=4, grad_accum=4`（`X3D-M` / `TSM` / `UniFormer-S` 在 12 GB 上都很充裕；如跑 `ViT-B` 则降至 `batch=2, grad_accum=8`）。
4. **不要覆盖已有目录**：所有本地新实验输出请统一放到 `E:\SNN\wujie-action\runs\v16_local_<模型名>\` 下，与云端 `v16_runs` 清晰隔离。
