## 观行知意 V15 · 深度与红外双视图动作识别

模型从每段同步深度图和红外图中取 16 帧，用红外人物检测确定裁剪区域，再将全身和上半身两个视图交给共享的 VideoMAE 双视图模型，输出 40 类动作分数。

ZIP 根目录的 inference.py 和 config.json 是离线测评入口。training/tools/v15_train_student.py 是训练入口，training/configs/ 保存两组训练配置和四折划分。最终权重由 V14 锚点和 V15 的 seed42、seed101 两个最佳 EMA 权重等权合成。训练命令和资产路径见 ZIP 内的 README.md。

复验环境为 Linux、RTX 4090、Python 3.10.20、PyTorch 2.5.1+cu118 和 torchvision 0.20.1+cu118。由评测器传入 model.pt 的路径，通过 Model(config, device).predict(sample_path) 逐段推理。随附 CSV 对应同一冻结模型，公开验证命中 353/466，准确率 75.75%，Macro F1 73.68%。

## 训练复现

以下训练路径均相对于 training/。准备 crop16-224-irc-v13 与 crop16-224-upper-irc-v14 两套项目原始缓存，置于 cache/ 下，保留 manifest.json、train.npy 和 validation.npy。把 V14 冻结锚点放在 submission/v14-dualview-champion-20261202/model.pt。训练缓存、比赛数据、大权重和 OOF 产物由项目训练档案另行提供。执行前把 training/configs/folds_4subject.json 复制到 training/runs/v9-oof/，将 super_oof_v15.npz 与 noise_weights_v15.json 放到 training/runs/v15_from_colab/。如需运行权重合成脚本里的历史原图对照，把 ZIP 根目录的 yolo11n.pt 复制到训练目录内的 V14 代码目录。

运行以下两条命令。完整训练仅以赛题训练集更新参数，公开验证集用于检查点选择。

    python tools/v15_train_student.py --full-cache cache/crop16-224-irc-v13 --upper-cache cache/crop16-224-upper-irc-v14 --init-mode ckpt --initial submission/v14-dualview-champion-20261202/model.pt --output runs/v15_champ_stage2_superv15 --dyn-jet --ir-jitter --epochs 8 --batch 2 --grad-accum 8 --lr 8e-6 --class-power 0.50 --kd-mode hybrid --seed 42 --teachers runs/v15_from_colab/super_oof_v15.npz --noise-weights runs/v15_from_colab/noise_weights_v15.json
    python tools/v15_train_student.py --full-cache cache/crop16-224-irc-v13 --upper-cache cache/crop16-224-upper-irc-v14 --init-mode ckpt --initial submission/v14-dualview-champion-20261202/model.pt --output runs/v15_champ_stage2_superv15_s101 --dyn-jet --ir-jitter --epochs 8 --batch 2 --grad-accum 8 --lr 8e-6 --class-power 0.45 --kd-mode hybrid --seed 101 --teachers runs/v15_from_colab/super_oof_v15.npz --noise-weights runs/v15_from_colab/noise_weights_v15.json

三权重等权合成及候选评估见 tools/v15_final_showdown.py。教师训练和合并入口为 tools/v15_train_giant_teacher.py，教师产物从项目训练档案放入 runs/。重训教师需另准备 transformers 与公开预训练权重。离线推理使用根目录的运行文件和依赖，最终 model.pt 通过赛事管理 QQ 单独提供。
