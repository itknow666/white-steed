# 第四轮模型与源码

本轮候选优于旧最佳，已更新项目最新模型指针。

本包候选准确率：68.24%，Macro F1：63.04%，仅为公开验证集结果。
model.pt是本包实际候选权重，code.zip是配套赛事代码包；validation.csv为466段预测。
全部源码和五组实验配置在开发源码，细节见实验结果.md。原始数据、缓存、Python环境、训练断点未放入本包，仍保留在E:/SNN/wujie-action。

在本机项目环境中运行（PowerShell，先进入本包解压后的目录）：

```powershell
Copy-Item ./model.pt ./运行代码/model.pt
& E:/SNN/wujie-action/.venv/Scripts/python.exe ./运行代码/predict.py --dataset E:/SNN/wujie-action/data/raw/validation --config ./运行代码/config.json --output ./复现预测.csv
```

如需复训，请使用原项目结构和optimized/run_ablation_v4.py，依赖快照见environment。已有完成结果不会重复训练；恢复须保留resume.pt。
完整重复本轮训练还需要原项目runs/crop16-v2-20261025/best_ema.pt作为共同起点，本包没有重复打包该历史初始化权重；它仍保留在原项目中。本包model.pt可以独立用于推理。
官网只提交code.zip和CSV/报告PDF，模型权重按赛事要求单独交付，不上传整个大压缩包。正式技术报告PDF与Linux复验尚未完成。
