# 观行知意比赛工作区

这是一个面向“学过CS50P、刚接触深度学习”的可运行起点。目标是把一段同步深度图和IR图像分类为40种日常动作之一。先理解数据和流程，再开展完整实验。


## 继续优化后的最终模型

完整验证准确率 **67.38%**，Macro F1 **61.55%**。最终包在`submission/optimized-generalize-20261025`；[新增探索与复验](runs/继续优化实验_20261025.md)。

## 上一阶段优化模型 2026年10月25日

完整验证准确率 **66.31%**，Macro F1 **59.88%**。

[对照实验与运行说明](runs/优化训练结果_20261025.md)。权重、代码ZIP、完整CSV和可运行code目录在`submission/optimized-20261025`；初版仍保留。Linux参考环境尚未验证。

## 已有初版模型 2026年10月20日

已用全部1995段数据训练5轮，采用第5轮best_ema。完整466段公开验证集：**准确率54.72%，Macro F1 43.44%**。这是真实初版，不是smoke演示。

- [训练结果和逐轮指标](runs/initial16-20261020-5ep/初版训练结果.md)
- [类别表现和错例HTML](runs/initial16-20261020-5ep/validation-report.html)
- 选定权重：`runs/initial16-20261020-5ep/best_ema.pt`；配置：同目录`inference-config.json`。
- 完整预测：`runs/initial16-20261020-5ep/validation.csv`。
- 可运行代码ZIP和单独model.pt：`submission/initial16-20261020-5ep/`，已通过本机离线加载检查。

重新运行已训练模型（无需重训）：

```powershell
.\.venv\Scripts\python.exe tools/project.py predict --run runs/initial16-20261020-5ep
```

Linux参考环境与正式技术报告尚未完成；不要把验证集结果当成组织方封闭测试成绩。

## 先做这三步

在VS Code选择“文件 → 打开文件夹”，打开本目录。终端使用PowerShell，工作目录必须是项目根目录。

```powershell
# 1. 检查GPU环境，实际进行张量计算和反向传播。
.\.venv\Scripts\python.exe tools/project.py check-env
# 2. 查看你们的数据。生成runs/preview.png，点击图片即可查看。
.\.venv\Scripts\python.exe tools/project.py preview
# 3. 读取已完成的检查记录，再学习代码；不要立即重复长任务。
Get-Content runs/验收记录.md -Encoding UTF8
```

VS Code右下角选择本项目`.venv\Scripts\python.exe`。按Ctrl+Shift+B可运行环境检查；按F5可调试数据预览。命令使用明确的解释器路径，不依赖是否激活环境。

如果换电脑或环境丢失，执行`powershell -ExecutionPolicy Bypass -File environment/setup_windows.ps1`，详见环境说明。

## 阅读顺序

1. [赛题与交付](docs/01_赛题与交付.md)：我们要做什么、评分和限制。
2. [物品与数据用途](docs/02_物品与数据用途.md)：每个目录、清单、图像、缓存、权重的用途。
3. [学习路径](docs/03_学习路径.md)：按实际成果学习，不用先学完所有数学。
4. [代码导读](docs/04_代码导读.md)：从输入到输出，读懂关键张量和训练步骤。
5. [操作手册](docs/05_操作手册.md)：小规模检查、完整训练、预测、分析与打包。
6. [AI协作](docs/06_AI协作.md)：复制提示词，让AI解释、排错和协助实验。
7. [AutoDL复现](docs/07_AutoDL复现.md)：与官方环境对应的Linux操作。

## 重要的区分

- `competition/official`是原始官方代码，`baseline`是加了注释和少量兼容修正的工作副本。
- `data/raw`为原始训练/验证资料；不移动、不重标、不将验证集用于梯度更新。
- `weights/pretrained.pth`是通用公开预训练参数；`runs/*/*.pt`才是本题训练产生的模型。
- `runs/smoke`和`submission/demo`仅证明工程流程能运行，不能代表模型效果，也不能作为正式成果提交。
- 本地使用适配显卡的CUDA12.8版PyTorch。官方参考环境为CUDA11.8，两套环境不能混为一谈；Linux是否验证见验收记录。

正式提交时官网需要代码ZIP、466段预测CSV、技术报告PDF、网页说明；权重另发赛事管理QQ。此项目不会自动替你们提交或发送文件。
