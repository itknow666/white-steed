# 观行知意 A 角色：A1–A7 下一轮可归因实验建议

- 文档身份：研究建议，供即将做训练的 Codex 使用，不是实验结果，也不是发布说明。
- 撰写时间：2026-11-26 13:30（Asia/Shanghai，UTC+8）
- 作者角色：Grok 仅做文献核实与实验设计，不启动 GPU，不改训练代码、权重、缓存、官方包或碎碎念。
- 当前最佳（未改变）：crop192-control，官方 343/466（73.61%），Macro F1 70.13%，官方包权重 SHA256 `d77ab2de4382d421cf7a1e07cb4ba2c89fb2da7bde057b144dde521750eb7c88`。发布门槛仍是严格超过当时最佳正确数，至少 344/466。本文件中的任何建议，即使看起来有希望，也必须先完成官方 466 段正常双路原图验收，再把证据交给用户，不得自行发布。
- 合规（沿用交接表）：只用赛事允许的深度、红外及其派生，以及公开通用预训练；验证标签与封闭测试不得用于选权、融合拟合、筛样本或调阈值；对照必须同起点、同配置、单一主要变量；未过门槛的历史结果（含 A1–A7）不得作为新的最佳起点。
- 共享对照：若续训配方、脚本、种子与均匀缓存 `crop16-192-v3` 与本轮一致，可复用已完成的共享普通续训对照（官方 342/466，目录 `runs\v8-shared-continue-20261126\control\`）。若脚本或数据流发生变化，必须重跑匹配对照，并核对第 1 步损失等随机流指纹。

---

## 1. 本轮证据（只读复核，供建议锚定）

| 方向 | 实验 ID | 官方正确数 | 对照 | 关键结论 |
|---|---|---:|---|---|
| A1 | A1-20261125-person-align | 对齐 339，普通续训 340 | 低于基线 343 | 跨人物同类对齐未让留出人物受益 |
| A2 | A2-20261125-local-spatial | 局部与对照均为 339 | 低于基线 | 倒饮料/搅拌未改善，吃东西略退，全身动作未退 |
| A3 | A3-20261126-complement-fusion | 冻结 identity，343 | 与基线相同 | 理想上限存在（全部系统 404，五模型池 361）；红外独有改对 15、改错 48；训练可拟合的条件融合改判数为 0 |
| A4 | A4-20261126-depth-cue | 帧差残差 340 | 共享续训 342 | 帧差动作覆盖 0.731，梯度仅 0.386 且偏背景故未做；弓步蹲仍 3/11 |
| A5 | A5-20261126-motion-sample | 分段运动取帧 332 | 共享续训 342 | 亏损主要在长于 16 帧；短片接近；局部弓步蹲/倒饮料/吃东西略升但净亏 |
| A6 | A6-20261126-prototype-admission | 未新训，无新 466 | — | 拟降权 21 条，抽查后多数是相邻难样本，仅 2–4 条像错标且集中两个人物 |
| A7 | A7-20261126-quality-gate | 冻结 identity，343 | 固定融合 342 | 训练集红外相对主模型独有改对 11、改错 127，无一类改对不少于改错；1024 组 LOPO 全为 0 改判 |

这些结果已经写进碎碎念与各 run 目录，下文不再把计划写成结果，也不重跑上述组别。

---

## 2. 分方向建议

每个方向只给**一条主建议**。备选仅在主建议因前置诊断无法执行时使用，不得与主建议并列开网格。成功标准一律包含：官方 466 段唯一 ID、官方类别顺序 0–39、正确数与 Macro F1；只有正确数 ≥ 344 才具备发布讨论资格。失败同样要记碎碎念。

### A1 跨人物泛化｜主建议：以训练人物为组的 GroupDRO，不再做同类中心对齐

**要验证的假设：** A1 的失败对象是“把不同训练人物的同类特征拉齐”，而不是“人物是需要被重视的训练组”。显式对齐可能抹掉对未见人物仍有用的风格信息，并已表现为留出人物未受益（对齐 339，续训 340，均低于 343）。若改为最小化**最差训练人物**的风险，有可能提高对验证集三位未见人物的最差/平均表现，而不强迫类中心重合。

**唯一主要变量：** 在与共享续训完全相同的配方上，把训练人物当作 Group DRO 的分组，用在线指数梯度更新各组权重，优化最差组损失。不得同时再加对齐损失、新骨干或新采样。`dro_eta` 必须预训练登记一个值（建议先用 Sagawa 等实现中的常用小步长，例如 0.01），禁止用验证集搜一组 η。

**对照：** 同起点、同缓存、同种子、同两轮配方的普通续训（优先复用已有共享对照 342/466，若实现 DRO 时随机流被打乱则重跑匹配对照）。

**起点：** crop192-control，官方包权重 SHA256 `d77ab2de…750eb7c88`，续训文件 SHA256 `b31c3f29571f5171e7fb128c0ecc431df73395fb311cd817b5cb6fe96c008473`。

**预算：** 一组 DRO + 必要时一组匹配对照，2 epoch，batch 8，其余超参不动。重点看验证三位人物各自正确数，以及最差人物是否相对对照改善。

**成功/失败看什么：** 官方 466 正确数是否严格超过对照且达到 ≥ 344；user1 / user16 / user23 是否不再像 A1 那样全无获益。若平均正确数下降或最差人物更差，即记失败，不要加对齐项“再补一刀”。

**为何比该方向其他想法更值得做：** Gulrajani 与 Lopez-Paz 在 DomainBed 上表明，许多域泛化算法在严谨对照下并不稳定超过仔细实现的经验风险最小化（ERM）；这与 A1“对齐不如普通续训、更不如原最佳”一致，因此不应再加大对齐强度。Sagawa 等的 Group DRO 针对的是**预先知道的训练组移位**（这里就是人物），并且强调过参数网络需要足够正则或早停——当前两轮低学习率续训本身已偏早停，变量干净。备选风格混合（MixStyle）不拉齐类中心，但与“最差人物风险”相比，和 A1 失败机制的对应更间接，故只作备选。

**文献：**

- Ishaan Gulrajani, David Lopez-Paz. *In Search of Lost Domain Generalization*. ICLR 2021. https://arxiv.org/abs/2007.01434
- Shiori Sagawa, Pang Wei Koh, Tatsunori B. Hashimoto, Percy Liang. *Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization*. ICLR 2020. https://arxiv.org/abs/1911.08731 ，OpenReview：https://openreview.net/forum?id=ryxGuJrFvS
- 备选相关：Kaiyang Zhou, Yongxin Yang, Yu Qiao, Tao Xiang. *Domain Generalization with MixStyle*. ICLR 2021. https://arxiv.org/abs/2104.02008

**备选（仅当 GroupDRO 实现会破坏匹配对照且短期无法隔离时）：** 在浅层对训练样本做 MixStyle 特征统计混合，不加任何类中心对齐。仍然必须有同配方对照。

**明确不要再做：** 同类跨人物中心/原型对齐、在对齐损失上搜权重、用验证人物调对齐强度。

---

### A2 细粒度手物混淆｜主建议：上手/手物带宽上的零初始化时序关系残差，不再做空间池化残差

**要验证的假设：** A2 把上半身或运动能量加权区域做空间池化后加到全局分类上，倒饮料/搅拌完全没有改善，说明瓶颈更像是**时间上的过程关系**（倒与搅、取餐具与搅拌的先后与互动），而不是“有没有注意到上半身”。若只在手物/上半身特征带上对 16 帧做短阶时序关系（2 帧、3 帧），并以零初始化残差接回原分类，有可能改善这些易混对，同时检查全身动作是否退步。

**唯一主要变量：** 在共享骨干的上手区域特征带上，增加一个很小的时序关系模块（TRN 式的 2 帧与 3 帧关系即可，不要做成多尺度大头），最后一层全零，训练前 logit 必须与纯模型一致（在 eval 模式检查，并恢复 RNG）。不加新的空间池化分支，不改取帧，不改输入尺寸。

**对照：** 同起点同配方普通续训（可复用共享对照，若新模块初始化干扰随机流则重跑，第 1 步损失须能对上）。

**起点：** 同上，crop192-control。

**预算：** 一组关系残差 + 必要时匹配对照，2 epoch。实现后先做零初始化与随机流检查，再训练。关注官方混淆：倒饮料↔搅拌、吃东西↔自我按摩；全身动作 28–36 不得作为牺牲品。

**成功/失败看什么：** 官方正确数是否超过对照并达到 ≥ 344；目标互混是否下降，全身动作是否不退。若正确数持平或下降，或只改对了少量手物却改错全身，即失败，不要再堆空间注意力。

**为何比该方向其他想法更值得做：** A2 已经否定了“再做一个局部空间残差”这条路。Materzynska 等在 Something-Else 中表明，细粒度动作更依赖手与物体的时空交互，而不是整图类别原型；Zhou 等的 Temporal Relation Network 专门对稀疏采样帧之间的有序关系建模，与倒/搅这类过程类混淆直接对应。比再做一次上半身 GAP 或通道注意力更对症。

**文献：**

- Bolei Zhou, Alex Andonian, Aude Oliva, Antonio Torralba. *Temporal Relational Reasoning in Videos*. ECCV 2018. https://arxiv.org/abs/1711.08496 ，开放获取：https://openaccess.thecvf.com/content_ECCV_2018/html/Bolei_Zhou_Temporal_Relational_Reasoning_ECCV_2018_paper.html
- Joanna Materzynska, Tete Xiao, Roei Herzig, Huijuan Xu, Xiaolong Wang, Trevor Darrell. *Something-Else: Compositional Action Recognition with Spatial-Temporal Interaction Networks*. CVPR 2020. https://arxiv.org/abs/1912.09930 ，开放获取：https://openaccess.thecvf.com/content_CVPR_2020/html/Materzynska_Something-Else_Compositional_Action_Recognition_With_Spatial-Temporal_Interaction_Networks_CVPR_2020_paper.html

**备选：** 若关系模块参数或实现风险过大，退化为“只对上手特征带做零初始化的时序差分残差”（仍是时序变量，不是 A2 的空间池化）。

**明确不要再做：** 重复 A2 的上半身/运动能量空间池化残差；在同一残差上搜学习率倍数；为了手物检测再引入会突破参数上限或赛事范围的新检测器（现有人物检测器可继续用于裁剪，但本建议的变量不是新检测器）。

---

### A3 互补利用｜主建议：预登记的同族模型均匀合并（权重汤或概率等权），不用验证集挑规则

**要验证的假设：** A3 已经证明“按置信差和类别允许集决定何时改信”在训练人物留出上改判数为 0，冻结为 identity。但这只否定了**条件改信**，还没有否定**对已经接近的同族模型做固定等权合并**。kd-non-target 官方与主模型同为 343，且相对主模型 +3/−3，说明错误不完全重合。若在训练人物留出上，等权合并的净收益为正，再冻结该规则去跑官方 466，有可能在不看验证标签的前提下吃到少量互补；若留出净收益 ≤ 0，则必须冻结为只用主模型。

**唯一主要变量：** 预先登记为“主模型与 kd-non-target 各 1/2”。若两份 `best_ema.pt` 架构与键完全兼容，优先做权重平均（推理成本不变，见 Model soups）；否则做对数或概率的等权平均。禁止用官方 466 或任何验证标签做贪心加入、系数搜索或模型挑选。12 折训练人物留出是唯一的去留依据。

**对照：** crop192-control 官方 343/466 预测（已有官方 CSV）。合并结果必须写成官方格式 CSV，核对 466 唯一 ID 与类别范围。

**起点：** 主模型仍是 crop192-control；另一组分量为已有 kd-non-target 官方权重/预测，不再新训骨干。不要把红外专家放进这组等权（A7 已表明 0.85/0.15 的红外固定融合是 342，净亏 1）。

**预算：** 不新训。先做训练人物留出，再冻结并写 466 段预测。全程应能在 CPU/短时完成；不要为了这条建议占用 GPU 训练。

**成功/失败看什么：** 若留出净收益 ≤ 0，结论就是“等权合并也不可迁移”，官方应保持 343，记失败但有诊断价值。若留出净收益 > 0 且官方正确数 ≥ 344，才具备发布讨论资格。只看正确数，不以理想上限 361/404 作为成绩。

**为何比该方向其他想法更值得做：** Wortsman 等表明，对同族微调模型做权重平均，常能在不增加推理成本时提高精度；但论文中的贪心汤是按**留出验证准确率**决定是否加入模型——在本赛题里，官方验证集不得承担这一角色，所以必须改成预训练登记的等权，并用训练人物留出决定是否启用。这与 A3 已证伪的条件门控是不同变量，也避开了把弱红外专家拉进固定融合的已知亏损路径。

**文献：**

- Mitchell Wortsman, Gabriel Ilharco, Samir Yitzhak Gadre, Rebecca Roelofs, Raphael Gontijo-Lopes, Ari S. Morcos, Hongseok Namkoong, Ali Farhadi, Yair Carmon, Simon Kornblith, Ludwig Schmidt. *Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time*. ICML 2022. https://arxiv.org/abs/2203.05482 ，PMLR：https://proceedings.mlr.press/v162/wortsman22a.html

**备选：** 仅当两模型等权在训练留出上为正、还想看是否值得加入同一家族的 seed43 时，用训练留出比较“两模型等权 vs 三模型等权”，仍然不得看验证标签。三模型不是默认主建议。

**明确不要再做：** 再搜一遍置信差 × 主模型置信上限 × 类别允许集（A3 已 294 组全 0）；把理想互补上限当作可发布成绩；用验证集做贪心模型汤。

---

### A4 深度几何编码｜主建议：用人物裁剪内的相对几何编码替换伪彩深度，而不是再加帧差/梯度残差

**要验证的假设：** 伪彩颜色不是米/毫米。A4 帧差残差动作覆盖虽高（0.731），官方却是 340，低于续训对照 342，弓步蹲仍为 3/11。这说明弓步蹲/深蹲的核心差别更像是**身体几何与支撑结构**（前后分腿、深度方向上的腿部配置），而不是“有没有运动”。帧差会响应两类动作共同的上下运动；空间梯度又把大量能量放到裁剪背景上（覆盖仅 0.386）。因此下一变量应是**相对几何深度编码**，不是再做一个运动残差。

**唯一主要变量：** 深度支路的输入表征。先做不占 GPU 的可逆性与覆盖诊断（只在训练集上）：检查当前 `Depth_Color` 是否对应可反演的已知色图；若可反演或可得到单调的标量代理，则在人物框内构造三通道几何编码——例如（1）相对深度（减去框内中位数，使躯干附近归零），（2）框内垂直位置/高度通道，（3）框内深度斜率或简化法向——用来**替换**原来的伪彩三通道，红外通道保持不变，16 帧与 192 尺寸不变。这是 Gupta 等 HHA 的精神迁移，而不是把需要相机内参和度量深度的完整 HHA 硬套到本数据上。

**对照：** 原伪彩深度 + 红外的同配方续训（共享对照 342/466）。不要用帧差残差组当对照。

**起点：** crop192-control。

**预算：** 先完成训练集诊断与若干条覆盖可视化（弓步蹲/深蹲、走、手物、背景变化），确认几何通道主要落在身体而非背景后，再训一组替换编码的续训，2 epoch。若色图无法得到稳定单调代理，不要勉强开训，改走备选或如实记录“前置诊断不足”。

**成功/失败看什么：** 官方 466 是否超过对照并达到 ≥ 344；弓步蹲与深蹲的互混是否下降；走与手物是否不退；背景变化误判是否增加。编码若让背景结构更突出而身体几何不清晰，即使训练跑完也视为表征失败。

**为何比该方向其他想法更值得做：** Gupta、Girshick、Arbeláez 与 Malik 在 ECCV 2014 证明，把深度写成几何上有意义的嵌入（水平视差、离地高度、与重力夹角）比直接把深度图送给 CNN 更有效。A4 已经表明：在原伪彩旁加运动线索补不了姿态结构混淆。再做梯度残差只是重复“在错误表征上加适配器”。先改表征，再谈残差。

**文献：**

- Saurabh Gupta, Ross Girshick, Pablo Arbeláez, Jitendra Malik. *Learning Rich Features from RGB-D Images for Object Detection and Segmentation*. ECCV 2014, LNCS 8695, pp. 345–360. DOI: https://doi.org/10.1007/978-3-319-10584-0_23 ，预印本：https://arxiv.org/abs/1407.5736

**备选：** 若色图完全不可反演，则退化为单通道“框内相对伪彩亮度/第一主成分”，减去框内中位数后复制或填到深度支路，仍与原伪彩对照。这比完整三通道几何弱，只用于回答“相对化本身有没有用”。

**明确不要再做：** 伪彩帧差残差（已 340 < 342）；空间梯度残差（覆盖差且偏背景）；在已经失败的残差上搜学习率或层数。

---

### A5 时序覆盖｜主建议：固定 16 帧预算下的均匀时间金字塔，不再按运动能量取帧

**要验证的假设：** A5 分段运动取帧在长于 16 帧的片段上明显亏损（265/377 对对照 274/377），短片因回退 linspace 几乎持平（67/89 对 68/89）。运动能量取样会加密“动得猛”的帧，却可能丢掉判别姿态的静止段（例如弓步蹲或深蹲的下蹲保持、倒饮料前后的持杯姿态）。SlowFast 把慢通路留给空间语义与姿态、快通路留给运动；A5 相当于只偏向快通路取样。下一变量应是：**仍用均匀取样，但把 16 帧预算分成全局覆盖与中段加密**，两路同步，保留首尾。

**唯一主要变量：** 取帧规则。预登记为：8 帧对整段均匀取样（必须含首尾）+ 8 帧对中间 50% 时段均匀取样，两路深度/红外用同一组下标，总数仍为 16，分辨率仍为 192。禁止再引入红外运动能量或显著性。短于 16 帧仍回退官方 linspace。

**对照：** 现行整段 16 帧均匀 linspace（共享对照 342/466）。必须用同一套官方裁剪框建新缓存，并保留与均匀取样的下标差诊断。

**起点：** crop192-control。

**预算：** 建缓存（CPU）+ 一组续训 2 epoch + 官方 466（推理需打开对应的均匀金字塔取样配置）。记录短片重复帧、长片正确数、弓步蹲/深蹲/手物，以及相对均匀对照的推理耗时。

**成功/失败看什么：** 官方正确数是否超过均匀对照并达到 ≥ 344；长于 16 帧子集是否不再像 A5 那样净亏。若长片无改善或短片明显变差，即失败，不要再改中段比例做网格。

**为何比该方向其他想法更值得做：** Wang 等的 Temporal Segment Networks 把均匀分段取样确立为稳健默认，这已被 A5 再次支持（332 < 342）。Feichtenhofer 等的 SlowFast 解释了为什么“只跟运动走”会伤害需要静态语义的类别。Yang 等的 TPN 讨论了输入级时间金字塔，但完整特征级 TPN 会引入新模块与超参，不适合作本轮单一变量。A5 局部类别有过小幅改对，说明中段信息可能有用，但必须去掉运动偏置后再测。

**文献：**

- Limin Wang, Yuanjun Xiong, Zhe Wang, Yu Qiao, Dahua Lin, Xiaoou Tang, Luc Van Gool. *Temporal Segment Networks: Towards Good Practices for Deep Action Recognition*. ECCV 2016. https://arxiv.org/abs/1608.00859 ，DOI：https://doi.org/10.1007/978-3-319-46484-8_2
- Christoph Feichtenhofer, Haoqi Fan, Jitendra Malik, Kaiming He. *SlowFast Networks for Video Recognition*. ICCV 2019. https://arxiv.org/abs/1812.03982 ，开放获取：https://openaccess.thecvf.com/content_ICCV_2019/html/Feichtenhofer_SlowFast_Networks_for_Video_Recognition_ICCV_2019_paper.html
- Ceyuan Yang, Yinghao Xu, Jianping Shi, Bo Dai, Bolei Zhou. *Temporal Pyramid Network for Action Recognition*. CVPR 2020. https://arxiv.org/abs/2004.03548 ，开放获取：https://openaccess.thecvf.com/content_CVPR_2020/html/Yang_Temporal_Pyramid_Network_for_Action_Recognition_CVPR_2020_paper.html

**备选：** 仅当中段 50% 的前置诊断显示关键相位经常落在前段或后段时，改为“8 全局 + 4 前半 + 4 后半”，总数仍 16。这不是默认主建议，也不是让运动能量重新进门。

**明确不要再做：** 再调分段数或运动阈值；显著性/运动取样家族（与 A5 同方向，极可能再次伤害长片静止相位）。

---

### A6 相邻类重叠｜主建议：用训练集混淆预登记的成对软化/成对混淆正则，而不是降权 21 条样本

**要验证的假设：** A6 抽查说明，拟降权的 21 条多数不是错标，而是相邻动作的难样本或人物风格（拿餐具↔搅拌饮料 9 条，餐具↔擦碗/吃东西 4 条，读文件→翻页 3 条），且 17/21 集中在 user6 与 user17。把它们降权，有把人物风格当成噪声的风险。更合理的假设是：**这些类对在标签上本就相邻、过程重叠**，应对这些预登记类对施加成对混淆正则或对称的轻度标签软化，降低过度自信，而不是改样本准入。

**唯一主要变量：** 损失。成对集合必须只由起点模型在**官方训练集**上的混淆预先登记（建议起点就是上述相邻对，写进 hypothesis 后冻结），不得根据验证混淆增删。实现上采用 Dubey 等 Pairwise Confusion 的思路：对来自不同但属于预登记相邻对的样本，增加预测分布之间的轻度接近正则；或等价地，仅在这些类对之间做很小的对称标签平滑。λ 预训练登记一个小值，不在验证集上搜。全部原始标签保留，不丢样本。

**对照：** 同配方普通续训（共享对照）。不得把“降权 21 条”当作对照。

**起点：** crop192-control。

**预算：** 一组损失对照，2 epoch。必须报告少数类召回（弓步蹲、看电视等 A6 中几乎未被触及的类）以及三位验证人物。

**成功/失败看什么：** 官方正确数是否超过对照并达到 ≥ 344；预登记类对的互混是否下降；少数类与跨人物是否不伤。若只是把训练人物风格抹平、验证人物下降，即失败。

**为何比该方向其他想法更值得做：** Dubey 等指出，细粒度识别的核心困难之一是类间相似与过自信，Pairwise Confusion 用训练期成对正则改善泛化，且推理不加开销。Northcutt 等的 Confident Learning 适合在确认标签错误后再处理噪声；A6 目视后并不能把 21 条多数判为错标，因此不应把该工具拿来筛掉难样本。对 2–4 条高冲突样本做降权样本过少（约 0.1%–0.2%），统计上几乎不可能单独把 343 推到 344，只宜作为无力的备选，不宜当主实验。

**文献：**

- Abhimanyu Dubey, Otkrist Gupta, Pei Guo, Ramesh Raskar, Ryan Farrell, Nikhil Naik. *Pairwise Confusion for Fine-Grained Visual Classification*. ECCV 2018. https://arxiv.org/abs/1705.08016 ，开放获取：https://openaccess.thecvf.com/content_ECCV_2018/html/Abhimanyu_Dubey_Improving_Fine-Grained_Visual_ECCV_2018_paper.html
- 用于说明“不要把难样本当错标筛掉”：Curtis G. Northcutt, Lu Jiang, Isaac L. Chuang. *Confident Learning: Estimating Uncertainty in Dataset Labels*. Journal of Artificial Intelligence Research, 70:1373–1411, 2021. https://arxiv.org/abs/1911.00068 ，期刊：https://jair.org/index.php/jair/article/view/12125

**备选：** 仅对抽查中冲突最高且画面支持的 2–4 条（如 Walk 却似扫地）做可逆权重 0.3，其余保持 1。预期增益很小，只在主建议无法实现时才考虑，且仍禁止不可逆删除。

**明确不要再做：** 对 21 条拟降权清单做训练；不可逆丢样本；用验证集扩充“冲突名单”；把远离本类但训练集上判对的难样本一并降权。

---

### A7 多模态改信｜主建议：双专家一致才改信的预登记规则，不再搜质量阈值或类别允许集

**要验证的假设：** A7 表明，质量特征加红外置信差加按类允许集，在 12 折训练人物上 1024 组阈值的改判数全是 0，因为**没有任何一类**在训练集上满足“红外改对不少于改错”（红外独有改对 11、改错 127）。因此再搜红外质量门是重复劳动。A3 也显示单专家条件融合会被冻成 identity。一个尚未作为单一变量检验、且不必看验证标签的规则是：**只有当红外专家与深度专家预测为同一类、且都与主模型不同时，才把主模型改成该一致预测**。Deep Ensembles 的经验是，模型不一致往往对应更高不确定度；反之，两个独立专家一致反对主模型时，改信才可能比较安全。必须先在训练人物留出上计算净收益：若 ≤ 0，冻结为 identity，不得因为记得验证集上红外有 15 个独有改对而放宽规则。

**唯一主要变量：** 冻结的改信规则，从“质量/类别允许的单专家门控”换成“双专家一致才开关”。阈值不再搜索。不要在同一轮再加质量网格。训练留出净收益是唯一启用条件。

**对照：** crop192-control 官方 343/466，以及已经算过的固定 0.85/0.15 融合（342）。新规则的官方 CSV 必须在规则冻结之后生成。

**起点：** 已有 crop192、红外专家、深度专家的训练与官方预测，不新训骨干。

**预算：** 不新训。先只在训练集上统计“双专家一致且反对主模型”的改对/改错与 12 折留出，写进假设与冻结文件，再对官方 466 应用冻结规则。正常 466 正确数决定成败；单模态与既有扰动（红外×0.5、深度中央缺损）只作机制解释。若规则冻结为 identity，不必为机制重跑扰动，可沿用 `runs\v8-sensor-robustness-20261122\synthetic-stress.json` 并如实注明来源。

**成功/失败看什么：** 留出净收益 ≤ 0 则官方应为 343，结论是“一致规则在训练上同样不可迁移”，这是合法失败。仅当留出净收益 > 0 且官方正确数 ≥ 344 才可讨论发布。不得用验证集上那 15 个红外独有改对来修改规则。

**为何比该方向其他想法更值得做：** A7 已经把单专家、按类允许、质量阈值这条路走死；Han 等的可信多视图分类强调融合时应显式处理不确定度，但在本项目里再训练一套证据深度学习头，变量不够干净，也更容易在验证集上悄悄调参。先用一条零参数、预训练登记、可用训练留出否决的一致规则，才是对 A3/A7 失败原因的直接下一问：不是“红外质量够不够”，而是“两个专家是否在训练域里就存在可迁移的一致改对”。

**文献：**

- Balaji Lakshminarayanan, Alexander Pritzel, Charles Blundell. *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*. NeurIPS 2017. https://arxiv.org/abs/1612.01474 ，会议页：https://papers.nips.cc/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html
- 相关但不要当作本轮主实验去重训的融合框架：Zongbo Han, Changqing Zhang, Huazhu Fu, Joey Tianyi Zhou. *Trusted Multi-View Classification*. ICLR 2021. https://arxiv.org/abs/2102.02051

**备选：** 若训练留出显示一致规则也是 0 改判，则本方向停止再做门控/融合，把算力转给 A4 几何编码或 A5 均匀时间金字塔。不要为了“再想办法吃到验证集那 15 个”而打开验证标签。

**明确不要再做：** 重复 A7 的质量阈值 × 置信差 × 类别允许集网格；固定 0.85/0.15 红外融合（已 342）；用验证集挑选会改信的类别；把扰动集准确率当作能否迭代的判据。

---

## 3. 明确不建议再做的清单

1. 任何以 A1–A7 未过门槛结果为新起点的续训。
2. 再用跨人物同类中心/原型对齐（A1 已低于续训对照）。
3. 再做局部空间池化残差，或在其超参上网格搜索（A2 已与对照持平且手物未改善）。
4. 再搜条件融合或质量门控的阈值与类别允许集（A3、A7 在训练留出上改判数均为 0）。
5. 用官方验证标签或封闭测试拟合融合、门控、筛样本、模型汤成员或成对类清单。
6. 伪彩帧差残差、空间梯度残差（前者已输给对照，后者动作覆盖差且偏背景）。
7. 基于运动能量或显著性的取帧，以及为 A5 再调分段数。
8. 对 A6 的 21 条拟降权样本做训练，或不可逆删除样本。
9. 把红外专家以固定小权重并入主模型（A7 的 0.85/0.15 已净亏 1）。
10. 把理想互补上限（404/361）或单模态/扰动指标写成可发布成绩。
11. 为“多试几个超参”而破坏单一变量对照，或在官方 466 上做贪心模型选择。

---

## 4. 建议的执行顺序（供 Codex 排期，不是结果）

若只能先做一部分，优先不占长时 GPU、且直接针对“已看见但吃不到的互补”或“已证伪运动线索、尚未改几何/时序覆盖”的项目：

1. A3 等权合并与 A7 双专家一致规则（均不新训骨干，先做训练留出再冻结）。
2. A4 几何编码的 CPU 诊断；诊断成立再续训。
3. A5 均匀时间金字塔（需建缓存与一组续训）。
4. A6 成对混淆正则、A2 时序关系残差、A1 GroupDRO（均需匹配续训对照）。

任何一项官方正确数未达 344，都只写验收证据，不发布。

---

## 5. 参考文献（均已用公开页面核对标题、作者、年份与出处，不编造）

1. Gulrajani, I., & Lopez-Paz, D. (2021). In Search of Lost Domain Generalization. *ICLR 2021*. https://arxiv.org/abs/2007.01434
2. Sagawa, S., Koh, P. W., Hashimoto, T. B., & Liang, P. (2020). Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization. *ICLR 2020*. https://arxiv.org/abs/1911.08731
3. Zhou, K., Yang, Y., Qiao, Y., & Xiang, T. (2021). Domain Generalization with MixStyle. *ICLR 2021*. https://arxiv.org/abs/2104.02008
4. Zhou, B., Andonian, A., Oliva, A., & Torralba, A. (2018). Temporal Relational Reasoning in Videos. *ECCV 2018*. https://arxiv.org/abs/1711.08496
5. Materzynska, J., Xiao, T., Herzig, R., Xu, H., Wang, X., & Darrell, T. (2020). Something-Else: Compositional Action Recognition with Spatial-Temporal Interaction Networks. *CVPR 2020*. https://arxiv.org/abs/1912.09930
6. Wortsman, M., et al. (2022). Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time. *ICML 2022*. https://arxiv.org/abs/2203.05482 ；https://proceedings.mlr.press/v162/wortsman22a.html
7. Gupta, S., Girshick, R., Arbeláez, P., & Malik, J. (2014). Learning Rich Features from RGB-D Images for Object Detection and Segmentation. *ECCV 2014*. https://doi.org/10.1007/978-3-319-10584-0_23 ；https://arxiv.org/abs/1407.5736
8. Wang, L., et al. (2016). Temporal Segment Networks: Towards Good Practices for Deep Action Recognition. *ECCV 2016*. https://doi.org/10.1007/978-3-319-46484-8_2 ；https://arxiv.org/abs/1608.00859
9. Feichtenhofer, C., Fan, H., Malik, J., & He, K. (2019). SlowFast Networks for Video Recognition. *ICCV 2019*. https://arxiv.org/abs/1812.03982
10. Yang, C., Xu, Y., Shi, J., Dai, B., & Zhou, B. (2020). Temporal Pyramid Network for Action Recognition. *CVPR 2020*. https://arxiv.org/abs/2004.03548
11. Dubey, A., Gupta, O., Guo, P., Raskar, R., Farrell, R., & Naik, N. (2018). Pairwise Confusion for Fine-Grained Visual Classification. *ECCV 2018*. https://arxiv.org/abs/1705.08016
12. Northcutt, C. G., Jiang, L., & Chuang, I. L. (2021). Confident Learning: Estimating Uncertainty in Dataset Labels. *Journal of Artificial Intelligence Research, 70*, 1373–1411. https://arxiv.org/abs/1911.00068 ；https://jair.org/index.php/jair/article/view/12125
13. Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. *NeurIPS 2017*. https://arxiv.org/abs/1612.01474
14. Han, Z., Zhang, C., Fu, H., & Zhou, J. T. (2021). Trusted Multi-View Classification. *ICLR 2021*. https://arxiv.org/abs/2102.02051
