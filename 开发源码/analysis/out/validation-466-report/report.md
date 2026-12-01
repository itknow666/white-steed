# 标尺报告：validation-466

- 样本数：466
- accuracy：**68.24%**  95% CI [63.95, 72.53]
- macro F1（40 类固定分母，与项目口径一致）：**63.04%**  95% CI [57.45, 66.03]
- 最差 5 类平均召回：10.30%
- 其中最差 5 类：18_Write(0%, n=5)、25_Watch_TV(0%, n=3)、24_Use_a_mobile_phone(17%, n=6)、26_Play_games(17%, n=6)、35_Do_lunges(18%, n=11)
- bootstrap：2000 次重采样，seed=42

## 最容易错的 10 类（按召回升序）

| class | 类别名 | train_n | val_n | precision | recall | F1 |
|---:|---|---:|---:|---:|---:|---:|
| 18 | 18_Write | 31 | 5 | 0.0% | 0.0% | 0.0% |
| 25 | 25_Watch_TV | 6 | 3 | 0.0% | 0.0% | 0.0% |
| 24 | 24_Use_a_mobile_phone | 39 | 6 | 10.0% | 16.7% | 12.5% |
| 26 | 26_Play_games | 23 | 6 | 100.0% | 16.7% | 28.6% |
| 35 | 35_Do_lunges | 12 | 11 | 100.0% | 18.2% | 30.8% |
| 21 | 21_Read_documents | 55 | 12 | 30.8% | 33.3% | 32.0% |
| 27 | 27_Take_a_selfie | 27 | 8 | 60.0% | 37.5% | 46.2% |
| 23 | 23_Listen_to_music_with_headphones | 49 | 14 | 46.2% | 42.9% | 44.4% |
| 2 | 2_Comb_hair | 33 | 9 | 50.0% | 44.4% | 47.1% |
| 22 | 22_Turn_pages | 47 | 9 | 66.7% | 44.4% | 53.3% |

## 图

- `per-class-recall.png`
- `train-count-vs-recall.png`

> 口径提醒：这是**当前权重在给定划分上的抽检**。若划分是 validation，样本未参与训练，但该划分曾被用于选型（选择偏差方向是偏高）；若是 train，则为 in-sample 数字，不能当泛化估计。
