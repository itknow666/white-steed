# 标尺报告：tta-validation-base

- 样本数：466
- accuracy：**71.89%**  95% CI [67.81, 75.75]
- macro F1（40 类固定分母，与项目口径一致）：**68.33%**  95% CI [62.83, 71.33]
- 最差 5 类平均召回：21.33%
- 其中最差 5 类：25_Watch_TV(0%, n=3)、24_Use_a_mobile_phone(17%, n=6)、26_Play_games(17%, n=6)、19_Make_a_phone_call(33%, n=6)、18_Write(40%, n=5)
- bootstrap：2000 次重采样，seed=42

## 最容易错的 10 类（按召回升序）

| class | 类别名 | train_n | val_n | precision | recall | F1 |
|---:|---|---:|---:|---:|---:|---:|
| 25 | 25_Watch_TV | 6 | 3 | 0.0% | 0.0% | 0.0% |
| 24 | 24_Use_a_mobile_phone | 39 | 6 | 14.3% | 16.7% | 15.4% |
| 26 | 26_Play_games | 23 | 6 | 100.0% | 16.7% | 28.6% |
| 19 | 19_Make_a_phone_call | 34 | 6 | 25.0% | 33.3% | 28.6% |
| 18 | 18_Write | 31 | 5 | 28.6% | 40.0% | 33.3% |
| 35 | 35_Do_lunges | 12 | 11 | 100.0% | 45.5% | 62.5% |
| 20 | 20_Check_the_time | 67 | 15 | 46.7% | 46.7% | 46.7% |
| 9 | 9_Pour_drinks | 85 | 16 | 66.7% | 50.0% | 57.1% |
| 23 | 23_Listen_to_music_with_headphones | 49 | 14 | 41.2% | 50.0% | 45.2% |
| 39 | 39_Take_body_temperature | 38 | 6 | 50.0% | 50.0% | 50.0% |

## 图

- `per-class-recall.png`
- `train-count-vs-recall.png`

> 口径提醒：这是**当前权重在给定划分上的抽检**。若划分是 validation，样本未参与训练，但该划分曾被用于选型（选择偏差方向是偏高）；若是 train，则为 in-sample 数字，不能当泛化估计。
