# 无界杯 / 观行知意 — 云盘材料整理清单

整理时间：2026-12-04（Asia/Shanghai）。来源为已连接的 Google 云盘（账号 itknow325@gmail.com），只读查看了 GitHub 仓库 [itknow666/white-steed](https://github.com/itknow666/white-steed)（默认分支 `main`）。

## 建议的 Git 路径前缀

仓库里已经有「观行知意」材料，顶层是：

```
README.md
观行知意实验记录/
  README.md
  baseline/  competition/  docs/  environment/  optimized/
  reports/   runs/         tools/ weights/      权重索引.json
  .vscode/
```

`docs/` 目前只到 `09_赛事要求总览_20261110.md`；`reports/` 里还没有 2026-12 的实验全报告与 V15 技术报告。最新一次提交是 2026-11-14 12:46（Asia/Shanghai）的 v7 迭代（验证集 71.89% / Macro F1 68.33%）。

建议把本目录按同一分类嵌进现有工程，而不是覆盖已有源码：

```
观行知意实验记录/提交与归档/01-赛题与规则/
观行知意实验记录/提交与归档/02-技术报告与作品自述/
观行知意实验记录/提交与归档/03-实验与复验报告/
观行知意实验记录/提交与归档/04-工作日志与交接/
观行知意实验记录/提交与归档/05-提交说明与验收/
观行知意实验记录/提交与归档/06-历代归档/
观行知意实验记录/提交与归档/07-脚本与工具/
观行知意实验记录/提交与归档/08-数据与配置/
观行知意实验记录/提交与归档/09-参考资料/
观行知意实验记录/提交与归档/10-云端同步包/
```

`MANIFEST.md` 一并放到 `观行知意实验记录/提交与归档/MANIFEST.md`。

两卷「历代思路与实验记录」ZIP 各约 76 MB，超过后续云端代理附件上限（单文件 25 MB、单次调用 46 MB），**不要解压进 git 树**。官方归档说明要求保持卷包完整。提交仓库时应：保留 ZIP 本体（可用 Git LFS），或只提交校验文件并在说明里写上云盘链接。

## 检索与组织范围

- 「观行知意」全文搜索已翻到没有 `nextPageToken`（第 1 页 50 条、第 2 页 50 条且与第 1 页有重叠、第 3 页 7 条）。
- 「无界杯」全文搜索 10 条，全部已覆盖；无「无界杯」文件夹。
- 相关文件夹已列出，主归档根是 `wujie-action-colab`（`1mrtNDzvF0WBOuh91Agv6DKcAjunVaMt8`）下的「观行知意｜V15 提交与历代实验归档」。
- 「已解压_观行知意研发档案」是两卷 ZIP 的展开形，内含完整源码与数十轮 `submission/` 实验目录。按归档说明，展开树不纳入本整理包，以免与官方 ZIP 重复且体积过大。
- 论文文件夹「论文——观行知意」两个均为空；「观行知意」两个父文件夹各自只包着这两个空目录。

## 官方校验（全部通过）

`06-历代归档/归档校验_SHA256.txt` 中 9 个条目，本目录对应文件的 SHA256 全部一致：

| 文件 | SHA256（前 16 位） |
|---|---|
| 观行知意_历代思路与实验记录_第1卷.zip | `7e0bdaf17f056fb6` |
| 观行知意_历代思路与实验记录_第2卷.zip | `c9bb56b80a44d789` |
| V15_训练源码配置与复验记录.zip | `90a0649b213f70eb` |
| V15_submission_code.zip（175927 字节，官方包） | `04632e951bcc45f9` |
| V15_技术报告.pdf（1090523 字节，正式材料） | `cd588f0613468513` |
| V15_作品自述.md（1889 字节，正式材料） | `a38b5643df61216d` |
| validation_19021_V15正式材料.csv | `3da739188b0eb795` |
| itknow的观行知意碎碎念.md | `2dd254318d18ecc0` |
| 归档索引.md | `f7fa25ebf46c6f95` |

## 统计

- 保留并下载到盒子：**148** 个文件，共 **198,540,227** 字节（约 189.3 MiB）。
- 分类目录 10 个，另加 `_inventory/`（检索原始 JSON，不必提交仓库）。
- 同名不同大小的版本放在各分类的 `versions/` 下，文件名带大小或来源后缀。

## 分类目录（盒子路径）

```
/workspace/wujie-guanxingzhiyi/
  01-赛题与规则/          10 个（规则 PDF、赛题说明、docs 01–07 与 09）
  02-技术报告与作品自述/  14 个（官方报告/自述 + 3 份报告稿 + 4 份自述稿 + 模板）
  03-实验与复验报告/      22 个（12/03 与 12/04 全报告、复验、冲刺小结、RTX 计时、图表）
  04-工作日志与交接/      46 个（碎碎念、V1–V6 日志、V8 方向笔记 10–34、各次交接）
  05-提交说明与验收/      12 个（官方提交 ZIP + 7 个不同大小的代码包版本）
  06-历代归档/            14 个（两卷 76MB ZIP、V15 训练复验 ZIP、说明与 SHA 清单）
  07-脚本与工具/          12 个（解压笔记本、watchdog、交接脚本、V16 Colab）
  08-数据与配置/          10 个（oracle、校验和、三份不同大小的 validation.csv）
  09-参考资料/             4 个（CUHK-X 清单与相关论文材料）
  10-云端同步包/           4 个（v13/v15/v16 的较小 tar.gz，不含 2GB/5GB 整包）
  MANIFEST.md
```

---

## 保留文件明细

下列「云盘修改时间」已从 UTC 转到 Asia/Shanghai。个别只在文件夹列表里出现、搜索结果未带精确时间的条目标为「（文件夹列表）」。

### 01-赛题与规则

| 最终路径 | 云盘原名 | fileId | 大小 | 云盘修改时间（Asia/Shanghai） | 保留原因 |
|---|---|---|---:|---|---|
| 01-赛题与规则/scoring-rules.pdf | scoring-rules.pdf | `1ldEwvNCd0BEJbD7F34ltGdnSafrY8A3t` | 233959 | 2026-12-04 14:27:50 | 同名同大小两份中较新的一份 |
| 01-赛题与规则/早期赛题说明.pdf | 早期赛题说明.pdf | `17zP5QAVlYHa-XWlYQF1jLI8T4X6Kwu2E` | 461882 | 2026-12-04 14:29:42 | 同名同大小两份中较新的一份 |
| 01-赛题与规则/01_赛题与交付.md | 01_赛题与交付.md | `1CP3m4tcINjGLagUKFxZBUKSUsnF-BSav` | 2571 | （文件夹列表） | 已解压 docs |
| 01-赛题与规则/02_物品与数据用途.md | 02_物品与数据用途.md | `1v9TYLUV3I7ZqqwzKP6gSVkokRVy4di-q` | 2538 | （文件夹列表） | 已解压 docs |
| 01-赛题与规则/03_学习路径.md | 03_学习路径.md | `1NBW-_M9njZeMmR5HEqUq-PGgc1q1lmAY` | 3543 | （文件夹列表） | 已解压 docs |
| 01-赛题与规则/04_代码导读.md | 04_代码导读.md | `1TMGXUWwNGBfOdGU4YfXAlEMzvqR-ZOEx` | 2410 | （文件夹列表） | 已解压 docs |
| 01-赛题与规则/05_操作手册.md | 05_操作手册.md | `1v0B72pqSTxzuPCcvv95edqzZ07kSP5Wb` | 4165 | （文件夹列表） | 已解压 docs |
| 01-赛题与规则/06_AI协作.md | 06_AI协作.md | `1LOpY5Sozq3gnTFMFlAX3l80LoER9xh4l` | 3126 | （文件夹列表） | 已解压 docs |
| 01-赛题与规则/07_AutoDL复现.md | 07_AutoDL复现.md | `1B9oLUjOAcKypvruGYa6XLV9SN34icKbR` | 2502 | （文件夹列表） | 已解压 docs |
| 01-赛题与规则/09_赛事要求总览_20261110.md | 09_赛事要求总览_20261110.md | `1yzNqOgS6fhp8-DoNHAHtNQlI9EyamFTU` | 4640 | 2026-12-04 14:26:10 | 赛事要求 |

### 02-技术报告与作品自述

| 最终路径 | 云盘原名 | fileId | 大小 | 云盘修改时间（Asia/Shanghai） | 保留原因 |
|---|---|---|---:|---|---|
| 02-技术报告与作品自述/V15_技术报告.pdf | V15_技术报告.pdf | `1mbU7PZsrrskmNPVL8-D20fQPyNriItQR` | 1090523 | 2026-12-04 14:29:53 | 正式材料官方稿，校验通过 |
| 02-技术报告与作品自述/versions/V15_技术报告_1113562.pdf | V15_技术报告.pdf | `1brwvdla9rO13aOasT7t6-QpAz6ZoUynY` | 1113562 | 2026-12-04 14:29:51 | 同名不同大小 |
| 02-技术报告与作品自述/versions/V15_技术报告_1012479.pdf | V15_技术报告.pdf | `1Wedh5dLjCRRp4D17fH_tXEKrVoay6cN5` | 1012479 | 2026-12-04 14:29:51 | 同名不同大小 |
| 02-技术报告与作品自述/versions/V15_技术报告_299535_官网.pdf | V15_技术报告.pdf | `1ZFptBOw-yLVaz-JftSktKJ4K5A6MBNPb` | 299535 | 2026-12-04 14:29:51 | 「官网上传」较小版本，未丢弃 |
| 02-技术报告与作品自述/V15_技术报告_封面可编辑.docx | V15_技术报告_封面可编辑.docx | `1cGOvtSVHNVy1uP_RYI2G50kuVaSUtnte` | 51794 | 2026-12-04 14:29:51 | 可编辑封面 |
| 02-技术报告与作品自述/通用技术报告模板.docx | 通用技术报告模板.docx | `1zo3L8gAGjnV8yOehcCgkXtfze5VH0FYV` | 45717 | 2026-12-04 14:26:12 | 同名同大小保留一份 |
| 02-技术报告与作品自述/V15_作品自述.md | V15_作品自述.md | `1RYM5WJ5IK8a0Hi1O_rVF6KwzdovGk00D` | 1889 | 2026-12-04 14:29:53 | 正式材料官方稿，校验通过 |
| 02-技术报告与作品自述/versions/V15_作品自述_1139.md | V15_作品自述.md | `1GRwjjz8lttJ_p_rLvnzwh7yoctsOSCij` | 1139 | 2026-12-04 14:29:51 | 同名不同大小 |
| 02-技术报告与作品自述/versions/V15_作品自述_967.md | V15_作品自述.md | `1w7aDTX1frL_9Cq7u8ExxK7PWOoh1tedN` | 967 | 2026-12-04 14:29:51 | 来自 V15_正式提交材料 |
| 02-技术报告与作品自述/versions/V15_作品自述_943.md | V15_作品自述.md | `1JPrLLKRgaw3UB4doMUlWGyqrnRI6Vu3a` | 943 | 2026-12-04 14:29:51 | 同名不同大小 |
| 02-技术报告与作品自述/versions/V15_作品自述_772.md | V15_作品自述.md | `1zA4yKBHQGT0YkCikuKveXHyPTYUVoSC-` | 772 | 2026-12-04 14:29:51 | 同名不同大小 |
| 02-技术报告与作品自述/报告写作指导.md | 报告写作指导.md | `1ZwP46gFnVnwB-ResX6mT3GO0vx_sbaTG` | 2374 | 2026-12-04 14:29:42 | 同名同大小中较新的一份 |
| 02-技术报告与作品自述/答辩提纲.md | 答辩提纲.md | `1C_MJoHTcT_AbFJE4Q2bLLLMwVlPcnj6b` | 679 | （文件夹列表） | reports |
| 02-技术报告与作品自述/网页作品说明模板.md | 网页作品说明模板.md | `1EqpkcKaDERxahiYNbl8A8eAt6RlcmD7s` | 1205 | （文件夹列表） | reports |

### 03-实验与复验报告

| 最终路径 | 云盘原名 | fileId | 大小 | 云盘修改时间（Asia/Shanghai） | 保留原因 |
|---|---|---|---:|---|---|
| 03-实验与复验报告/观行知意_模型实验全报告_20261204.pdf | 观行知意_模型实验全报告_20261204.pdf | `1QgRo0qNA5LiwucJXs3DJp4DyRYbahmhu` | 4315101 | 2026-12-04 14:29:51 | 同名同大小两份中较新（桌面「历史参考」） |
| 03-实验与复验报告/观行知意_模型实验全报告_20261203.pdf | 观行知意_模型实验全报告_20261203.pdf | `1l2TYjRwnpUzN2__6cHc3nwayKYLMHjtK` | 4092108 | 2026-12-04 14:26:12 | 前一日全报告，大小不同故同时保留 |
| 03-实验与复验报告/观行知意_模型复验与得分报告_20261203.pdf | 观行知意_模型复验与得分报告_20261203.pdf | `1vi5Kt35DoBtqTAZgJYC5jKsm60ooWDQ-` | 419796 | 2026-12-04 14:26:12 | 复验与得分 |
| 03-实验与复验报告/观行知意最新结果_20261130.md | 观行知意最新结果_20261130.md | `1nbEWmWWnWSJkHOP0I94tGoCGV7grX5JN` | 2526 | 2026-12-04 14:29:45 | 桌面历史记录 |
| 03-实验与复验报告/20261126_A角色实验小结.md | 20261126_A角色实验小结.md | `1ZfmEdZqWjPC2DX-dJa8mf43it2YB3W9d` | 2863 | 2026-12-04 14:26:12 | 实验小结 |
| 03-实验与复验报告/双卡探索结果.md | 双卡探索结果.md | `1JM1A7Cj0_FHHRJcwvx8cQb139FPCUwJI` | 7332 | 2026-12-04 14:26:30 | 双卡结果 |
| 03-实验与复验报告/实验报告.md | 实验报告.md | `1rjzXH-b8PzRBFm4eHnJbPbrU6PJKM9xi` | 3821 | 2026-12-04 14:28:17 | 实验报告 |
| 03-实验与复验报告/结果统计与得分.md | 结果统计与得分.md | `1xsJxNldXtvB3xdF-WCNc9yYM-GYyrkBt` | 8891 | 2026-12-04 14:26:23 | 得分统计 |
| 03-实验与复验报告/sprint_report_7639_20261130.md | sprint_report_7639_20261130.md | `11JTc6r40NUQUOaST27E4_KyMMwvp2Xmm` | 2526 | 2026-12-04 14:26:11 | 冲刺报告 |
| 03-实验与复验报告/sprint_report_7532_20261130.md | sprint_report_7532_20261130.md | `1mvFl0USdtMLmxlGngyQuxongMFnLRxAG` | 5330 | 2026-12-04 14:26:11 | 冲刺报告 |
| 03-实验与复验报告/night_sprint_report_20261130.md | night_sprint_report_20261130.md | `1UPodnG0yeK8h8TjwxpG8uJKUOnKJTLbF` | 5870 | 2026-12-04 14:26:11 | 夜间冲刺 |
| 03-实验与复验报告/第四轮_实验结果.md | 实验结果.md | `1BUMB4abVI9Sql_wUS72ydC0ykKdrL2rD` | 3754 | （文件夹列表） | 第四轮模型文件夹，已改名以免与「实验报告.md」混淆 |
| 03-实验与复验报告/v15_training_queue.md | v15_training_queue.md | `1FQYdQ6_BDyR1rwTB3a1MmQNBJcCyM6r9` | 4363 | （文件夹列表） | 训练队列 |
| 03-实验与复验报告/v16_night_catalog.md | v16_night_catalog.md | `1ZXoW5igzKvdFOYh7fWfZnjuuzSXPiCV-` | 3763 | （文件夹列表） | V16 夜间目录 |
| 03-实验与复验报告/实验记录.csv | 实验记录.csv | `1LX88UyDx02yP0qRDJNVQbL58R_Ea238j` | 167 | （文件夹列表） | reports 表 |
| 03-实验与复验报告/RTX_4090_metrics.json | RTX_4090_metrics.json | `1RgdSoRpSG0ABGJFgay0oi0Cayn5oXmtV` | 654 | （文件夹列表） | 桌面复验记录 |
| 03-实验与复验报告/RTX_4090_三次计时.json | RTX_4090_三次计时.json | `1TRFJvyfCwi8oWOSVwFCoRvQG2hunKbD-` | 7353 | （文件夹列表） | 桌面复验记录 |
| 03-实验与复验报告/RTX_4090D_metrics.json | RTX_4090D_metrics.json | `1p5nBOTvWVxa5ELZnkOIpWUGNP_ySUUvl` | 653 | （文件夹列表） | 桌面复验记录 |
| 03-实验与复验报告/RTX_4090D_三次计时.json | RTX_4090D_三次计时.json | `1y-U8bgaojziWkgQYyh10CxchBnWuf15t` | 2737 | （文件夹列表） | 桌面复验记录 |
| 03-实验与复验报告/图表/裁剪对照.png | 裁剪对照.png | `1AUDBU8Ic49FJpUynm0vPs42lrjc6HDev` | 495058 | （文件夹列表） | 第四轮实验图 |
| 03-实验与复验报告/图表/confusion-matrix.png | confusion-matrix.png | `1clU-h5FWz86kJ9YWR5TtpvoCjDtB6QWu` | 52934 | （文件夹列表） | 第四轮实验图 |
| 03-实验与复验报告/图表/learning-curves.png | learning-curves.png | `1lqxIN5pYZyWCK19vekuNBI7JRrSor18_` | 151563 | （文件夹列表） | 第四轮实验图 |

### 04-工作日志与交接

| 最终路径 | 云盘原名 | fileId | 大小 | 云盘修改时间（Asia/Shanghai） | 保留原因 |
|---|---|---|---:|---|---|
| 04-工作日志与交接/itknow的观行知意碎碎念.md | itknow的观行知意碎碎念.md | `1Onbz22YofAElO0Itm8UZjCPpGhinHG9c` | 131531 | 2026-12-04 14:29:53 | 同名同大小较新一份；校验通过 |
| 04-工作日志与交接/观行知意_V1-V6完整工作日志_20261119.md | 观行知意_V1-V6完整工作日志_20261119.md | `1bsufdWO26c-GHCajnNMA5bEA2Zow3wmO` | 2581518 | 2026-12-04 14:26:12 | 早期完整日志 |
| 04-工作日志与交接/观行知意_V9冲刺Agent执行指令.md.docx | 观行知意_V9冲刺Agent执行指令.md.docx | `1W0jxPcAyvn2TUA95pbiJqZ-J0WJY0yRE` | 230897 | 2026-11-30 23:29:54 | Word 原件 |
| 04-工作日志与交接/观行知意_V9冲刺Agent执行指令_GoogleDoc.docx | 观行知意_V9冲刺Agent执行指令.md（Google 文档） | `1iJdPzII6QPvgLa-KgvjqFQCzORVY-HQHibDEyI4ncVo` | 230897 | 2026-11-30 22:57:13 | 导出为 docx；与上一份大小相同但 SHA256 不同，故两份都留 |
| 04-工作日志与交接/README_V15_项目交接_20261202.md | README_V15_项目交接_20261202.md | `1QhqE27Uhx72s_oqDtR2o1kL5DLclgolU` | 8347 | 2026-12-04 14:29:45 | V15 交接 |
| 04-工作日志与交接/gpt_optimization_handoff_20261127.md | gpt_optimization_handoff_20261127.md | `1CQODhFUyv87_IBsDkxPX64G5BnTao4ZF` | 6027 | 2026-12-04 14:26:11 | 交接 |
| 04-工作日志与交接/gpt_budget_sprint_20261127.md | gpt_budget_sprint_20261127.md | `15w4F0SwikQOvdPd-pjN9ywdwYrBt4Mdh` | 5096 | 2026-12-04 14:26:11 | 冲刺交接 |
| 04-工作日志与交接/v1_to_v8_handoff_20261130.md | v1_to_v8_handoff_20261130.md | `1y1m3jgB60SZ-hGSeUcQTN1dmj64niZUI` | 27717 | 2026-12-04 14:26:11 | V1–V8 交接 |
| 04-工作日志与交接/wujie_action_handoff_20261201.md | wujie_action_handoff_20261201.md | `1W5MphkTeBZmW6aycV4bP_qcaY8GI8e7w` | 11435 | 2026-12-04 14:29:45 | 交接计划目录 |
| 04-工作日志与交接/CODEX_V16_REMAINING_LOCAL_PLAN_20261203.md | CODEX_V16_REMAINING_LOCAL_PLAN_20261203.md | `1CpSTKBxw068v9SnTXuNCkX1Wl22L26V6` | 9539 | （文件夹列表） | 交接计划 |
| 04-工作日志与交接/CODEX_LOCAL_5070TI_HANDOFF.md | CODEX_LOCAL_5070TI_HANDOFF.md | `1M0aFEFOJyOgL1xRAxsJrFCZEXArpg04y` | 9051 | （文件夹列表） | 本机交接 |
| 04-工作日志与交接/V16_CLOUD_HANDOFF.md | V16_CLOUD_HANDOFF.md | `1Hen0-gHkXRPH0TNJLVEzGXzgRvbu43W9` | 6708 | （文件夹列表） | wujie-action-colab |
| 04-工作日志与交接/v10_handoff_20261201.md | v10_handoff_20261201.md | `1nPCqYS2bTv-kNSGQTyJl3H3reWem5_4l` | 7542 | （文件夹列表） | docs，仓库中没有 |
| 04-工作日志与交接/v12_colab_local_sprint_report_20261201.md | v12_colab_local_sprint_report_20261201.md | `1P-Iz2SEoKQJpkllfW5uwBwqfY74zUtqg` | 8044 | （文件夹列表） | docs，仓库中没有 |
| 04-工作日志与交接/research-meeting-notes.md | research-meeting-notes.md | `11eVU-sv4mKyU4_UrI9kcuMTcNBA0aW2s` | 10981 | 2026-11-30 00:12:41 | 研究会议笔记 |
| 04-工作日志与交接/grok-a-research-20261126.md | grok-a-research-20261126.md | `1xYKeAQY8-WQNX3F46aVDrsdVTuketUct` | 31990 | 2026-12-04 14:26:18 | 研究报告 |
| 04-工作日志与交接/打开先看.md | 打开先看.md | `1Ia9uLiPgSBL-9GpENRKHQYENJv0g1MVf` | 1093 | （文件夹列表） | 桌面最终成果导读 |
| 04-工作日志与交接/README_V15最终提交源码.md | README.md | `1mLzDfAqeLzhbyGmEPRjxhSzlHvG6vBYf` | 3014 | 2026-12-04 14:29:52 | V15 最终提交源码说明（已改名） |
| 04-工作日志与交接/README_已解压研发档案.md | README.md | `1trLaj2Y5O_1sAOBDXuj0-gNgf7b0h00M` | 4204 | 2026-12-04 14:26:10 | 已解压档案说明（同大小的另一副本已跳过） |
| 04-工作日志与交接/README_先看这里_最新模型20261027.md | README_先看这里.md | `1M4B_GpSRSRDLwyEHePrFyoDQPj_qIAiE` | 2508 | 2026-12-04 14:29:41 | 最新模型导读；与同目录 README.md 字节级相同，只留这一份 |
| 04-工作日志与交接/README_先看这里_第四轮20261027.md | README_先看这里.md | `1SLvp7Mc5datyTJaFlZkSx9OGBoFHjLL4` | 1380 | （文件夹列表） | 第四轮导读，大小不同 |

`04-工作日志与交接/v8方向笔记/10_V8领域适配.md` 至 `34_方向A跨人物Mixup.md` 共 25 个文件，全部来自已解压档案 `docs/`（fileId 见 `_inventory/folder_docs.json`）。仓库现有 `docs/` 只到 09，这些是 V8 方向 A 的后续笔记，全部保留。

### 05-提交说明与验收

| 最终路径 | 云盘原名 | fileId | 大小 | 云盘修改时间（Asia/Shanghai） | 保留原因 |
|---|---|---|---:|---|---|
| 05-提交说明与验收/08_提交包运行说明.md | 08_提交包运行说明.md | `1ISY_jS4aGg1ZbAArekZHlfdXTVnstlCq` | 1504 | 2026-12-04 14:29:42 | 同名同大小中较新的一份 |
| 05-提交说明与验收/验收记录.md | 验收记录.md | `1A3FVvjLvKYBmzkIRQT4kSYs3kUBO1i5X` | 4739 | 2026-12-04 14:29:45 | 同名同大小中较新的一份 |
| 05-提交说明与验收/delivery.json | delivery.json | `1RNqugeFuUP_T8HeDCWLJe0uk7e8wFuS5` | 1189 | 2026-12-04 14:27:52 | 交付元数据 |
| 05-提交说明与验收/README_submission.md | README.md | `1PtB8IwtmiNnfWP2VR7WWLIhQnrfWATvW` | 157 | （文件夹列表） | submission 目录说明 |
| 05-提交说明与验收/V15_submission_code.zip | V15_submission_code.zip | `1Yd6c6XoCuRRrWOMq3nM__wbGORfePUzM` | 175927 | 2026-12-04 14:11 左右（归档根） | 官方提交代码包，校验通过 |
| 05-提交说明与验收/versions/V15_submission_code_174332.zip | V15_submission_code.zip | `1vYj54Qn31q9S8YCo1gq0lRHMCjku7vnH` | 174332 | 2026-12-04 14:29:51 | 同名不同大小 |
| 05-提交说明与验收/versions/V15_submission_code_档案副本_214268.zip | V15_submission_code_档案副本.zip | `1jC_XxEkJzdQXyY6LF0MRTGY5PNlGkkIn` | 214268 | 2026-12-04 14:29:51 | 去权重档案副本，较大 |
| 05-提交说明与验收/versions/V15_submission_code_档案副本_174497.zip | V15_submission_code_档案副本.zip | `1cm9ejuIq3GEfNJDVl7AKU0zmb1m4n1JC` | 174497 | 2026-12-04 14:29:51 | 官网上传目录中的档案副本 |
| 05-提交说明与验收/versions/code_档案副本_175228.zip | code_档案副本.zip | `1pTXvBrz4ztZ6kLps65_coq6eX9okrbFv` | 175228 | （搜索第 3 页） | 不同大小的代码档案 |
| 05-提交说明与验收/versions/code_档案副本_最新模型_65810.zip | code_档案副本.zip | `1WpZRSNvNvfu5ywm-etG7ht0ALTwKpQvF` | 65810 | （文件夹列表） | 2026-10-27 最新模型包 |
| 05-提交说明与验收/versions/code_档案副本_第四轮_78333.zip | code_档案副本.zip | `1tPQ3wkMy2bi411q6pi6nPrs44dDZFq1K` | 78333 | （文件夹列表） | 2026-10-27 第四轮包 |
| 05-提交说明与验收/versions/code_29641.zip | code.zip | `1krTKOJ_vcO_LATIlxpNKEz9OT6X52YjN` | 29641 | 2026-12-04 14:28:29 | 较小代码包 |

### 06-历代归档

| 最终路径 | 云盘原名 | fileId | 大小 | 云盘修改时间（Asia/Shanghai） | 保留原因 |
|---|---|---|---:|---|---|
| 06-历代归档/观行知意_历代思路与实验记录_第1卷.zip | 观行知意_历代思路与实验记录_第1卷.zip | `1wBtORyqiurW2o5tBCzicEOi-SvnxocFI` | 75907407 | 2026-12-04 14:16:06 | 官方第 1 卷，未解压，校验通过 |
| 06-历代归档/观行知意_历代思路与实验记录_第2卷.zip | 观行知意_历代思路与实验记录_第2卷.zip | `1RUyvcR8U3mXB3VjyTu2HdC9-bR5V0cbu` | 76151780 | 2026-12-04 14:16:35 | 官方第 2 卷，未解压，校验通过 |
| 06-历代归档/V15_训练源码配置与复验记录.zip | V15_训练源码配置与复验记录.zip | `1OD8fmLjVIYmd6IK32CsqrIqLxej-GbTK` | 8903505 | （归档根，约 8.5 MiB） | 官方 V15 研究归档，校验通过 |
| 06-历代归档/归档校验_SHA256.txt | 归档校验_SHA256.txt | `1Uh8T3TohNfUjd_MLjxM5qOdf41XIpK2X` | 881 | 2026-12-04 14:16:09 | 官方校验清单 |
| 06-历代归档/归档索引.md | 归档索引.md | `1aRRfT-hSPlDkWuLn0iIfdB3qRhBStn_3` | 1253 | 2026-12-04 14:29:53 | 同名同大小中较新；校验通过 |
| 06-历代归档/历代第1卷_归档说明.md | 历代第1卷_归档说明.md | `1dA0gxOuGg8mCng4WK1Yv7X588Hsyw1Sg` | 37242 | 2026-12-04 14:27:49 | 第 1 卷说明 |
| 06-历代归档/历代第2卷_归档说明.md | 历代第2卷_归档说明.md | `1pL4mwO12ZQYA97rmJA7U1SwPwFHzPKf3` | 37242 | 2026-12-04 14:29:45 | **与第 1 卷说明字节级相同**（可能是打包时复用了同一份说明）。两个官方文件名都保留，内容重复一事记在这里 |
| 06-历代归档/历代第1卷_文件清单_SHA256.txt | 历代第1卷_文件清单_SHA256.txt | `1SZJWyRjcwDJb_tcf9M-U02iyGk2pru8h` | 1068940 | 2026-12-04 14:27:49 | 卷内文件清单 |
| 06-历代归档/历代第2卷_文件清单_SHA256.txt | 历代第2卷_文件清单_SHA256.txt | `1w2mw6qQPBiJLYzW20viu09SCf1xnVwBb` | 1224279 | （合并来源目录） | 第 2 卷清单（搜索首页未出现此 fileId） |
| 06-历代归档/V15研究归档_归档说明.md | V15研究归档_归档说明.md | `1EDxK4qJNTHM6Uz6yP-7-fGL-S9v6p_Ff` | 1040 | （合并来源） | V15 研究归档说明 |
| 06-历代归档/V15研究归档_文件清单_SHA256.txt | V15研究归档_文件清单_SHA256.txt | `1pwDkU8l1ds8JZPtBYlx9ZXla74gYCl62` | 52304 | 2026-12-04 14:29:51 | V15 研究归档清单 |
| 06-历代归档/合并完成.json | 合并完成.json | `1gxaWo9LdWhZL5libhFlq9nAT4SX2T770` | 471 | 2026-12-04 14:29:53 | 合并状态 |
| 06-历代归档/history-inventory.json | history-inventory.json | `1bnnloEwHDb-HLg_ewy0bCKG7kJdvxoqk` | 138335 | （搜索第 3 页） | 历史清单 |
| 06-历代归档/history-milestones.json | history-milestones.json | `1_WojvyMsb8N9LA9d5sFgUbzqcNvw7BZD` | 10328 | 2026-12-04 14:26:21 | 里程碑 |

### 07-脚本与工具

| 最终路径 | 云盘原名 | fileId | 大小 | 云盘修改时间（Asia/Shanghai） | 保留原因 |
|---|---|---|---:|---|---|
| 07-脚本与工具/desktop_watchdog.py | desktop_watchdog.py | `1xi6d8pUAkpqtUPdKDV2yMqPHWkGs9mHX` | 5245 | 2026-12-04 14:27:01 | 桌面监视脚本 |
| 07-脚本与工具/watchdog.log | watchdog.log | `1rF4aSrjxqR1EsPug8QtRFLK82fv_h7Za` | 410 | 2026-12-04 14:27:01 | 监视日志 |
| 07-脚本与工具/build_materials.py | build_materials.py | `1hKwEpaOl7IWrX5_M9r4YSc-hyVhkgZ2n` | 45728 | 2026-12-04 14:29:45 | 同名同大小中较新的一份 |
| 07-脚本与工具/观行知意_云端解压合并.ipynb | 观行知意_云端解压合并.ipynb | `1ngTkHLjvHwZ-WsK8dX4aT7kYTkpL61IK` | 10389 | 2026-12-04 14:43:05 | Colab 解压合并笔记本 |
| 07-脚本与工具/v8-a-followup-driver-20261126.py | v8-a-followup-driver-20261126.py | `121w2jgKiF39fTq58doa18nwK-IF3JHt8` | 18979 | 2026-12-04 14:26:30 | 实验驱动 |
| 07-脚本与工具/summarize_runs.py | summarize_runs.py | `1ppRvbNxcka6-TcGll2AyKi85Xxhtay0J` | 8743 | 2026-12-04 14:26:30 | 汇总脚本 |
| 07-脚本与工具/package_v15_cross_gpu.py | package_v15_cross_gpu.py | `19Jnjw-77JGM74zpb2Akvyd55lsxRqOVu` | 8504 | 2026-12-04 14:29:48 | 打包脚本 |
| 07-脚本与工具/finalize_ablation_v4.py | finalize_ablation_v4.py | `1QFrxh_UXNPsNfauEjSrIATmnBuEK_o-B` | 19299 | 2026-12-04 14:27:48 | 同名同大小中较新的一份 |
| 07-脚本与工具/v15_colab_auto.ipynb | v15_colab_auto.ipynb | `1VSqWuuh18MgSjudkqBDniWQy4tpqdXM8` | 13240 | （wujie-action-colab） | V15 Colab |
| 07-脚本与工具/v16_colab_l4_1.ipynb | v16_colab_l4_1.ipynb | `1HM2kZvTavIrHv6e7pnacoVzf6BRhgMX4` | 5714 | （同上） | V16 Colab |
| 07-脚本与工具/v16_colab_l4_2.ipynb | v16_colab_l4_2.ipynb | `1uuUGRUXrId7qMaC3RNgRSxGaukXLVIxk` | 1486 | （同上） | V16 Colab |
| 07-脚本与工具/V16_Colab_L4_Safe_Night.ipynb | V16_Colab_L4_Safe_Night.ipynb | `11Grwydz0bmtF2B_INqnfMUD5Ngtp8-Tp` | 18874 | （同上） | V16 夜间 Colab |

### 08-数据与配置

| 最终路径 | 云盘原名 | fileId | 大小 | 云盘修改时间（Asia/Shanghai） | 保留原因 |
|---|---|---|---:|---|---|
| 08-数据与配置/oracle.json | oracle.json | `1iTDEnq9hKOOhR_Z2X2uDsjnIIN9hN-0E` | 55723 | 2026-12-04 14:26:55 | 配置/评分参考 |
| 08-数据与配置/sources.json | sources.json | `1ETqiMzZvazbd2YlEJoQnQYAchIhREyHa` | 534 | 2026-12-04 14:29:42 | 同名同大小三份中较新的一份 |
| 08-数据与配置/desktop-package-20261027.json | desktop-package-20261027.json | `1jnDz8xvu4xKnVzG4QjdyiCLAnBbq1I_z` | 346 | 2026-12-04 14:26:17 | 桌面包元数据 |
| 08-数据与配置/v15_training_queue.json | v15_training_queue.json | `1E1PiqLJZJ22z5ZhCPx06wEQcenjXksTg` | 8715 | （文件夹列表） | 训练队列 |
| 08-数据与配置/SHA256SUMS_最新模型20261027.json | SHA256SUMS.json | `1U0KmN7syPQe9F0nqKvYjQ7EVkyDwbby-` | 37191 | 2026-12-04 14:29:41 | 最新模型校验和 |
| 08-数据与配置/SHA256SUMS_第四轮20261027.json | SHA256SUMS.json | `1kFqSkRV_h6qGcnGFrQmXpFt40Jx-J1S7` | 552360 | （文件夹列表） | 第四轮校验和，大小不同 |
| 08-数据与配置/_inspect_out.txt | _inspect_out.txt | `1-S2xlMaYSJ4NE3m9O1Fe-9nwCicm4pcq` | 13240 | 2026-12-04 14:26:12 | 检查输出 |
| 08-数据与配置/validation_19021_V15正式材料.csv | validation.csv | `1EI7wiv2H6Mr0adawulem7lRJ8mRcIzQW` | 19021 | （V15 正式材料） | 官方验证 CSV，校验通过 |
| 08-数据与配置/versions/validation_19020_官网.csv | validation.csv | `1dGat3tmfLGpfHzbkFc_JzFXq23523X7_` | 19020 | 2026-12-04 14:29:51 | 官网上传，大小差 1 字节 |
| 08-数据与配置/versions/validation_19018_最新模型.csv | validation.csv | `1jVgeAPQq8GVjBmiaXhMZVM6M__8r5GBw` | 19018 | （最新模型文件夹） | 更早的 validation |

### 09-参考资料

| 最终路径 | 云盘原名 | fileId | 大小 | 云盘修改时间（Asia/Shanghai） | 保留原因 |
|---|---|---|---:|---|---|
| 09-参考资料/CUHK-X_论文与公开方案清单.txt | CUHK-X 论文与公开方案清单.txt | `1ZjDfi8mA76OF7sRJTp3wnRI8kAtmPVa2` | 8432 | （参考资料文件夹） | 归档说明提到的论文项目清单 |
| 09-参考资料/多模态方向科研入门与十周学习复现全指南.pdf | 多模态方向科研入门与十周学习复现全指南.pdf | `1Zo_CgbA33Fswz-gU6mWIlr4CaL48PJZf` | 4565394 | 2026-11-30 18:07:30 | 父目录为「科研论文——组」，搜索命中，作为相关参考保留 |
| 09-参考资料/无人集群多模态识别研究_李枧峰.docx | 无人集群多模态识别研究_李枧峰.docx | `1__icFhiDXUsSxGgr7Osf0EHHwAcSEheV` | 600480 | 2026-11-30 18:25:16 | 相关论文材料 |
| 09-参考资料/目标识别与定位第一阶段研究计划.docx | 目标识别与定位第一阶段研究计划.docx | `1QVBH-TYs06tJ7ZZyqRKuH7eOv0aHi9fj` | 38148 | 2026-11-23 00:19:02 | 相关计划材料 |

### 10-云端同步包

| 最终路径 | 云盘原名 | fileId | 大小 | 云盘修改时间（Asia/Shanghai） | 保留原因 |
|---|---|---|---:|---|---|
| 10-云端同步包/v15_sync.tar.gz | v15_sync.tar.gz | `1W4ZGi1ukYcxWMqphDPWpb6qb9A90QGo7` | 7391098 | （wujie-action-colab） | 较小的 Colab 同步包 |
| 10-云端同步包/v16_sync.tar.gz | v16_sync.tar.gz | `1e90bRPBshUROPtY-CXET82Q9H3rBJnhe` | 1867746 | （同上） | 较小同步包 |
| 10-云端同步包/v13_sync_full.tar.gz | v13_sync_full.tar.gz | `19Cx36EEZWkSm0pOMp5n4Atkpj6FAWPpt` | 622417 | （同上） | 较小同步包 |
| 10-云端同步包/v13_sync.tar.gz | v13_sync.tar.gz | `1pNWUpuxwb8KWMGcZZzNXbUpjpZdxAhPj` | 589763 | （同上） | 较小同步包 |

完整 SHA256 见 `_inventory/kept_files.tsv`。

---

## 跳过的重复副本

同名且同大小（或下载后校验和相同）只留一份。

| 原名 | 跳过的 fileId | 大小 | 原因 |
|---|---|---:|---|
| scoring-rules.pdf | `1Qm-xnZ3psdBffWUSwgVyzNLf2syqv3Yn` | 233959 | 同名同大小，较早（14:27:50.092） |
| 早期赛题说明.pdf | `1-ughg2SNdFSgmqRYtd-RVaTvCGQ707Jl` | 461882 | 同名同大小，较早 |
| 观行知意_模型实验全报告_20261204.pdf | `1hiB70rwoTInrbh3zSkjqlE6-eX_UVpmV` | 4315101 | 同名同大小，较早（reports 目录） |
| itknow的观行知意碎碎念.md | `1LP2rlP_nbukyr1K4SQ2tARpkzRlSCqkM` | 131531 | 同名同大小，较早（归档根） |
| V15_技术报告.pdf | `1bQod_CDZzTzXwB1xmqpm78_BaJyW7yTI` | 1090523 | 与官方稿同大小，较早 |
| V15_作品自述.md | `1RaOYJr_Wk9qleCTETFQyN45jcDSysPOU` | 1889 | 与官方稿同大小，较早（归档根） |
| build_materials.py | `1KCuwudZQ9CrQ4BqVs1I2fc_3H4NkVgER` | 45728 | 同名同大小，较早 |
| sources.json | `1HMHysfUH1CWJVjcaTf7puqXgoUEQJeg2` | 534 | 同名同大小 |
| sources.json | `1-nNkfslNgn12C8wWWI-DN7rriXoVaHWI` | 534 | 同名同大小 |
| 验收记录.md | `12NqfCTLI12jHWTw2eh-U0xzUEY5o1fht` | 4739 | 同名同大小，较早 |
| 报告写作指导.md | `10mDwZ1bbp3Ia1LriCbKPUCsPHRsY2MGw` | 2374 | 同名同大小，较早 |
| 08_提交包运行说明.md | `1bBlMi5W2iGczcBtj6-7VjwO9d1MdTrBa` | 1504 | 同名同大小，较早 |
| README.md（4204 字节） | `17TJQ-QP954PqqcmdR8a5t9adPDjfwEru` | 4204 | 与已保留的已解压档案 README 同名同大小 |
| 归档索引.md | `1Yh4d9srRpPOYIjIV7_ce3mIIktTRMZCu` | 1253 | 同名同大小，较早 |
| 通用技术报告模板.docx | `15tU-xqrnLc51siZuk_ffY2VAO_vJG372` | 45717 | 同名同大小 |
| V15_submission_code.zip | `15Uj2HydPiEthKuRsDuuP7hBtfxLftlPA` | 175927 | 与官方包同名同大小 |
| finalize_ablation_v4.py | `1TfLB-OoGj-GeEenf4u9XjyEPxw9lXvCL` | 19299 | 同名同大小，较早 |
| validation.csv | `18pfBH4kURvfGC7HJB6X2rXBMqtYoeEOC` | 19021 | 与正式材料 CSV 同名同大小（归档根） |
| validation.csv | `1jDBEBZlENFb08KYNtI3GJfZlP56eHBCI` | 19018 | 与最新模型 CSV 同名同大小（第四轮） |
| README.md（最新模型，2508 字节） | `1c3VE-LVSZVQb1C5s9E-twO4z-g4nLA34` | 2508 | 下载后与 `README_先看这里.md` **校验和相同**，已从整理树中删除，只留「先看这里」那份 |

`历代第1卷_归档说明.md` 与 `历代第2卷_归档说明.md` 校验和相同，但官方文件名不同，两份都留在树里，并在上表注明。

---

## 未下载（必须记录）

### 体积过大、不适合进 git / 附件

这些在上级目录 `wujie-action-colab` 中。归档索引写明：原始比赛数据、大型权重、运行环境、缓存与整包同步副本「未在本轮搬运」。

| 名称 | fileId | 大小 | 链接 |
|---|---|---:|---|
| wujie_code_weights.tar | `1-V-rJgfFPU82R1zqZ48WsAbamefAS12m` | 2,010,869,760（约 1.87 GiB） | https://drive.google.com/file/d/1-V-rJgfFPU82R1zqZ48WsAbamefAS12m/view |
| wujie_raw_data.tar | `1eOhC6WPdVqlXrdTOPhxf8eys_lROiphp` | 5,081,661,440（约 4.73 GiB） | https://drive.google.com/file/d/1eOhC6WPdVqlXrdTOPhxf8eys_lROiphp/view |

### 全文误伤，判定为无关

| 名称 | fileId | 大小 | 原因 |
|---|---|---:|---|
| 【五星】线性代数的几何意义.PDF | `1dL3-fuYFxros4f7-eD5ju846EXdUIthY`（另有同大小副本 `16FllufI3wLuJ-TH4ToRoZzkvUXggVuS9`） | 3719154 | 父目录是「讲座」，不是观行知意项目材料 |

### 未展开下载的目录（避免与官方 ZIP 重复）

- `已解压_观行知意研发档案` 下的 baseline / competition / optimized / runs / submission（68 个实验子目录）/ V15_最终提交源码 / weights 等。内容应由两卷 ZIP + V15 训练复验 ZIP 覆盖；提交源码另有独立 ZIP。
- `wujie-action-colab` 下的 `v12_runs`、`v13_runs`、`v14_runs`、三个 `v15_runs`、`v16_runs`。索引称这些是「上一级项目目录」的 Colab 运行归档，未纳入官方「本轮搬运」。
- 空的「论文——观行知意」文件夹。

---

## 后续云端代理应附加的盒子路径

按附件限制拆分（单文件 ≤ 25 MB，单次调用 ≤ 46 MB）：

**不要附加（超过限制，已在盒子上，也可用云盘链接）：**

- `/workspace/wujie-guanxingzhiyi/06-历代归档/观行知意_历代思路与实验记录_第1卷.zip`（72.4 MB）
- `/workspace/wujie-guanxingzhiyi/06-历代归档/观行知意_历代思路与实验记录_第2卷.zip`（72.6 MB）

**可以按批附加的路径（均远小于 25 MB，注意同批合计不要超过 46 MB）：**

1. `/workspace/wujie-guanxingzhiyi/MANIFEST.md`
2. `/workspace/wujie-guanxingzhiyi/01-赛题与规则/`（整目录，约 0.7 MB）
3. `/workspace/wujie-guanxingzhiyi/02-技术报告与作品自述/`（含 versions，约 3.6 MB）
4. `/workspace/wujie-guanxingzhiyi/03-实验与复验报告/` 建议拆成两批：两份全报告 PDF（4.1 + 3.9 MB）单独一批；其余报告、JSON、图表一批
5. `/workspace/wujie-guanxingzhiyi/04-工作日志与交接/`（V1–V6 日志约 2.5 MB，整目录约 3.4 MB，可一批）
6. `/workspace/wujie-guanxingzhiyi/05-提交说明与验收/`（约 1.1 MB）
7. `/workspace/wujie-guanxingzhiyi/06-历代归档/` **去掉两卷大 ZIP 后**剩余文件（V15 训练复验 ZIP 8.5 MB + 两份 1.0/1.2 MB 清单等，建议：V15 ZIP 单独一批，清单与说明再一批）
8. `/workspace/wujie-guanxingzhiyi/07-脚本与工具/`（约 0.2 MB）
9. `/workspace/wujie-guanxingzhiyi/08-数据与配置/`（第四轮 SHA256SUMS 约 0.5 MB，整目录约 0.7 MB）
10. `/workspace/wujie-guanxingzhiyi/09-参考资料/`（入门指南 PDF 4.4 MB + 论文 docx，可一批）
11. `/workspace/wujie-guanxingzhiyi/10-云端同步包/`：`v15_sync.tar.gz`（7.0 MB）单独；其余三个合计约 3 MB 一批

若云端代理能直接读盒子路径而不走附件，则可指向整个 `/workspace/wujie-guanxingzhiyi/`（不含 `_inventory/` 亦可），并按上面的 Git 前缀写入 `观行知意实验记录/提交与归档/`，同时用 Git LFS 或「仅提交校验文件 + 云盘链接」处理两卷 76 MB ZIP。
