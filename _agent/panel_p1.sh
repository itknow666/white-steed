#!/usr/bin/env bash
# 把 P1 两臂也放到原始图像管线上评一次，避免记录里混用「缓存级」和「原始图像」两套数字。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
$V /root/autodl-tmp/work/eval_panel2.py --models \
  p1ce=$P/runs/p1-ce/best_ema.pt:224:global:16 \
  p1supcon=$P/runs/p1-supcon/best_ema.pt:224:global:16 \
  --out panel --device cuda 2>&1 | tail -6
date '+%H:%M'
