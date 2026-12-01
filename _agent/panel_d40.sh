#!/usr/bin/env bash
# 关机前最后一个测量：把 40 轮双视角模型放到原始图像管线上评一次，让 E36 与其它数字可比。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
nohup $V /root/autodl-tmp/work/eval_panel2.py \
  --models d40=$P/runs/v11-dual-40ep/best_ema.pt:224:dual:16 \
  --out panel --device cuda > logs/panel-d40.log 2>&1 &
echo "panel d40 pid=$!"
sleep 30
tail -3 logs/panel-d40.log
date '+%H:%M'
