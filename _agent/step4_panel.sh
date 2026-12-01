#!/usr/bin/env bash
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
S=/root/autodl-tmp/work/seeds
cd $P
mkdir -p panel logs
nohup $V /root/autodl-tmp/work/eval_panel.py \
  --models v7s42=$S/seed-42/best_ema.pt:192 v7s43=$S/seed-43/best_ema.pt:192 v7s44=$S/seed-44/best_ema.pt:192 \
  --out panel --device cuda > logs/panel-v7.log 2>&1 &
echo "panel-v7 pid=$!"
sleep 20
tail -5 logs/panel-v7.log
