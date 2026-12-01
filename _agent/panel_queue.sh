#!/usr/bin/env bash
# 面板评估流水线：等 v7 三个跑完 → 评估 224 那批 → 等 192 两个跑完 → 评估 192 两个。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
S=/root/autodl-tmp/work/seeds
E=/root/autodl-tmp/work/eval_panel.py
cd $P
mkdir -p panel logs

echo "[pq] $(date +%H:%M) 等 v7 面板写完"
while [ ! -f panel/v7s44.npz ]; do sleep 10; done

echo "[pq] $(date +%H:%M) 评估 224 候选"
$V $E --models \
  v9base=$P/runs/v9-base224/best_ema.pt:224 \
  v10s43=$P/runs/v10-seed43/best_ema.pt:224 \
  v10s44=$P/runs/v10-seed44/best_ema.pt:224 \
  v10jit45=$P/runs/v10-jit45/best_ema.pt:224 \
  v10ld65=$P/runs/v10-ld65-46/best_ema.pt:224 \
  --out panel --device cuda > logs/panel-224.log 2>&1
echo "[pq] $(date +%H:%M) 224 完成"

echo "[pq] $(date +%H:%M) 等 v192-seed45/46 训练完成"
while [ ! -f runs/v192-seed45/summary.json ] || [ ! -f runs/v192-seed46/summary.json ]; do sleep 20; done
$V $E --models \
  v192s45=$P/runs/v192-seed45/best_ema.pt:192 \
  v192s46=$P/runs/v192-seed46/best_ema.pt:192 \
  --out panel --device cuda > logs/panel-192.log 2>&1
echo "[pq] $(date +%H:%M) 192 完成"
echo "[pq] $(date +%H:%M) 全部面板结束"
$V /root/autodl-tmp/work/select_ensemble.py panel > logs/select.log 2>&1
cat logs/select.log
