#!/usr/bin/env bash
# 等所有候选训练到「够用的检查点」后统一评估：192 两个 + 上半身三个 + 双视角一个。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
mkdir -p logs
echo "[e2] $(date +%H:%M) 等 v192-seed45/46 训练完成"
for i in $(seq 1 180); do
  [ -f runs/v192-seed45/summary.json ] && [ -f runs/v192-seed46/summary.json ] && break
  sleep 20
done
echo "[e2] $(date +%H:%M) 192 就绪：$(ls runs/v192-seed45/best_ema.pt runs/v192-seed46/best_ema.pt 2>/dev/null | wc -l) 个权重"
$V /root/autodl-tmp/work/eval_panel2.py --models \
  v192s45=$P/runs/v192-seed45/best_ema.pt:192:global \
  v192s46=$P/runs/v192-seed46/best_ema.pt:192:global \
  --out panel --device cuda > logs/panel-192b.log 2>&1
echo "[e2] $(date +%H:%M) 192 面板完成"; tail -3 logs/panel-192b.log
