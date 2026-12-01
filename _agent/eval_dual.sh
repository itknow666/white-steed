#!/usr/bin/env bash
# 等第二个双视角模型跑完（或最多等 25 分钟），然后统一评估三个新视角模型。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
for i in $(seq 1 75); do
  [ -f runs/v11-dual-s43/summary.json ] && break
  sleep 20
done
echo "[ed] $(date +%H:%M) 开始评估（dual-s43 有 summary: $([ -f runs/v11-dual-s43/summary.json ] && echo yes || echo no)）"
$V /root/autodl-tmp/work/eval_panel2.py --models \
  d42=$P/runs/v11-dual-s42/best_ema.pt:224:dual \
  d43=$P/runs/v11-dual-s43/best_ema.pt:224:dual \
  upper42=$P/runs/v12-upper/best_ema.pt:224:upper \
  --out panel --device cuda > logs/panel-dual.log 2>&1
echo "[ed] $(date +%H:%M) 完成"
tail -6 logs/panel-dual.log
