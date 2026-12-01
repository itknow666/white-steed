#!/usr/bin/env bash
set -u
P=/root/autodl-tmp/work/开发源码
V=/root/autodl-tmp/work/venv/bin/python
echo "=== 时间 ==="; date +%H:%M
echo "=== panel 产物 ==="; ls -la $P/panel
echo "=== panel 日志 ==="; tail -8 $P/logs/panel-v7.log
echo "=== queue ==="; tail -5 $P/logs/queue.log
echo "=== summaries ==="
for f in $P/runs/v10-*/summary.json $P/runs/v11-*/summary.json; do
  [ -f "$f" ] || continue
  printf "%-18s " "$(basename $(dirname $f))"
  $V -c "import json,sys;d=json.load(open('$f'));print('acc=%.2f f1=%.2f ep=%d'%(d['accuracy'],d['macro_f1'],d['best_epoch']))"
done
echo "=== 还在跑 ==="
pgrep -af 'train_(videomae_aug|dual)\.py' | sed 's/.*runs\///' | cut -c1-40
echo "=== GPU ==="; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
