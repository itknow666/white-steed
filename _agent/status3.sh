#!/usr/bin/env bash
set -u
P=/root/autodl-tmp/work/开发源码
echo "=== 时间 ==="; date +%H:%M
echo "=== panel 日志 ==="; tail -6 $P/logs/panel-v7.log
echo "=== queue 日志 ==="; tail -5 $P/logs/queue.log
echo "=== 各 run 最新一轮 ==="
V=/root/autodl-tmp/work/venv/bin/python
for n in v10-seed43 v10-seed44 v10-jit45 v10-ld65-46 v11-dual-s42 v11-dual-hb43 v10-seed47 v10-seed48; do
  if [ -f $P/runs/$n/history.jsonl ]; then
    printf "%-14s " $n
    tail -1 $P/runs/$n/history.jsonl | $V -c "import sys,json;d=json.loads(sys.stdin.read());print('ep%d acc=%.2f best=%.2f'%(d['epoch'],d['accuracy'],d['best_accuracy']))"
  fi
done
echo "=== 完成标记 ==="
ls $P/runs/*/summary.json 2>/dev/null
echo "=== GPU ==="; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
