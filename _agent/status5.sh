#!/usr/bin/env bash
set -u
P=/root/autodl-tmp/work/开发源码
V=/root/autodl-tmp/work/venv/bin/python
echo "=== $(date +%H:%M) ==="
echo "--- panel ---"; tail -4 $P/logs/panel-v7.log
echo "--- queue2 ---"; tail -3 $P/logs/queue2.log
echo "--- dual ---"
for n in v11-dual-s42 v11-dual-hb43; do
  [ -f $P/runs/$n/history.jsonl ] && { printf "%-14s " $n; tail -1 $P/runs/$n/history.jsonl | $V -c "import sys,json;d=json.loads(sys.stdin.read());print('ep%d acc=%.2f best=%.2f'%(d['epoch'],d['accuracy'],d['best_accuracy']))"; }
done
echo "--- 224 批 ---"
for n in v10-seed44 v10-jit45 v10-ld65-46; do
  [ -f $P/runs/$n/history.jsonl ] && { printf "%-14s " $n; tail -1 $P/runs/$n/history.jsonl | $V -c "import sys,json;d=json.loads(sys.stdin.read());print('ep%d acc=%.2f best=%.2f'%(d['epoch'],d['accuracy'],d['best_accuracy']))"; }
done
ls $P/runs/*/summary.json 2>/dev/null | xargs -n1 dirname 2>/dev/null | xargs -n1 basename 2>/dev/null
echo "--- gpu ---"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
echo "--- disk ---"; df -h /root/autodl-tmp | tail -1
