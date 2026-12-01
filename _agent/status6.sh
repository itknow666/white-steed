#!/usr/bin/env bash
set -u
P=/root/autodl-tmp/work/开发源码
V=/root/autodl-tmp/work/venv/bin/python
echo "=== $(date +%H:%M) ==="
echo "--- panel-dual 日志 ---"
tail -8 $P/logs/panel-dual.log
echo "--- 文件 ---"
ls $P/panel
echo "--- 训练进度 ---"
for n in v11-dual-s43 v11-dual-s44 v192-seed45; do
  printf "%-14s " $n
  if [ -f $P/runs/$n/summary.json ]; then
    $V -c "import json;d=json.load(open('$P/runs/$n/summary.json'));print('DONE acc=%.2f f1=%.2f ep=%d'%(d['accuracy'],d['macro_f1'],d['best_epoch']))"
  else
    tail -1 $P/runs/$n/history.jsonl 2>/dev/null | $V -c "import sys,json;d=json.loads(sys.stdin.read());print('ep%d acc=%.2f best=%.2f'%(d['epoch'],d['accuracy'],d['best_accuracy']))" 2>/dev/null || echo "(starting)"
  fi
done
echo "--- GPU ---"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
