#!/usr/bin/env bash
set -u
P=/root/autodl-tmp/work/开发源码
pkill -f 'train_dual.py.*hb43' || true
sleep 2
echo "=== 还剩的 dual 进程 ==="
pgrep -af train_dual.py | cut -c1-120 || echo "(无)"
echo "=== panel-224 ==="
tail -3 $P/logs/panel-224.log
echo "=== 224 批 ==="
ls $P/runs/v10-*/summary.json 2>/dev/null
echo "=== GPU ==="
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
