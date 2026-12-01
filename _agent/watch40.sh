#!/usr/bin/env bash
set -u
P=/root/autodl-tmp/work/开发源码
V=/root/autodl-tmp/work/venv/bin/python
echo "=== $(date '+%H:%M:%S') ==="
echo "--- 进程 ---"
pgrep -af 'train_dual.py' | cut -c1-70 || echo "(无)"
echo "--- GPU ---"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
echo "--- 训练日志 ---"
tail -3 $P/logs/dual40-train.log
echo "--- history ---"
[ -f $P/runs/v11-dual-40ep/history.jsonl ] && tail -2 $P/runs/v11-dual-40ep/history.jsonl || echo "(还没到第一个 epoch)"
