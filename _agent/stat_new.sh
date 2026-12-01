#!/usr/bin/env bash
set -u
P=/root/autodl-tmp/work/开发源码
V=/root/autodl-tmp/work/venv/bin/python
echo "=== $(date '+%H:%M:%S') ==="
for n in v11-dual-40ep p1-supcon p1-ce; do
  printf '%-16s ' "$n"
  if [ -f "$P/runs/$n/history.jsonl" ]; then
    tail -1 "$P/runs/$n/history.jsonl"
  elif [ -f "$P/runs/$n/progress.json" ]; then
    $V -c "import json;d=json.load(open('$P/runs/$n/progress.json'));print('epoch %d batch %d/%d  elapsed %ds'%(d['epoch'],d['batch'],d['batches'],d['elapsed_sec']))"
  else
    echo "(启动中)"
  fi
done
echo "--- 进程 ---"
pgrep -fc 'train_(video|contrastive)' || true
echo "--- GPU ---"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
