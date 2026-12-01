#!/usr/bin/env bash
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
echo "=== GPU ==="
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
echo "=== 运行中的训练进程 ==="
ps -eo pid,etime,cmd | grep -E 'train_(videomae_aug|dual)\.py' | grep -v grep | sed 's/--/\n  --/g' | head -40
echo "=== 进度 ==="
for n in v10-seed43 v10-seed44 v10-jit45 v10-ld65-46 v11-dual-s42 v11-dual-hb43; do
  printf "%-14s " $n
  if [ -f runs/$n/history.jsonl ]; then
    tail -1 runs/$n/history.jsonl | $V -c "import sys,json;d=json.loads(sys.stdin.read());print('ep%d acc=%.2f best=%.2f sec=%.0f'%(d['epoch'],d['accuracy'],d['best_accuracy'],d.get('train_sec',0)))"
  else
    tail -3 logs/$n.log 2>/dev/null | tr '\n' ' '; echo
  fi
done
echo "=== 磁盘 ==="
df -h /root/autodl-tmp | tail -1
du -sh cache/* 2>/dev/null
