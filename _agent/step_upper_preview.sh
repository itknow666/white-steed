#!/usr/bin/env bash
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cp -f /tmp/make_upper_cache.py $P/make_upper_cache.py
echo "=== cpu/mem ==="
nproc; free -g | head -2
echo "=== preview ==="
cd $P && $V make_upper_cache.py --preview 6 --out-preview /root/autodl-tmp/work/preview 2>&1 | tail -5
echo "=== battery progress ==="
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
for n in v10-seed43 v10-seed44 v10-jit45 v10-ld65-46; do
  printf "%-12s " $n
  grep -o '"epoch": [0-9]*' $P/runs/$n/progress.json 2>/dev/null | tail -1
  tail -1 $P/runs/$n/history.jsonl 2>/dev/null | $V -c "import sys,json;d=json.loads(sys.stdin.read());print('  ep%d acc=%.2f'%(d['epoch'],d['accuracy']))" 2>/dev/null
done
