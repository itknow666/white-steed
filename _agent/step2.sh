#!/usr/bin/env bash
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cp -f /tmp/train_dual.py $P/baseline/training/train_dual.py
cp -f /tmp/make_upper_cache.py $P/make_upper_cache.py
echo "=== 启动上半身缓存构建（后台） ==="
cd $P
rm -rf cache/v224u
nohup $V make_upper_cache.py --output cache/v224u --size 224 --frames 16 --workers 48 \
    > logs/upper-cache.log 2>&1 &
echo "cache build pid=$!"
sleep 45
echo "--- cache log ---"
tail -4 logs/upper-cache.log
echo "=== 当前 GPU ==="
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
echo "=== 四个 seed 进度 ==="
for n in v10-seed43 v10-seed44 v10-jit45 v10-ld65-46; do
  printf "%-12s " $n
  tail -1 runs/$n/history.jsonl 2>/dev/null | $V -c "import sys,json;d=json.loads(sys.stdin.read());print('ep%d acc=%.2f best=%.2f'%(d['epoch'],d['accuracy'],d['best_accuracy']))" 2>/dev/null || echo "(no history yet)"
done
echo "=== train_dual.py 语法检查 ==="
$V -c "import ast,sys;ast.parse(open('$P/baseline/training/train_dual.py',encoding='utf-8').read());print('ok')"
