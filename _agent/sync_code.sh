#!/usr/bin/env bash
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
S=/root/autodl-tmp/work/运行代码
cp -f /tmp/videomae_dual.py $S/videomae_dual.py
echo "=== 语法检查 ==="
$V -c "import ast;ast.parse(open('$S/inference.py',encoding='utf-8').read());ast.parse(open('$S/videomae_dual.py',encoding='utf-8').read());print('ok')"
echo "=== 双视角模型进度 ==="
for n in v11-dual-s42 v11-dual-s43 v12-upper; do
  [ -f $P/runs/$n/history.jsonl ] && { printf "%-14s " $n; tail -1 $P/runs/$n/history.jsonl | $V -c "import sys,json;d=json.loads(sys.stdin.read());print('ep%d acc=%.2f best=%.2f sec=%.0f'%(d['epoch'],d['accuracy'],d['best_accuracy'],d['train_sec']))"; }
done
echo "=== GPU ==="; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
echo "=== 时间 ==="; date +%H:%M
