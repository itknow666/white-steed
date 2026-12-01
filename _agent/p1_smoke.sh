#!/usr/bin/env bash
# P1 冒烟测试：只跑 2 个 batch，验证 P-K 采样、SupCon、EMA、评估链路都能跑通。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
cp -f /tmp/train_contrastive.py $P/baseline/training/train_contrastive.py
$V -c "import ast;ast.parse(open('$P/baseline/training/train_contrastive.py',encoding='utf-8').read());print('syntax ok')"
rm -rf runs/p1-smoke
$V baseline/training/train_contrastive.py \
  --cache cache/v224 --initial /root/autodl-tmp/work/weights/videomae2_s.pth \
  --output runs/p1-smoke --epochs 1 --min-epochs 99 --patience 99 --max-batches 2 \
  --supcon-weight 0.1 2>&1 | tail -12
echo "--- smoke 产物 ---"
ls runs/p1-smoke 2>/dev/null
date '+%H:%M'
