#!/usr/bin/env bash
# 关机前最后一次 GPU：从最强的双视角模型 d43 做 6 轮短程微调（E20 验证过的配方）。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
cp -f /tmp/train_dual.py $P/baseline/training/train_dual.py
$V -c "import ast;ast.parse(open('$P/baseline/training/train_dual.py',encoding='utf-8').read());print('syntax ok')"
if [ -d runs/v11-dual-ft ]; then echo "exists"; exit 0; fi
nohup $V baseline/training/train_dual.py \
  --cache cache/v224 --cache-upper cache/v224u \
  --initial $P/runs/v11-dual-s43/best_ema.pt --init-full \
  --output runs/v11-dual-ft --seed 43 \
  --epochs 6 --batch 8 --lr 1e-5 --layer-decay 0.8 --drop-path 0.1 \
  --mixup-alpha 0.2 --erase-prob 0.1 --min-epochs 99 --patience 99 \
  --smoothing 0.05 --class-power 0.25 > logs/v11-dual-ft.log 2>&1 &
echo "launched v11-dual-ft pid=$!"
sleep 40
tail -3 logs/v11-dual-ft.log
date '+%H:%M'
