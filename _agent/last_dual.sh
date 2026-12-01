#!/usr/bin/env bash
# 关机前最后一段 GPU：再训一个双视角 seed45（GPU 现在空着，独占会快很多）。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
if [ -d runs/v11-dual-s45 ]; then echo "exists"; exit 0; fi
nohup $V baseline/training/train_dual.py \
  --cache cache/v224 --cache-upper cache/v224u \
  --initial /root/autodl-tmp/work/weights/videomae2_s.pth \
  --output runs/v11-dual-s45 --seed 45 \
  --epochs 25 --batch 8 --lr 1e-4 --layer-decay 0.8 --drop-path 0.1 \
  --mixup-alpha 0.2 --erase-prob 0.1 --min-epochs 12 --patience 6 \
  --smoothing 0.05 --class-power 0.25 > logs/v11-dual-s45.log 2>&1 &
echo "launched v11-dual-s45 pid=$!"
sleep 30
tail -2 logs/v11-dual-s45.log
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
date '+%H:%M'
