#!/usr/bin/env bash
# 只用上半身视角训练一个单视角模型：既是消融（上半身单独够不够），
# 也是一个与全身视角错误模式最不相关的集成成员候选。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
if [ -d runs/v12-upper ]; then echo "exists"; exit 0; fi
nohup $V baseline/training/train_videomae_aug.py \
  --cache cache/v224u --output runs/v12-upper \
  --initial /root/autodl-tmp/work/weights/videomae2_s.pth \
  --architecture videomae2_s --frames 16 --epochs 25 --batch 8 --lr 1e-4 \
  --layer-decay 0.8 --drop-path 0.1 --mixup-alpha 0.2 --mixup-prob 0.5 \
  --erase-prob 0.1 --min-epochs 12 --patience 6 --smoothing 0.05 --class-power 0.25 \
  --seed 42 > logs/v12-upper.log 2>&1 &
echo "launched v12-upper pid=$!"
sleep 25
tail -3 logs/v12-upper.log
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
