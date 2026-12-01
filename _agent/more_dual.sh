#!/usr/bin/env bash
# GPU 有空闲：补第三个双视角 seed 和一个 192 全身 seed。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1

if [ ! -d runs/v11-dual-s44 ]; then
  nohup $V baseline/training/train_dual.py \
    --cache cache/v224 --cache-upper cache/v224u \
    --initial /root/autodl-tmp/work/weights/videomae2_s.pth \
    --output runs/v11-dual-s44 --seed 44 \
    --epochs 25 --batch 8 --lr 1e-4 --layer-decay 0.8 --drop-path 0.1 \
    --mixup-alpha 0.2 --erase-prob 0.1 --min-epochs 12 --patience 6 \
    --smoothing 0.05 --class-power 0.25 > logs/v11-dual-s44.log 2>&1 &
  echo "launched v11-dual-s44 pid=$!"
fi
sleep 15
if [ ! -d runs/v192-seed45 ]; then
  nohup $V baseline/training/train_videomae_aug.py \
    --cache cache/v192 --output runs/v192-seed45 \
    --initial /root/autodl-tmp/work/weights/videomae2_s.pth \
    --architecture videomae2_s --frames 16 --epochs 25 --batch 8 --lr 1e-4 \
    --layer-decay 0.8 --drop-path 0.1 --mixup-alpha 0.2 --mixup-prob 0.5 \
    --erase-prob 0.1 --min-epochs 12 --patience 6 --smoothing 0.05 --class-power 0.25 \
    --seed 45 > logs/v192-seed45.log 2>&1 &
  echo "launched v192-seed45 pid=$!"
fi
sleep 20
pgrep -af 'train_(videomae_aug|dual)\.py' | sed 's/.*runs\///' | cut -c1-30
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
