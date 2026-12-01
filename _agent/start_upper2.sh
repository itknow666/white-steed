#!/usr/bin/env bash
# 再加两个「只用上半身视角」的单视角模型（seed 43/44），
# 目的：凑够 2 个上半身成员，验证「2 全身 + 2 上半身」是否比 4 个全身更互补。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
for s in 43 44; do
  n=v12-upper-s$s
  [ -d runs/$n ] && { echo "skip $n"; continue; }
  nohup $V baseline/training/train_videomae_aug.py \
    --cache cache/v224u --output runs/$n \
    --initial /root/autodl-tmp/work/weights/videomae2_s.pth \
    --architecture videomae2_s --frames 16 --epochs 25 --batch 8 --lr 1e-4 \
    --layer-decay 0.8 --drop-path 0.1 --mixup-alpha 0.2 --mixup-prob 0.5 \
    --erase-prob 0.1 --min-epochs 12 --patience 6 --smoothing 0.05 --class-power 0.25 \
    --seed $s > logs/$n.log 2>&1 &
  echo "launched $n pid=$!"
  sleep 15
done
sleep 10
echo "=== 进程 ==="
pgrep -af 'train_(videomae_aug|dual)\.py' | sed 's/.*runs\///' | cut -c1-40
echo "=== GPU ==="; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
