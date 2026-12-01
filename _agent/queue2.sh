#!/usr/bin/env bash
# 等第一批 224 单视角训练全部结束，再在 192 缓存上补两个 v7 同族 seed（45/46）。
# 目的：凑齐「v7 配方 4 个 seed」这套最干净、无挑选偏差的集成候选。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
COMMON="--cache cache/v192 --initial /root/autodl-tmp/work/weights/videomae2_s.pth \
  --architecture videomae2_s --frames 16 --epochs 25 --batch 8 --lr 1e-4 --layer-decay 0.8 \
  --drop-path 0.1 --mixup-alpha 0.2 --mixup-prob 0.5 --erase-prob 0.1 --min-epochs 12 \
  --patience 6 --smoothing 0.05 --class-power 0.25"

echo "[q2] $(date +%H:%M) 等待 cache/v192 建好"
while [ ! -f cache/v192/manifest.json ]; do sleep 10; done
echo "[q2] $(date +%H:%M) 192 缓存就绪，等待 224 那批结束"
while pgrep -f 'train_videomae_aug.py' > /dev/null; do sleep 15; done
for s in 45 46; do
  if [ -d "runs/v192-seed$s" ]; then echo "[q2] skip $s"; continue; fi
  nohup $V baseline/training/train_videomae_aug.py $COMMON --seed $s --output runs/v192-seed$s \
      > logs/v192-seed$s.log 2>&1 &
  echo "[q2] launched v192-seed$s pid=$!"
  sleep 20
done
echo "[q2] $(date +%H:%M) 完成"
