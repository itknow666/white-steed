#!/usr/bin/env bash
# 关机时点已过但实例仍在线、GPU 空闲：起一条最划算的实验。
# 若马上被关机，它只会留下一个没有 summary.json 的目录，下次由 run_all_next.sh 自愈清掉。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
mkdir -p logs
if [ -d runs/v11-dual-40ep ] && [ ! -f runs/v11-dual-40ep/summary.json ]; then
  echo "[late] 清理上次残留的 v11-dual-40ep"; rm -rf runs/v11-dual-40ep
fi
if [ -d runs/v11-dual-40ep ]; then echo "[late] 已存在，跳过"; exit 0; fi
nohup $V baseline/training/train_dual.py \
  --cache cache/v224 --cache-upper cache/v224u \
  --initial /root/autodl-tmp/work/weights/videomae2_s.pth \
  --output runs/v11-dual-40ep --seed 43 \
  --epochs 40 --batch 8 --lr 1e-4 --layer-decay 0.8 --drop-path 0.1 \
  --mixup-alpha 0.2 --erase-prob 0.1 --min-epochs 25 --patience 8 \
  --smoothing 0.05 --class-power 0.25 > logs/dual40-train.log 2>&1 &
echo "[late] launched v11-dual-40ep pid=$!"
sleep 25
tail -3 logs/dual40-train.log
date '+%H:%M:%S'
