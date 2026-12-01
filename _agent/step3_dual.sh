#!/usr/bin/env bash
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
mkdir -p logs
COMMON="--cache cache/v224 --cache-upper cache/v224u --initial /root/autodl-tmp/work/weights/videomae2_s.pth \
  --epochs 25 --batch 8 --lr 1e-4 --layer-decay 0.8 --drop-path 0.1 --mixup-alpha 0.2 \
  --erase-prob 0.1 --min-epochs 12 --patience 6 --smoothing 0.05 --class-power 0.25"
for spec in "v11-dual-s42|--seed 42" "v11-dual-hb43|--seed 43 --hand-boost 3.0"; do
  name=${spec%%|*}; args=${spec#*|}
  nohup $V baseline/training/train_dual.py $COMMON $args --output runs/$name > logs/$name.log 2>&1 &
  echo "launched $name pid=$!"
  sleep 25
done
sleep 40
echo "=== GPU ==="
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
for n in v11-dual-s42 v11-dual-hb43; do
  echo "--- $n"; tail -5 logs/$n.log
done
