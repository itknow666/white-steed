#!/usr/bin/env bash
# 双视角模型是目前唯一明显强于单视角的路线（ep12 就到 72.75），把算力集中给它。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1

pkill -f 'queue2.sh' || true
pkill -f 'eval_192.sh' || true
pkill -f 'train_videomae_aug.py.*v12-upper-s43' || true
pkill -f 'train_videomae_aug.py.*v12-upper-s44' || true
sleep 2
echo "=== 干掉 192 队列与多余上半身模型后 ==="
pgrep -af 'train_(videomae_aug|dual)\.py' | sed 's/.*runs\///' | cut -c1-40

if [ ! -d runs/v11-dual-s43 ]; then
  nohup $V baseline/training/train_dual.py \
    --cache cache/v224 --cache-upper cache/v224u \
    --initial /root/autodl-tmp/work/weights/videomae2_s.pth \
    --output runs/v11-dual-s43 --seed 43 \
    --epochs 25 --batch 8 --lr 1e-4 --layer-decay 0.8 --drop-path 0.1 \
    --mixup-alpha 0.2 --erase-prob 0.1 --min-epochs 12 --patience 6 \
    --smoothing 0.05 --class-power 0.25 > logs/v11-dual-s43.log 2>&1 &
  echo "launched v11-dual-s43 pid=$!"
fi
sleep 20
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
tail -2 logs/v11-dual-s43.log 2>/dev/null
