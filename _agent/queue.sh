#!/usr/bin/env bash
# 守候：等第一批 4 个 224 seed 跑完，再补 2 个 seed（47/48），保持 GPU 不空转。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
COMMON="--cache cache/v224 --initial /root/autodl-tmp/work/weights/videomae2_s.pth \
  --architecture videomae2_s --frames 16 --epochs 25 --batch 8 --lr 1e-4 --layer-decay 0.8 \
  --drop-path 0.1 --mixup-alpha 0.2 --mixup-prob 0.5 --erase-prob 0.1 --min-epochs 12 \
  --patience 6 --smoothing 0.05 --class-power 0.25"

wait_batch () {  # $1 = glob of run names to wait for
  while pgrep -f "train_videomae_aug.py.*$1" > /dev/null; do sleep 20; done
}

echo "[queue] $(date +%H:%M) 等待 v10-seed* 与 v10-jit* 结束"
while pgrep -f 'train_videomae_aug.py' > /dev/null; do sleep 20; done
echo "[queue] $(date +%H:%M) 第一批结束，启动 47/48"
for s in 47 48; do
  if [ -d "runs/v10-seed$s" ]; then echo "skip $s"; continue; fi
  nohup $V baseline/training/train_videomae_aug.py $COMMON --seed $s --output runs/v10-seed$s \
      > logs/v10-seed$s.log 2>&1 &
  echo "[queue] launched v10-seed$s pid=$!"
  sleep 30
done
echo "[queue] $(date +%H:%M) 完成"
