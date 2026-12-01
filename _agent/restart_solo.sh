#!/usr/bin/env bash
# 诊断出两个新训练器都缺 torch.set_num_threads(4)，三个进程互相抢 CPU 导致单轮慢 3~5 倍。
# 重启策略：先只跑最值钱的 dual40，跑完再跑 P1 两臂（精度与并发无关，分开跑不影响对照）。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1

echo "=== 停掉三路 ==="
pkill -f 'train_dual.py' || true
pkill -f 'train_contrastive.py' || true
sleep 5
pgrep -af 'train_(dual|contrastive)' | cut -c1-60 || echo "(已全部停止)"

echo "=== 同步修好的训练器 ==="
cp -f /tmp/train_dual.py $P/baseline/training/train_dual.py
cp -f /tmp/train_contrastive.py $P/baseline/training/train_contrastive.py
grep -n 'set_num_threads' $P/baseline/training/train_dual.py $P/baseline/training/train_contrastive.py

echo "=== 清理未完成的 run ==="
for d in v11-dual-40ep p1-supcon p1-ce; do
  if [ -d "runs/$d" ] && [ ! -f "runs/$d/summary.json" ]; then echo "  rm -rf runs/$d"; rm -rf "runs/$d"; fi
done

echo "=== 先单独跑 dual40 ==="
nohup $V baseline/training/train_dual.py \
  --cache cache/v224 --cache-upper cache/v224u \
  --initial /root/autodl-tmp/work/weights/videomae2_s.pth \
  --output runs/v11-dual-40ep --seed 43 \
  --epochs 40 --batch 8 --lr 1e-4 --layer-decay 0.8 --drop-path 0.1 \
  --mixup-alpha 0.2 --erase-prob 0.1 --min-epochs 25 --patience 8 \
  --smoothing 0.05 --class-power 0.25 > logs/dual40-train.log 2>&1 &
echo "  launched pid=$!"
sleep 90
$V -c "import json;d=json.load(open('runs/v11-dual-40ep/progress.json'));print('  progress: epoch %d batch %d/%d elapsed %ds -> %.2f s/batch'%(d['epoch'],d['batch'],d['batches'],d['elapsed_sec'],d['elapsed_sec']/max(1,d['batch'])))" 2>&1
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
date '+%H:%M'
