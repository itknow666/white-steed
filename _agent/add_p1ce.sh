#!/usr/bin/env bash
# dual40 单独跑已确认提速 4.7 倍（84s/epoch）。再并一个 P1 对照臂，GPU 还有富余。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
if [ -d runs/p1-ce ]; then echo "p1-ce 已存在，跳过"; else
  nohup $V baseline/training/train_contrastive.py \
    --cache cache/v224 --initial /root/autodl-tmp/work/weights/videomae2_s.pth \
    --output runs/p1-ce --epochs 25 --supcon-weight 0 --p-classes 4 --k-samples 4 \
    > logs/p1-ce.log 2>&1 &
  echo "launched p1-ce pid=$!"
fi
sleep 60
echo "=== dual40 ==="
$V -c "import json;d=json.load(open('runs/v11-dual-40ep/progress.json'));print('  ep%d batch %d/%d %.2f s/batch'%(d['epoch'],d['batch'],d['batches'],d['elapsed_sec']/max(1,d['batch'])))" 2>&1
tail -2 runs/v11-dual-40ep/history.jsonl 2>/dev/null
echo "=== p1-ce ==="
tail -2 logs/p1-ce.log
echo "=== GPU ==="
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
date '+%H:%M'
