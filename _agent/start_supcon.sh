#!/usr/bin/env bash
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
if [ -d runs/p1-supcon ]; then echo "已存在"; else
  nohup $V baseline/training/train_contrastive.py \
    --cache cache/v224 --initial /root/autodl-tmp/work/weights/videomae2_s.pth \
    --output runs/p1-supcon --epochs 25 --supcon-weight 0.1 --p-classes 4 --k-samples 4 \
    > logs/p1-supcon.log 2>&1 &
  echo "launched p1-supcon pid=$!"
fi
sleep 20
echo "=== 三路状态 ==="
for n in v11-dual-40ep p1-ce p1-supcon; do
  printf '%-16s ' "$n"
  if [ -f "runs/$n/history.jsonl" ]; then tail -1 "runs/$n/history.jsonl"; 
  elif [ -f "runs/$n/progress.json" ]; then $V -c "import json;d=json.load(open('runs/$n/progress.json'));print('ep%d batch %d/%d'%(d['epoch'],d['batch'],d['batches']))";
  else echo '(启动中)'; fi
done
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
date '+%H:%M'
