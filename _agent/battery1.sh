#!/usr/bin/env bash
# 释放磁盘 + 同步最新训练脚本 + 启动 4 个并行 seed/正则化多样性模型（v9-base224 配方）
set -u
V=/root/autodl-tmp/work/venv/bin/python
W=/root/autodl-tmp/work
P=$W/开发源码
INIT=$W/weights/videomae2_s.pth
CACHE=$P/cache/v224

echo "=== 1) 释放磁盘 ==="
# v224_m5（5 通道运动差分）已证明更差（68.88% vs 71.46%），缓存不再需要
rm -rf "$P/cache/v224_m5"
rm -f "$W/s5-artifacts.tgz"
df -h /root/autodl-tmp | tail -1

echo "=== 2) 环境检查 ==="
$V -c "import torch;print('torch',torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0))"
$V -c "import ultralytics,timm,av,cv2;print('deps ok')"

echo "=== 3) 启动 ==="
mkdir -p $P/logs
cd $P
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

start () {  # name, extra args...
  local name=$1; shift
  local out=$P/runs/$name
  if [ -d "$out" ]; then echo "SKIP $name (exists)"; return; fi
  nohup $V baseline/training/train_videomae_aug.py \
      --cache "$CACHE" --output "$out" --initial "$INIT" \
      --architecture videomae2_s --frames 16 \
      --epochs 25 --batch 8 --lr 1e-4 --layer-decay 0.8 --drop-path 0.1 \
      --mixup-alpha 0.2 --mixup-prob 0.5 --erase-prob 0.1 \
      --min-epochs 12 --patience 6 --smoothing 0.05 --class-power 0.25 \
      "$@" > "logs/$name.log" 2>&1 &
  echo "launched $name pid=$!"
  sleep 20
}

start v10-seed43 --seed 43
start v10-seed44 --seed 44
start v10-jit45  --seed 45 --temporal-jitter --mixup-alpha 0.4 --erase-prob 0.2
start v10-ld65-46 --seed 46 --layer-decay 0.65 --drop-path 0.15

echo "=== 4) 20s 后状态 ==="
sleep 15
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
for n in v10-seed43 v10-seed44 v10-jit45 v10-ld65-46; do
  echo "--- $n"; tail -3 $P/logs/$n.log 2>/dev/null
done
