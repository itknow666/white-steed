#!/usr/bin/env bash
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
Y=$P/运行代码/yolo11n.pt
echo "=== 恢复后的 yolo ==="
ls -la "$Y"; sha256sum "$Y"
if [ ! -s "$Y" ] || [ "$(stat -c%s "$Y")" -lt 5000000 ]; then echo "YOLO 权重不完整，中止"; exit 1; fi
echo "=== 启动双视角/单视角候选的原始图像面板评估 ==="
cd $P
nohup $V /root/autodl-tmp/work/eval_panel.py \
  --models v7s42=/root/autodl-tmp/work/seeds/seed-42/best_ema.pt:192 \
           v7s43=/root/autodl-tmp/work/seeds/seed-43/best_ema.pt:192 \
           v7s44=/root/autodl-tmp/work/seeds/seed-44/best_ema.pt:192 \
  --out panel --device cuda > logs/panel-v7.log 2>&1 &
echo "panel pid=$!"
echo "=== 启动守候队列（v10 第一批结束后补 47/48） ==="
nohup setsid bash /root/autodl-tmp/work/queue.sh > logs/queue.log 2>&1 &
echo "queue pid=$!"
sleep 30
echo "=== panel 日志 ==="
tail -3 logs/panel-v7.log
echo "=== queue 日志 ==="
tail -3 logs/queue.log
