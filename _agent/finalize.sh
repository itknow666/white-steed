#!/usr/bin/env bash
# 收尾：停掉训练，空载测一次真实延迟，并把 v4 包的关键信息落盘。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
pkill -f 'train_dual.py' || true
pkill -f 'train_videomae_aug.py' || true
sleep 5
echo "=== 剩余训练进程 ==="
pgrep -af 'train_(videomae_aug|dual)\.py' | cut -c1-80 || echo "(已全部停止)"
sleep 8
echo "=== 空载延迟测试（20 段）==="
cd /root/autodl-tmp/work
$V verify_deliverable.py --package /root/autodl-tmp/work/pkg_v4 --limit 20 --json-out /root/autodl-tmp/work/pkg_v4/latency.json 2>&1 | grep -E 'accuracy|latency|parameters'
echo "=== GPU ==="
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
