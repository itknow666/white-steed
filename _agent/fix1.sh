#!/usr/bin/env bash
set -u
Y="/root/autodl-tmp/work/开发源码/运行代码/yolo11n.pt"
pkill -f eval_panel.py
sleep 1
echo "=== 面板进程 ==="
pgrep -af eval_panel.py || echo "(已停止)"
echo "=== yolo 文件 ==="
ls -la "$Y"
sha256sum "$Y" 2>/dev/null
echo "=== 其他副本 ==="
find /root/autodl-tmp -maxdepth 3 -name 'yolo11n.pt' -size +1M 2>/dev/null
echo "=== 训练进程数 ==="
pgrep -fc 'train_(videomae_aug|dual)\.py' || true
