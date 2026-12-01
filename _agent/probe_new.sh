#!/usr/bin/env bash
set -u
W=/root/autodl-tmp/work
echo "=== 时间 ==="; date '+%Y-%m-%d %H:%M'
echo "=== GPU ==="; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "=== 磁盘 ==="; df -h /root/autodl-tmp | tail -1
echo "=== work 目录 ==="
if [ -d "$W" ]; then
  ls -la $W | head -20
  echo "--- 关键产物 ---"
  for p in "$W/pkg_v4/model.pt" "$W/开发源码/cache/v224/manifest.json" \
           "$W/开发源码/cache/v224u/manifest.json" "$W/开发源码/runs/training-manifest.json" \
           "$W/seeds/seed-42/best_ema.pt" "$W/开发源码/runs/v11-dual-s43/best_ema.pt" \
           "$W/venv/bin/python"; do
    if [ -e "$p" ]; then echo "  OK   $p"; else echo "  MISS $p"; fi
  done
  echo "--- runs ---"; ls $W/开发源码/runs 2>/dev/null | tr '\n' ' '
else
  echo "!! work 目录不存在（数据盘为空，需要冷启动）"
  ls -la /root/autodl-tmp 2>/dev/null | head
fi
