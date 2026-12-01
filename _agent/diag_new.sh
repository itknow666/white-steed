#!/usr/bin/env bash
set -u
P=/root/autodl-tmp/work/开发源码
echo "=== $(date '+%H:%M') 内存 ==="
free -g | head -2
echo "=== 进程 ==="
pgrep -af 'train_(video|contrastive)' | cut -c1-110
echo "=== p1-supcon 日志 ==="
tail -12 $P/logs/p1-supcon.log
echo "=== p1-ce 日志 ==="
tail -12 $P/logs/p1-ce.log
echo "=== dual40 日志 ==="
tail -4 $P/logs/dual40-train.log
