#!/usr/bin/env bash
set -u
W=/root/autodl-tmp/work
P=$W/开发源码
echo "=== $(date '+%H:%M') 清理 ==="
df -h /root/autodl-tmp | tail -1
# 失败的试验包与烟测目录：只是占空间
for d in $W/pkg_v5 $W/pkg_v6 $P/runs/p1-smoke $P/runs/v11-dual-hb43; do
  if [ -e "$d" ]; then echo "  rm -rf $d"; rm -rf "$d"; fi
done
echo "--- 无 summary.json 的残留 run（下次自愈会清）---"
for d in $P/runs/*/; do
  [ -f "$d/summary.json" ] || echo "  $(basename $d)"
done
echo "=== 清理后 ==="
df -h /root/autodl-tmp | tail -1
echo "--- 有 summary 的 run（可复用的实验产物）---"
ls $P/runs/*/summary.json 2>/dev/null | xargs -n1 dirname | xargs -n1 basename | tr '\n' ' '
echo
nvidia-smi --query-gpu=memory.used --format=csv,noheader
