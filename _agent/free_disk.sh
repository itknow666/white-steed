#!/usr/bin/env bash
# 为下次 P3 腾空间：删掉各 run 的 last_ema.pt（每份 ~85 MB，只用于断点续训，
# 这些 run 都已结束、不会续训；best_ema.pt 全部保留）。
set -u
P=/root/autodl-tmp/work/开发源码
echo "=== 清理前 ==="; df -h /root/autodl-tmp | tail -1
n=0
for f in $P/runs/*/last_ema.pt; do
  [ -f "$f" ] || continue
  rm -f "$f"; n=$((n+1))
done
for f in $P/runs/*/resume.pt; do
  [ -f "$f" ] || continue
  rm -f "$f"; n=$((n+1))
done
echo "删除了 $n 个续训文件"
echo "=== 清理后 ==="; df -h /root/autodl-tmp | tail -1
echo "=== best_ema.pt 仍在（每个模型的核心权重）==="
ls $P/runs/*/best_ema.pt 2>/dev/null | wc -l
date '+%H:%M'
