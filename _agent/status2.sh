#!/usr/bin/env bash
set -u
P=/root/autodl-tmp/work/开发源码
echo "=== panel 日志 ==="
tail -8 $P/logs/panel-v7.log
echo "=== panel 文件 ==="
ls -la $P/panel 2>/dev/null
echo "=== dual progress.json ==="
for n in v11-dual-s42 v11-dual-hb43; do
  echo "--- $n"; cat $P/runs/$n/progress.json 2>/dev/null; echo; ls -la $P/runs/$n 2>/dev/null | head
done
echo "=== 所有训练进程数 ==="
pgrep -fc 'train_(videomae_aug|dual)\.py' || true
echo "=== GPU ==="
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
