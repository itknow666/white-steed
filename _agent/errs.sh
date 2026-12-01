#!/usr/bin/env bash
set -u
P=/root/autodl-tmp/work/开发源码
echo "=== v11-dual-s42.log (tail 30) ==="
tail -30 $P/logs/v11-dual-s42.log
echo "=== v11-dual-hb43.log (tail 30) ==="
tail -30 $P/logs/v11-dual-hb43.log
echo "=== v10-seed43.log (tail 15) ==="
tail -15 $P/logs/v10-seed43.log
echo "=== v10-ld65-46.log (tail 15) ==="
tail -15 $P/logs/v10-ld65-46.log
echo "=== dmesg oom ==="
dmesg 2>/dev/null | tail -5
echo "=== nvidia-smi procs ==="
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
echo "=== ls cache ==="
ls -la $P/cache/v128 $P/cache/v224 $P/cache/v224u
