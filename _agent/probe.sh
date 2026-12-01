#!/usr/bin/env bash
set -u
V=/root/autodl-tmp/work/venv/bin/python
W=/root/autodl-tmp/work
echo "=== data ==="
du -sh $W/开发源码/data/raw/* 2>/dev/null
find $W/开发源码/data/raw -maxdepth 2 -type d | head -20
echo "=== cache ==="
for d in $W/开发源码/cache/*; do echo "-- $d"; ls -la "$d" | head -6; done
echo "=== runs ==="
ls -la $W/开发源码/runs/v9-base224 2>/dev/null | head
ls -la $W/开发源码/runs/v9-m5 2>/dev/null | head
echo "=== venv torch ==="
$V -c "import sys,torch;print(sys.version.split()[0], torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))" 2>&1 | tail -3
$V -m pip list 2>/dev/null | grep -iE 'torch|timm|numpy|opencv|^av |einops|tqdm|ultralytics|scipy|scikit|pandas'
echo "=== disk ==="
df -h /root/autodl-tmp | tail -1
echo "=== run_s7.sh ==="
cat $W/开发源码/run_s7.sh
