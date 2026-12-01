#!/usr/bin/env bash
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
echo "[r1] $(date +%H:%M) 等 224 面板写完"
for i in $(seq 1 120); do
  [ -f panel/v10ld65.npz ] && break
  sleep 10
done
echo "[r1] $(date +%H:%M) 面板文件："
ls panel
echo "[r1] 选择集成"
$V /root/autodl-tmp/work/select_ensemble.py panel 2>&1 | tail -40
