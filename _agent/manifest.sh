#!/usr/bin/env bash
set -u
P=/root/autodl-tmp/work
echo "=== 时间 ==="; date '+%Y-%m-%d %H:%M'
echo "=== v4 包校验和 ==="
cd $P/pkg_v4 && sha256sum model.pt config.json inference.py videomae_dual.py yolo11n.pt | tee $P/pkg_v4/SHA256SUMS.txt
echo "=== 最终训练产物 ==="
for d in v11-dual-s42 v11-dual-s43 v11-dual-s44 v12-upper v9-base224 v10-seed44 v192-seed45; do
  f=$P/开发源码/runs/$d/summary.json
  [ -f "$f" ] && { printf "%-14s " $d; /root/autodl-tmp/work/venv/bin/python -c "import json;d=json.load(open('$f'));print('acc=%.2f f1=%.2f ep=%d'%(d['accuracy'],d['macro_f1'],d['best_epoch']))"; }
done
echo "=== 磁盘 ==="
df -h /root/autodl-tmp | tail -1
echo "=== 包大小 ==="
du -sh $P/pkg_v4
