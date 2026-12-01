#!/usr/bin/env bash
set -u
W=/root/autodl-tmp/work
V=$W/venv/bin/python
cd $W/pkg_v4
sha256sum model.pt config.json inference.py videomae_dual.py yolo11n.pt > SHA256SUMS.txt
cat SHA256SUMS.txt
$V -c "
import json
c=json.load(open('config.json',encoding='utf-8'))
v=json.load(open('verify.json',encoding='utf-8'))
print('components=%d weights=%s crop_fallback=%s' % (len(c['components']), [x['weight'] for x in c['components']], c.get('crop_fallback')))
print('verify acc=%.2f f1=%.2f %d/%d params=%d' % (v['accuracy'], v['macro_f1'], v['correct'], v['total'], v['parameters']))
"
echo "--- 进程 ---"
pgrep -af 'train_|verify_deliverable|eval_panel' | cut -c1-60 || echo "(无)"
echo "--- GPU ---"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo "--- 磁盘 ---"; df -h /root/autodl-tmp | tail -1
date '+%H:%M'
