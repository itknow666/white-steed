#!/usr/bin/env bash
set -u
P=/root/autodl-tmp/work
echo "=== $(date '+%H:%M') 收尾状态 ==="
echo "--- 训练/评估进程 ---"
pgrep -af 'train_(videomae_aug|dual)\.py|eval_panel|verify_deliverable' | cut -c1-90 || echo "(全部结束)"
echo "--- GPU ---"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
echo "--- pkg_v4 ---"
ls -la $P/pkg_v4 | head -20
echo "--- 磁盘 ---"
df -h /root/autodl-tmp | tail -1
echo "--- 关键结果 ---"
/root/autodl-tmp/work/venv/bin/python - <<'EOF'
import json
v=json.load(open('/root/autodl-tmp/work/pkg_v4/verify.json'))
s=json.load(open('/root/autodl-tmp/work/pkg_v4/significance.json'))
print('v4 accuracy=%.2f macroF1=%.2f correct=%d/%d params=%d'%(v['accuracy'],v['macro_f1'],v['correct'],v['total'],v['parameters']))
print('vs v3: delta=+%.2f McNemar %d/%d p=%.3f CI=[%.2f,%.2f]'%(s['delta'],s['b01'],s['b10'],s['p'],s['ci95'][0],s['ci95'][1]))
EOF
