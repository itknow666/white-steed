#!/usr/bin/env bash
set -u
W=/root/autodl-tmp/work
cat > $W/pkg_v4/negative-v6.json <<'JSON'
{
  "试验": "从最强双视角 d43 完整权重做 6 轮 lr=1e-5 短程微调（E20 对单视角有效的配方）",
  "结果": "微调后单模型仍 74.25%（best 在第 1 轮），整包端到端 74.25%（346/466），比不微调的 75.54% 低 1.29 点",
  "结论": "E20 的微调增益不能迁移到双视角：d43 已在该配方下收敛，再训只会把决策边界推歪。v6 不采纳，保留 v4"
}
JSON
echo "--- pkg_v4 完整性 ---"
cd $W/pkg_v4 && sha256sum -c SHA256SUMS.txt 2>&1 | tail -5
/root/autodl-tmp/work/venv/bin/python -c "
import json
v=json.load(open('$W/pkg_v4/verify.json',encoding='utf-8'))
print('verify acc=%.2f f1=%.2f %d/%d'%(v['accuracy'],v['macro_f1'],v['correct'],v['total']))"
echo "--- 进程 ---"; pgrep -af 'train_|verify_' | cut -c1-50 || echo "(无)"
echo "--- GPU ---"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
date '+%H:%M'
