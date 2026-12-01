#!/usr/bin/env bash
# 收尾：GPU 已空载，测一次 v4 的真实延迟，并记录 v5 的否证结果。
set -u
V=/root/autodl-tmp/work/venv/bin/python
W=/root/autodl-tmp/work
pgrep -f 'train_dual.py|train_videomae_aug.py' && pkill -f 'train_dual.py' || true
sleep 3
nvidia-smi --query-gpu=memory.used --format=csv,noheader
cd $W && $V verify_deliverable.py --package $W/pkg_v4 --json-out $W/pkg_v4/latency.json 2>&1 \
  | grep -E 'accuracy|correct|latency_ms_(mean|p50|p90)'
cat > $W/pkg_v4/negative-v5.json <<'JSON'
{
  "试验": "两个双视角模型概率平均（d43 0.6 + d45 0.3 + 两个单视角各 0.05）",
  "结果": "74.03%（345/466），低于单双视角方案的 75.54%（352/466）",
  "结论": "双视角模型之间相关性太高，叠加反而稀释掉最强成员的收益；v5 不采纳，保留 v4"
}
JSON
echo "--- 最终状态 ---"
date '+%H:%M'; df -h /root/autodl-tmp | tail -1
ls $W/pkg_v4 | tr '\n' ' '
