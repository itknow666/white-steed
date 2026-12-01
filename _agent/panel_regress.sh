#!/usr/bin/env bash
# 面板脚本回归：--frames 参数加完后，16 帧那条路必须一字不变。
# 只跑 3 段，d43 的准确率应与之前 74.25% 同量级（3 段样本太少，只验证不报错、数值合理）。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cp -f /tmp/eval_panel2.py /root/autodl-tmp/work/eval_panel2.py
cd $P
$V -c "import ast;ast.parse(open('/root/autodl-tmp/work/eval_panel2.py',encoding='utf-8').read());print('syntax ok')"
$V /root/autodl-tmp/work/eval_panel2.py \
  --models d43=$P/runs/v11-dual-s43/best_ema.pt:224:dual:16 \
  --out /root/autodl-tmp/work/panel_smoke --limit 3 --device cuda 2>&1 | tail -8
date '+%H:%M'
