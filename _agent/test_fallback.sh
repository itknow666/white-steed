#!/usr/bin/env bash
# 验证 --fallback ir：对 20 段无检测框的训练样本，应该算出合理的 IR 窗口而不是 None。
set -u
V=/root/autodl-tmp/work/venv/bin/python
P=/root/autodl-tmp/work/开发源码
cd $P
cp -f /tmp/make_upper_cache.py $P/make_upper_cache.py
$V -c "import ast;ast.parse(open('$P/make_upper_cache.py',encoding='utf-8').read());print('syntax ok')"
$V - <<'PY'
import json, sys
sys.path.insert(0, '/root/autodl-tmp/work/开发源码')
sys.path.insert(0, '/root/autodl-tmp/work/开发源码/baseline')
from make_upper_cache import ir_window_from_paths
man = json.load(open('/root/autodl-tmp/work/开发源码/runs/training-manifest.json', encoding='utf-8'))
cache = json.load(open('/root/autodl-tmp/work/开发源码/cache/v224/manifest.json', encoding='utf-8'))
nobox = [r for r in cache['samples'] if r.get('crop') is None]
by_id = {s['sample_id']: s for s in man['samples']}
ok = fail = 0
for r in nobox:
    win = ir_window_from_paths(by_id[r['sample_id']]['ir_dir'])
    if win is None:
        fail += 1
    else:
        ok += 1
        if ok <= 3:
            print('  窗口 %.2f,%.2f,%.2f,%.2f (%s)' % (win[0], win[1], win[2], win[3], r['split']))
print('无检测框样本 %d 段：算出窗口 %d，失败 %d' % (len(nobox), ok, fail))
PY
date '+%H:%M'
