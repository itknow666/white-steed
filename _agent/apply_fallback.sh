#!/usr/bin/env bash
set -u
V=/root/autodl-tmp/work/venv/bin/python
W=/root/autodl-tmp/work
cp -f $W/运行代码/inference.py $W/pkg_v4/inference.py
$V - <<'PY'
import json, pathlib
p = pathlib.Path('/root/autodl-tmp/work/pkg_v4/config.json')
c = json.loads(p.read_text(encoding='utf-8'))
c['crop_fallback'] = 'ir'
p.write_text(json.dumps(c, indent=4, ensure_ascii=False), encoding='utf-8')
print('crop_fallback =', c['crop_fallback'], '| components =', len(c['components']))
PY
cd $W && $V verify_deliverable.py --package $W/pkg_v4 --json-out $W/pkg_v4/verify.json 2>&1 \
  | grep -E 'accuracy|macro_f1|correct|parameters|latency_ms_p50|latency_ms_p90'
date '+%H:%M'
