#!/usr/bin/env bash
set -u
cd /root/autodl-tmp/work/开发源码
/root/autodl-tmp/work/venv/bin/python - <<'PY'
import json
m = json.load(open('cache/v224/manifest.json', encoding='utf-8'))
rows = m['samples']
for split in ('train', 'validation'):
    sel = [r for r in rows if r['split'] == split]
    print(split, 'total', len(sel), 'no-box', sum(1 for r in sel if r.get('crop') is None))
PY
date '+%H:%M'
