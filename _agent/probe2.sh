#!/usr/bin/env bash
set -u
V=/root/autodl-tmp/work/venv/bin/python
W=/root/autodl-tmp/work
P=$W/开发源码
echo "=== v9-base224 config ==="
cat $P/runs/v9-base224/config.json
echo
echo "=== v9-base224 summary ==="
cat $P/runs/v9-base224/summary.json 2>/dev/null
echo
echo "=== v9-base224 best_metrics (head) ==="
$V - <<'EOF'
import json
for r in ['v9-base224','v9-m5']:
    try:
        m=json.load(open(f'/root/autodl-tmp/work/开发源码/runs/{r}/best_metrics.json'))
        print(r, 'acc=%.2f f1=%.2f ep=%s'%(m['accuracy'],m['macro_f1'],m.get('epoch')))
    except Exception as e:
        print(r,'ERR',e)
EOF
echo "=== v9-m5 config ==="
cat $P/runs/v9-m5/config.json
echo
echo "=== subject stats ==="
$V - <<'EOF'
import json, collections
m=json.load(open('/root/autodl-tmp/work/开发源码/runs/training-manifest.json'))
print('keys:', list(m.keys()))
print('n samples', len(m['samples']))
print('shape_per_sample', m.get('shape_per_sample'), 'person_crop', m.get('person_crop'))
for split in ('train','validation'):
    rows=[r for r in m['samples'] if r['split']==split]
    c=collections.Counter(r['subject'] for r in rows)
    print(split, len(rows), 'subjects', len(c), dict(sorted(c.items())))
print('sample row:', m['samples'][0])
EOF
echo "=== cache v224 manifest head ==="
$V - <<'EOF'
import json, collections
m=json.load(open('/root/autodl-tmp/work/开发源码/cache/v224/manifest.json'))
print('keys:', list(m.keys()))
print('shape_per_sample', m.get('shape_per_sample'), 'person_crop', m.get('person_crop'), 'detector', m.get('detector_parameters'))
print('n samples', len(m['samples']))
print('row0', m['samples'][0])
c=collections.Counter((r['split']) for r in m['samples'])
print(c)
EOF
echo "=== md5 of key remote files ==="
md5sum $P/baseline/training/train_videomae_aug.py $P/baseline/training/train_raw.py $P/运行代码/videomae_model.py $P/运行代码/config.json $P/运行代码/inference.py 2>/dev/null
echo "=== ls 运行代码 ==="
ls -la $W/运行代码 | head -30
echo "=== ls P/baseline/training ==="
ls -la $P/baseline/training
echo "=== history of v9-base224 ==="
tail -4 $P/runs/v9-base224/history.jsonl
echo "=== history of v9-m5 ==="
tail -4 $P/runs/v9-m5/history.jsonl
