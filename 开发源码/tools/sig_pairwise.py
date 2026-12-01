"""v4 vs v3 配对检验（服务器端版）：McNemar + 配对 bootstrap。"""
import csv
import json
import random
import sys
from math import comb

import numpy as np

P = '/root/autodl-tmp/work'
man = json.load(open(P + '/开发源码/runs/training-manifest.json', encoding='utf-8'))
labels = {r['sample_id']: int(r['label']) for r in man['samples'] if r['split'] == 'validation'}
base = {}
for row in csv.DictReader(open(P + '/运行代码/soup-validation.csv', encoding='utf-8-sig')):
    base[row['sample_id']] = int(row['predicted_class'])
v4 = json.load(open(P + '/pkg_v4/verify.json', encoding='utf-8'))
new = dict(zip(v4['sample_ids'], v4['predictions']))
ids = [i for i in sorted(labels) if i in base and i in new]
y = np.array([labels[i] for i in ids])
b = np.array([base[i] for i in ids])
n = np.array([new[i] for i in ids])
cb, cn = (b == y), (n == y)
acc_b, acc_n = 100 * cb.mean(), 100 * cn.mean()
b01 = int(((~cb) & cn).sum())
b10 = int((cb & (~cn)).sum())
m = b01 + b10
k = min(b01, b10)
p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m)
rng = random.Random(42)
deltas = [100 * (cn[[rng.randrange(len(y)) for _ in range(len(y))]].mean()
                 - cb[[rng.randrange(len(y)) for _ in range(len(y))]].mean()) for _ in range(2000)]
lo, hi = np.percentile(deltas, [2.5, 97.5])
print('样本数 %d | v3 %.2f%% (%d) | v4 %.2f%% (%d) | Δ=+%.2f' %
      (len(ids), acc_b, cb.sum(), acc_n, cn.sum(), acc_n - acc_b))
print('McNemar: 变对 %d / 变错 %d, 精确二项 p=%.4f' % (b01, b10, p))
print('配对 bootstrap 95%% CI: [%+.2f, %+.2f]' % (lo, hi))
net = {}
for cls in range(40):
    sel = y == cls
    if sel.sum() == 0:
        continue
    d = int(cn[sel].sum() - cb[sel].sum())
    if d:
        net[cls] = (d, int(sel.sum()), int(cb[sel].sum()), int(cn[sel].sum()))
print('按类净变化：')
for cls, (d, tot, ob, on) in sorted(net.items(), key=lambda kv: -kv[1][0])[:12]:
    print('  类%2d %+d (v3 %d/%d → v4 %d/%d)' % (cls, d, ob, tot, on, tot))
json.dump({'n': len(ids), 'v3': acc_b, 'v4': acc_n, 'delta': acc_n - acc_b,
           'b01': b01, 'b10': b10, 'p': p, 'ci95': [lo, hi],
           'per_class_net': {str(k): v[0] for k, v in net.items()}},
          open(P + '/pkg_v4/significance.json', 'w', encoding='utf-8'),
          indent=2, ensure_ascii=False)
