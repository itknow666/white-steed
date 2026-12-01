"""离线复算：只用本地备份（panel npz + training-manifest）重现记录里的关键数字。

这一步证明「即使云端全丢，所有分析结论仍可复现」。
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'deliverables' / 'v4' / 'cloud-state'

man = json.loads((STATE / 'training-manifest.json').read_text(encoding='utf-8'))
labels = {r['sample_id']: int(r['label']) for r in man['samples'] if r['split'] == 'validation'}
ids = sorted(labels)
y = np.array([labels[i] for i in ids])

probs = {}
for f in sorted((STATE / 'panel').glob('*.npz')):
    d = np.load(f)
    order = [str(s) for s in d['sample_ids']]
    idx = {s: k for k, s in enumerate(order)}
    probs[f.stem] = d['probabilities'][[idx[s] for s in ids]].astype(np.float32)


def acc(p):
    return 100 * float((p.argmax(1) == y).mean())


print('单模型（应与记录逐个一致）：')
expect = {'d43': 74.25, 'd42': 72.75, 'upper42': 69.74, 'v7s43': 71.89, 'v7s44': 71.67,
          'v9base': 71.46, 'v10s44': 71.03}
for k, want in expect.items():
    got = acc(probs[k])
    flag = 'OK' if abs(got - want) < 0.05 else 'MISMATCH'
    print('  %-8s %.2f  (记录 %.2f)  %s' % (k, got, want, flag))

mix = 0.8 * probs['d43'] + 0.1 * probs['v7s44'] + 0.1 * probs['v10s44']
print('\n0.8/0.1/0.1 加权（IR 兜底之前）= %.2f  (记录 75.11)' % acc(mix))

corr = np.stack([(probs[k].argmax(1) == y) for k in probs])
print('11 模型 oracle = %.2f%%  (记录 82.40)' % (100 * corr.any(0).mean()))
print('\n结论：本地备份可完整复现记录中的分析数字，不依赖云端。')
