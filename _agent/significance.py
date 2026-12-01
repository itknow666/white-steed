"""v4（双视角 75.11%）vs v3（soup+R34 72.96%）的配对检验。

输出：McNemar 精确二项 p 值、配对 bootstrap 95% CI、每类净变化。
"""
import csv
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_csv(path, pred_col, id_col='sample_id'):
    out = {}
    with open(path, encoding='utf-8-sig') as fh:
        for row in csv.DictReader(fh):
            out[row[id_col]] = row
    return out


def main():
    manifest = json.loads((ROOT / '开发源码/runs/training-manifest.json').read_text(encoding='utf-8'))
    labels = {r['sample_id']: int(r['label']) for r in manifest['samples']
              if r['split'] == 'validation'}
    base = {k: int(v['predicted_class']) for k, v in
            load_csv(ROOT / '运行代码/soup-validation.csv', 'predicted_class').items()}
    v4 = json.loads((ROOT / 'deliverables/v4/verify.json').read_text(encoding='utf-8'))
    new = dict(zip(v4['sample_ids'], v4['predictions']))
    ids = [i for i in sorted(labels) if i in base and i in new]
    y = np.array([labels[i] for i in ids])
    b = np.array([base[i] for i in ids])
    n = np.array([new[i] for i in ids])
    cb, cn = (b == y), (n == y)
    acc_b, acc_n = 100 * cb.mean(), 100 * cn.mean()
    b01 = int(((~cb) & cn).sum())
    b10 = int((cb & (~cn)).sum())
    k = min(b01, b10)
    m = b01 + b10
    from math import comb
    p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m)

    rng = random.Random(42)
    deltas = []
    for _ in range(20000):
        idx = [rng.randrange(len(y)) for _ in range(len(y))]
        deltas.append(100 * (cn[idx].mean() - cb[idx].mean()))
    lo, hi = np.percentile(deltas, [2.5, 97.5])

    print('样本数 %d' % len(ids))
    print('v3  %.2f%% (%d/%d)' % (acc_b, cb.sum(), len(y)))
    print('v4  %.2f%% (%d/%d)' % (acc_n, cn.sum(), len(y)))
    print('Δ = +%.2f 点' % (acc_n - acc_b))
    print('McNemar: v3错→v4对 %d 例, v3对→v4错 %d 例, 精确二项 p = %.4f' % (b01, b10, p))
    print('配对 bootstrap 95%% CI: [%+.2f, %+.2f]' % (lo, hi))

    # 每类净变化
    net = {}
    for cls in range(40):
        sel = y == cls
        if sel.sum() == 0:
            continue
        d = int(cn[sel].sum() - cb[sel].sum())
        if d:
            net[cls] = (d, int(sel.sum()), int(cb[sel].sum()), int(cn[sel].sum()))
    print('\n按类净变化（只列有变化的）：')
    for cls, (d, tot, ob, on) in sorted(net.items(), key=lambda kv: -kv[1][0]):
        print('  类%2d  %+d  (v3 %d/%d → v4 %d/%d)' % (cls, d, ob, tot, on, tot))
    summary = {'n': len(ids), 'v3': float(acc_b), 'v4': float(acc_n), 'delta': float(acc_n - acc_b),
               'mcnemar_b01': b01, 'mcnemar_b10': b10, 'p': float(p),
               'ci95': [float(lo), float(hi)], 'per_class_net': {str(k): v[0] for k, v in net.items()}}
    (ROOT / 'deliverables/v4/significance.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
