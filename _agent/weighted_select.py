"""加权集成搜索：在给定候选里找比单模型更好的加权组合。

只看验证集，属于「看过验证集的选择」，必须如实记录候选数量。
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

P = Path('/root/autodl-tmp/work/开发源码')
SHORT = sys.argv[2].split(',') if len(sys.argv) > 2 else None
STEP = 0.1


def load_labels():
    m = json.loads((P / 'runs/training-manifest.json').read_text(encoding='utf-8'))
    return {r['sample_id']: int(r['label']) for r in m['samples'] if r['split'] == 'validation'}


def main():
    panel = Path(sys.argv[1])
    labels_map = load_labels()
    ids = sorted(labels_map)
    labels = np.array([labels_map[i] for i in ids])
    probs = {}
    for f in sorted(panel.glob('*.npz')):
        d = np.load(f)
        order = [str(s) for s in d['sample_ids']]
        if sorted(order) != ids:
            continue
        idx = {s: k for k, s in enumerate(order)}
        probs[f.stem] = d['probabilities'][[idx[s] for s in ids]].astype(np.float32)
    names = SHORT or list(probs)
    names = [n for n in names if n in probs]
    print('候选:', names)

    def acc(p):
        return 100 * float((p.argmax(1) == labels).mean())

    grid = [round(i * STEP, 2) for i in range(int(1 / STEP) + 1)]
    results = []
    for k in (2, 3, 4):
        for combo in itertools.combinations(names, k):
            for ws in itertools.product(grid, repeat=k - 1):
                if sum(ws) > 1 + 1e-9:
                    continue
                w = list(ws) + [round(1 - sum(ws), 2)]
                if any(x <= 0 for x in w):
                    continue
                p = sum(wi * probs[c] for wi, c in zip(w, combo))
                results.append((acc(p), combo, tuple(w)))
    results.sort(key=lambda r: -r[0])
    for acc_v, combo, w in results[:12]:
        print('%.2f  %s  w=%s' % (acc_v, '+'.join(combo), w))


if __name__ == '__main__':
    main()
