"""在 466 段验证集概率面板上做集成选择与显著性检验。

输入：panel/*.npz（每个模型一份 probabilities/labels/sample_ids），
      以及当前提交版 soup-validation.csv（提供基线预测）。
输出：panel/report.json + 控制台表格。

注意：任何按验证集挑选的组合都带选择偏差，报告里必须写明候选数。
"""
from __future__ import annotations

import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

P = Path('/root/autodl-tmp/work/开发源码')


def load_labels():
    m = json.loads((P / 'runs/training-manifest.json').read_text(encoding='utf-8'))
    rows = {r['sample_id']: int(r['label']) for r in m['samples'] if r['split'] == 'validation'}
    return rows


def metrics(pred, labels):
    n = len(labels)
    cm = np.bincount(labels * 40 + pred, minlength=1600).reshape(40, 40)
    tp = cm.diagonal()
    return {'acc': 100 * tp.sum() / n,
            'f1': float(100 * np.mean(2 * tp / np.maximum(1, cm.sum(0) + cm.sum(1))))}


def mcnemar(a, b):
    """a/b 为两个模型的 0/1 正确向量。返回 (b01, b10, p)。"""
    b01 = int(np.sum((a == 0) & (b == 1)))
    b10 = int(np.sum((a == 1) & (b == 0)))
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    # 精确二项检验（双侧）
    from math import comb
    k = min(b01, b10)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n * 2
    return b01, b10, min(1.0, p)


def main():
    panel = Path(sys.argv[1] if len(sys.argv) > 1 else P / 'panel')
    labels_map = load_labels()
    ids_ref = sorted(labels_map)
    labels = np.array([labels_map[i] for i in ids_ref])

    probs, single = {}, {}
    for f in sorted(panel.glob('*.npz')):
        d = np.load(f)
        order = [str(s) for s in d['sample_ids']]
        if sorted(order) != ids_ref:
            print('跳过（样本集不一致）', f.name)
            continue
        idx = {s: k for k, s in enumerate(order)}
        take = [idx[s] for s in ids_ref]
        probs[f.stem] = d['probabilities'][take].astype(np.float32)
        m = metrics(probs[f.stem].argmax(1), labels)
        single[f.stem] = m
        print('%-16s acc=%.2f f1=%.2f' % (f.stem, m['acc'], m['f1']))

    base = None
    csv_path = P / '运行代码/soup-validation.csv'
    if csv_path.exists():
        preds = {}
        with csv_path.open() as fh:
            for row in csv.DictReader(fh):
                preds[row['sample_id']] = int(row['predicted_class'])
        if set(preds) == set(ids_ref):
            base = np.array([preds[s] for s in ids_ref])
            print('提交版 soup+R34 基线 acc=%.2f' % metrics(base, labels)['acc'])
        else:
            print('基线 csv 样本不匹配，跳过对比')

    names = list(probs)
    best = {}
    oracle = None
    for n in names:
        correct = (probs[n].argmax(1) == labels)
        oracle = correct if oracle is None else (oracle | correct)
    print('全部 %d 个模型的 oracle（任一正确）= %.2f%%  (%d/%d)' %
          (len(names), 100 * oracle.mean(), oracle.sum(), len(labels)))
    for k in range(1, min(5, len(names)) + 1):
        rows = []
        for combo in itertools.combinations(names, k):
            p = np.mean([probs[c] for c in combo], axis=0)
            m = metrics(p.argmax(1), labels)
            rows.append((m['acc'], m['f1'], combo, p.argmax(1)))
        rows.sort(key=lambda r: -r[0])
        best[k] = rows[0]
        print('k=%d 共 %d 组，最优 %.2f (f1 %.2f) %s' %
              (k, len(rows), rows[0][0], rows[0][1], '+'.join(rows[0][2])))
        if base is not None and rows[0][0] > metrics(base, labels)['acc']:
            b01, b10, pv = mcnemar((base == labels).astype(int), (rows[0][3] == labels).astype(int))
            print('    相对基线：+%.2f 点, McNemar %d/%d p=%.3f' %
                  (rows[0][0] - metrics(base, labels)['acc'], b01, b10, pv))

    out = {'singles': single, 'candidates': len(names),
           'oracle_any_correct': float(100 * oracle.mean()),
           'best_by_k': {str(k): {'acc': v[0], 'f1': v[1], 'combo': list(v[2])} for k, v in best.items()},
           'baseline': metrics(base, labels) if base is not None else None}
    (panel / 'report.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
