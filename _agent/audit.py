"""P0 错误样本审计（轻量版）：把 v4 的 116 个错误按「可修复性」切开。

看四件事：
1. 人物检测失败（crop=None）的样本错误率是否显著更高 —— 这是预处理能修的；
2. 错误最多的混淆对 —— 决定要不要在类间做后处理；
3. 三个验证被试的错误率 —— 跨被试泛化是否仍是主因；
4. 视频长度/帧数异常的样本是否集中出错。
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

P = Path('/root/autodl-tmp/work/开发源码')
verify = json.loads(Path('/root/autodl-tmp/work/pkg_v4/verify.json').read_text())
man = json.loads((P / 'runs/training-manifest.json').read_text(encoding='utf-8'))
cache = json.loads((P / 'cache/v224/manifest.json').read_text(encoding='utf-8'))
labels = {r['sample_id']: int(r['label']) for r in man['samples'] if r['split'] == 'validation'}
subject = {r['sample_id']: r['subject'] for r in man['samples'] if r['split'] == 'validation'}
crop = {r['sample_id']: r.get('crop') for r in cache['samples'] if r['split'] == 'validation'}

ids = verify['sample_ids']
pred = dict(zip(ids, verify['predictions']))
y = np.array([labels[i] for i in ids])
p = np.array([pred[i] for i in ids])
correct = p == y
print('总样本 %d，正确 %d，错误 %d' % (len(ids), correct.sum(), (~correct).sum()))

# 1) 检测失败
fb = [i for i in ids if crop.get(i) is None]
if fb:
    sel = np.array([i in set(fb) for i in ids])
    print('\n[人物检测失败 %d 段] 错误率 %.1f%%（其余 %.1f%%）' %
          (len(fb), 100 * (~correct[sel]).mean(), 100 * (~correct[~sel]).mean()))

# 2) 混淆对
pairs = Counter((int(a), int(b)) for a, b in zip(y[~correct], p[~correct]))
print('\n[最常混淆的 12 对]（真值 → 预测）')
for (a, b), c in pairs.most_common(12):
    tot = int((y == a).sum())
    print('  %2d → %2d : %d 次（该类共 %d 段，该类召回 %.0f%%）' % (a, b, c, tot, 100 * correct[y == a].mean()))

# 3) 被试
print('\n[按被试]')
for s in sorted(set(subject[i] for i in ids)):
    sel = np.array([subject[i] == s for i in ids])
    print('  %-8s  n=%3d  准确率 %.2f%%' % (s, sel.sum(), 100 * correct[sel].mean()))

# 4) 出错最多的类
print('\n[召回最差的 10 类]')
rec = []
for c in range(40):
    sel = y == c
    if sel.sum() >= 3:
        rec.append((correct[sel].mean(), c, int(sel.sum()), int(correct[sel].sum())))
for r, c, n, k in sorted(rec)[:10]:
    top = [b for (a, b) in sorted(pairs, key=lambda kv: -pairs[kv]) if a == c][:2]
    print('  类%2d  %2d/%2d = %3.0f%%   最常被误判为 %s' % (c, k, n, 100 * r, top))

out = {'fallback_n': len(fb),
       'fallback_error_rate': float(100 * (~correct[[i in set(fb) for i in ids]]).mean()) if fb else None,
       'pairs': [{'true': a, 'pred': b, 'count': c} for (a, b), c in pairs.most_common(20)],
       'subjects': {s: float(100 * correct[[subject[i] == s for i in ids]].mean())
                    for s in sorted(set(subject[i] for i in ids))}}
Path('/root/autodl-tmp/work/pkg_v4/audit.json').write_text(
    json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
