"""最小复现包自带的评测脚本（不依赖任何服务器路径）。

输入：
  package/        含 config.json、model.pt 与全部运行时
  index.csv       sample_id,label,dir   （本包 reference/validation-index.csv）
  --val-root      466 个样本目录的父目录

输出：accuracy / macro F1 / 逐段预测 -> verify-run.json
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--package', type=Path, required=True)
    ap.add_argument('--val-root', type=Path, required=True)
    ap.add_argument('--index', type=Path, required=True)
    ap.add_argument('--json-out', type=Path, required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    sys.path.insert(0, str(a.package))
    from inference import Model

    cfg = json.loads((a.package / 'config.json').read_text(encoding='utf-8'))
    cfg['package_dir'] = str(a.package)
    cfg['weights_path'] = str(a.package / cfg['weights_file'])

    rows = list(csv.DictReader((a.index).open(encoding='utf-8')))
    rows.sort(key=lambda r: r['sample_id'])
    if a.limit:
        rows = rows[:a.limit]

    model = Model(cfg, a.device)
    print('parameters = %d' % model.parameters)
    if model.parameters > 100_000_000:
        raise SystemExit('参数超过 100M 上限')

    labels, preds, ids, times = [], [], [], []
    for i, r in enumerate(rows):
        sample = a.val_root / r['dir']
        if not sample.is_dir():
            raise SystemExit('缺少样本目录：%s' % sample)
        t0 = time.time()
        prob = model.predict(sample)
        times.append((time.time() - t0) * 1000)
        preds.append(int(np.argmax(prob)))
        labels.append(int(r['label']))
        ids.append(r['sample_id'])
        if (i + 1) % 100 == 0:
            print(json.dumps({'done': i + 1, 'total': len(rows),
                              'acc_so_far': round(100 * float(np.mean(np.array(preds) == np.array(labels))), 2)}),
                  flush=True)

    y, p = np.array(labels), np.array(preds)
    cm = np.bincount(y * 40 + p, minlength=1600).reshape(40, 40)
    tp = cm.diagonal()
    result = {'accuracy': float(100 * tp.sum() / len(y)),
              'macro_f1': float(100 * np.mean(2 * tp / np.maximum(1, cm.sum(0) + cm.sum(1)))),
              'correct': int(tp.sum()), 'total': int(len(y)),
              'parameters': int(model.parameters),
              'latency_ms_p50': float(statistics.median(times)),
              'components': cfg.get('components'), 'crop_fallback': cfg.get('crop_fallback')}
    print(json.dumps({k: v for k, v in result.items() if k != 'components'}, indent=2, ensure_ascii=False))
    a.json_out.parent.mkdir(parents=True, exist_ok=True)
    out = dict(result, sample_ids=ids, predictions=preds, labels=labels,
               latency_ms_mean=float(np.mean(times)))
    a.json_out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
