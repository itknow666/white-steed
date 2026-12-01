"""端到端验证「提交包」：用 运行代码/inference.py 的 Model 接口逐段跑原始图像。

这跑的是真正会提交的那条路径（YOLO 定位 + 读帧 + 预处理 + 模型 + 融合），
不是缓存上的近似。输出 acc / macro F1 / 参数量 / 单段延迟。
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

P = Path('/root/autodl-tmp/work/开发源码')
PKG = Path('/root/autodl-tmp/work/运行代码_final')
sys.path.insert(0, str(PKG))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--package', type=Path, default=PKG)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--json-out', type=Path)
    a = ap.parse_args()
    sys.path.insert(0, str(a.package))
    from inference import Model
    cfg = json.loads((a.package / 'config.json').read_text(encoding='utf-8'))
    cfg['package_dir'] = str(a.package)
    cfg['weights_path'] = str(a.package / cfg['weights_file'])
    man = json.loads((P / 'runs/training-manifest.json').read_text(encoding='utf-8'))
    rows = [r for r in man['samples'] if r['split'] == 'validation']
    rows.sort(key=lambda r: r['sample_id'])
    if a.limit:
        rows = rows[:a.limit]
    model = Model(cfg, a.device)
    print('parameters =', model.parameters)
    labels, preds, ids, times = [], [], [], []
    for i, r in enumerate(rows):
        sample_path = Path(r['depth_dir']).parent
        t0 = time.time()
        prob = model.predict(sample_path)
        times.append((time.time() - t0) * 1000)
        preds.append(int(np.argmax(prob)))
        labels.append(int(r['label']))
        ids.append(r['sample_id'])
        if (i + 1) % 50 == 0:
            print(json.dumps({'done': i + 1, 'total': len(rows),
                              'acc_so_far': round(100 * np.mean(np.array(preds) == np.array(labels)), 2)}),
                  flush=True)
    labels = np.array(labels)
    preds = np.array(preds)
    cm = np.bincount(labels * 40 + preds, minlength=1600).reshape(40, 40)
    tp = cm.diagonal()
    result = {'accuracy': float(100 * tp.sum() / len(labels)),
              'macro_f1': float(100 * np.mean(2 * tp / np.maximum(1, cm.sum(0) + cm.sum(1)))),
              'correct': int(tp.sum()), 'total': int(len(labels)),
              'parameters': int(model.parameters),
              'latency_ms_mean': float(np.mean(times)),
              'latency_ms_p50': float(statistics.median(times)),
              'latency_ms_p90': float(np.percentile(times, 90)),
              'components': cfg.get('components'), 'size': cfg.get('size'),
              'sample_ids': ids, 'predictions': preds.tolist()}
    print(json.dumps({k: v for k, v in result.items() if k not in ('sample_ids', 'predictions')},
                     indent=2, ensure_ascii=False))
    if a.json_out:
        a.json_out.parent.mkdir(parents=True, exist_ok=True)
        a.json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
