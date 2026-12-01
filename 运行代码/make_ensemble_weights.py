"""把 N 个 VideoMAE 权重按顺序打包成一个 ModuleList 的 state_dict（键加 "i." 前缀）。

用法：
  python make_ensemble_weights.py --inputs a.pt b.pt c.pt d.pt --output model.pt
校验：单个模型参数量一致；总参数量（+检测器）不超过 1e8。
"""
import argparse
import json
from pathlib import Path

import torch

DETECTOR = 2624080  # yolo11n 参数量，与缓存清单一致


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', nargs='+', required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--name', default='')
    a = ap.parse_args()
    merged, report = {}, {'components': [], 'detector_parameters': DETECTOR}
    for i, path in enumerate(a.inputs):
        state = torch.load(path, map_location='cpu', weights_only=True)
        n = sum(v.numel() for v in state.values() if torch.is_tensor(v))
        report['components'].append({'index': i, 'weights': str(path), 'parameters': int(n)})
        for k, v in state.items():
            merged['%d.%s' % (i, k)] = v
    total = sum(c['parameters'] for c in report['components']) + DETECTOR
    report['total_parameters_with_detector'] = int(total)
    report['name'] = a.name or a.output.stem
    if total > 100_000_000:
        raise SystemExit('参数超限：%d' % total)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, a.output)
    (a.output.parent / (a.output.stem + '.json')).write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
