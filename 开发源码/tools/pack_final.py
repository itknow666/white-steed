"""把选定的 N 个权重（可带权重）打成一个可提交包。

用法：
  python pack_final.py --out /root/autodl-tmp/work/pkg_final \
     --member d43=/path/a.pt:224:dual:0.8 --member v7s44=/path/b.pt:192:global:0.1 ...
成员写法：name=path:size:kind[:weight]，kind ∈ global/upper/dual，weight 缺省 1.0（会归一化）。
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

SRC = Path('/root/autodl-tmp/work/运行代码')
COPY = ['inference.py', 'videomae_model.py', 'videomae_dual.py', 'depth_ir_io.py', 'crop_policy.py',
        'build_cache.py', 'raw_model.py', 'ig65m_backbone.py', 'video_swin.py', 'classes.json',
        'predict.py', 'yolo11n.pt', 'ultralytics-LICENSE.txt', 'torchvision-LICENSE.txt',
        'ig65m-LICENSE.txt', 'requirements.txt']
DETECTOR = 2624080


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--member', action='append', required=True)
    ap.add_argument('--note', default='')
    ap.add_argument('--source', default='')
    a = ap.parse_args()
    members = []
    for spec in a.member:
        name, rest = spec.split('=', 1)
        parts = rest.split(':')
        path, size = Path(parts[0]), int(parts[1])
        kind = parts[2] if len(parts) > 2 else 'global'
        weight = float(parts[3]) if len(parts) > 3 else 1.0
        arch = {'global': 'videomae2_s', 'upper': 'videomae2_s_upper',
                'dual': 'videomae2_s_dual'}[kind]
        members.append((name, path, size, kind, arch, weight))
    total_weight = sum(m[5] for m in members)
    if a.out.exists():
        shutil.rmtree(a.out)
    a.out.mkdir(parents=True)
    for f in COPY:
        s = SRC / f
        if s.exists():
            shutil.copy2(s, a.out / f)

    merged, info = {}, {'components': [], 'detector_parameters': DETECTOR}
    for i, (name, path, size, kind, arch, weight) in enumerate(members):
        state = torch.load(path, map_location='cpu', weights_only=True)
        n = int(sum(v.numel() for v in state.values() if torch.is_tensor(v)))
        info['components'].append({'index': i, 'name': name, 'weights': str(path), 'kind': kind,
                                   'architecture': arch, 'size': size, 'parameters': n,
                                   'weight': weight / total_weight})
        for k, v in state.items():
            merged['%d.%s' % (i, k)] = v
    total = sum(c['parameters'] for c in info['components']) + DETECTOR
    if total > 100_000_000:
        raise SystemExit('参数超限 %d' % total)
    torch.save(merged, a.out / 'model.pt')

    config = {'num_classes': 40, 'input_version': 2, 'channels': 4, 'depth_mode': 'color',
              'frames': 16, 'size': members[0][2], 'weights_file': 'model.pt',
              'weights_format': 'pytorch', 'person_crop': True, 'flip_tta': False, 'amp': True,
              'channels_last_3d': True, 'crop_scale': 1.4, 'architecture': 'ensemble',
              'ir_contrast': False,
              'components': [{'architecture': arch, 'frames': 16, 'size': size,
                              'crop_scale': 1.4, 'flip_tta': False,
                              'weight': round(weight / total_weight, 6)}
                             for _, _, size, _, arch, weight in members],
              'detector_file': 'yolo11n.pt',
              'provenance': {'source': a.source or '双视角 + 全身视角 VideoMAE 概率加权平均',
                             'members': [c['name'] for c in info['components']],
                             'weights': [c['weight'] for c in info['components']],
                             'note': a.note,
                             'total_parameters_with_detector': total}}
    (a.out / 'config.json').write_text(json.dumps(config, indent=4, ensure_ascii=False),
                                       encoding='utf-8')
    info['total_parameters_with_detector'] = total
    (a.out / 'ensemble.json').write_text(json.dumps(info, indent=2, ensure_ascii=False),
                                         encoding='utf-8')
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print('package =', a.out)


if __name__ == '__main__':
    main()
