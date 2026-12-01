"""面板评估（含双视角模型）。单视角模型用 eval_panel.py；这里额外支持 :dual 后缀。

模型写法：name=path:size[:dual]
双视角模型 = 全身 224 + 上半身窗口（与训练缓存完全一致的窗口算法）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

P = Path('/root/autodl-tmp/work/开发源码')
sys.path.insert(0, str(P / 'baseline'))
sys.path.insert(0, str(P / 'baseline/training'))
sys.path.insert(0, str(P / '运行代码'))
sys.path.insert(0, str(P))
from depth_ir_io import frame_paths, read_frame_lists, uniform_indices  # noqa: E402
from build_cache import crop_window  # noqa: E402
from videomae_model import VideoMAEClassifier  # noqa: E402
from train_dual import DualViewClassifier  # noqa: E402
from make_upper_cache import upper_window  # noqa: E402

UP_SIZE = 224


def load_val():
    m = json.loads((P / 'runs/training-manifest.json').read_text(encoding='utf-8'))
    rows = [r for r in m['samples'] if r['split'] == 'validation']
    rows.sort(key=lambda r: r['sample_id'])
    return rows


def parse(spec):
    name, rest = spec.split('=', 1)
    parts = rest.rsplit(':', 2)
    if len(parts) == 3 and parts[2] == 'dual':
        return name, Path(parts[0]), int(parts[1]), True
    path, _, size = rest.rpartition(':')
    return name, Path(path), int(size), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    models = [parse(s) for s in a.models]

    rows = load_val()
    if a.limit:
        rows = rows[:a.limit]
    labels = np.array([r['label'] for r in rows])
    ids = [r['sample_id'] for r in rows]

    from ultralytics import YOLO
    det = YOLO(str(P / '运行代码/yolo11n.pt'))

    nets = {}
    for name, path, size, dual in models:
        net = DualViewClassifier(pretrained=None, dropout=.5, drop_path=.1) if dual \
            else VideoMAEClassifier(pretrained=None, dropout=.5, drop_path=.1)
        net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        net.to(a.device).eval()
        net.to(memory_format=torch.channels_last_3d)
        nets[name] = net
        print('loaded', name, 'dual' if dual else 'single', sum(p.numel() for p in net.parameters()))

    probs = {n: np.zeros((len(rows), 40), dtype=np.float32) for n, _, _, _ in models}
    start = time.time()
    for i, r in enumerate(rows):
        depth, ir = Path(r['depth_dir']), Path(r['ir_dir'])
        irs = frame_paths(ir)
        probes = [str(irs[int(k)]) for k in sorted(set(uniform_indices(len(irs), 8).tolist()))]
        boxes = []
        for res in det.predict(probes, classes=[0], conf=.25, imgsz=640, verbose=False, device=a.device):
            h, w = res.orig_shape
            if len(res.boxes):
                boxes.append(res.boxes.xyxy[res.boxes.conf.argmax()].tolist())
        win = crop_window(boxes, w, h) if boxes else None
        up = upper_window(boxes, w, h) if boxes else [0., 0., 1., 1.]
        xg = xup = None
        for name, _, size, dual in models:
            if xg is None:
                xg = read_frame_lists(frame_paths(depth), frame_paths(ir), frames=16, size=size,
                                      crop=win, depth_mode='color', include_ir=True)
            if dual and xup is None:
                xup = read_frame_lists(frame_paths(depth), frame_paths(ir), frames=16, size=UP_SIZE,
                                       crop=up, depth_mode='color', include_ir=True)
            tg = torch.from_numpy(xg).unsqueeze(0).to(a.device).contiguous(memory_format=torch.channels_last_3d)
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
                if dual:
                    tu = torch.from_numpy(xup).unsqueeze(0).to(a.device).contiguous(
                        memory_format=torch.channels_last_3d)
                    logits = nets[name](tg, tu)
                else:
                    logits = nets[name](tg)
            probs[name][i] = logits.float().softmax(1)[0].cpu().numpy()
        if (i + 1) % 50 == 0:
            print(json.dumps({'done': i + 1, 'total': len(rows), 'sec': round(time.time() - start, 1)}),
                  flush=True)
    for name, path, size, dual in models:
        p = probs[name]
        cm = np.bincount(labels * 40 + p.argmax(1), minlength=1600).reshape(40, 40)
        tp = cm.diagonal()
        print(name, 'acc=%.2f f1=%.2f' % (100 * tp.sum() / len(labels),
              100 * np.mean(2 * tp / np.maximum(1, cm.sum(0) + cm.sum(1)))))
        np.savez_compressed(a.out / (name + '.npz'), probabilities=p, labels=labels,
                            sample_ids=np.array(ids))


if __name__ == '__main__':
    main()
