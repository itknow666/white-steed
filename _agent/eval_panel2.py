"""通用面板评估：支持三种输入视角，并支持按模型分别指定**帧数**（P3 的 32 帧要用）。

  name=path:size:view[:frames]     view ∈ global / upper / dual，frames 缺省 16

每个样本按 (view, size, frames) 缓存解码结果，所有模型共享；输出 <name>.npz。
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
for sub in ('baseline', 'baseline/training', '运行代码', ''):
    sys.path.insert(0, str(P / sub) if sub else str(P))
from depth_ir_io import frame_paths, read_frame_lists, uniform_indices  # noqa: E402
from build_cache import crop_window  # noqa: E402
from videomae_model import VideoMAEClassifier  # noqa: E402
from train_dual import DualViewClassifier  # noqa: E402
from make_upper_cache import upper_window  # noqa: E402


def load_val():
    m = json.loads((P / 'runs/training-manifest.json').read_text(encoding='utf-8'))
    rows = [r for r in m['samples'] if r['split'] == 'validation']
    rows.sort(key=lambda r: r['sample_id'])
    return rows


def parse(spec):
    name, rest = spec.split('=', 1)
    parts = rest.split(':')
    path, size, view = parts[0], int(parts[1]), (parts[2] if len(parts) > 2 else 'global')
    frames = int(parts[3]) if len(parts) > 3 else 16
    if view not in ('global', 'upper', 'dual'):
        raise SystemExit('bad view: ' + view)
    if frames < 2:
        raise SystemExit('bad frames: %d' % frames)
    return name, Path(path), size, view, frames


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
    for name, path, size, view, frames in models:
        net = DualViewClassifier(pretrained=None, dropout=.5, drop_path=.1) if view == 'dual' \
            else VideoMAEClassifier(pretrained=None, dropout=.5, drop_path=.1)
        net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        net.to(a.device).eval().to(memory_format=torch.channels_last_3d)
        nets[name] = net
        print('loaded', name, view, 'frames', frames, sum(p.numel() for p in net.parameters()))

    probs = {n: np.zeros((len(rows), 40), dtype=np.float32) for n, _, _, _, _ in models}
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
        win_g = crop_window(boxes, w, h) if boxes else None
        win_u = upper_window(boxes, w, h) if boxes else [0., 0., 1., 1.]
        cache = {}

        def frame(view, size, frames):
            key = (view, size, frames)
            if key not in cache:
                cache[key] = read_frame_lists(
                    frame_paths(depth), frame_paths(ir), frames=frames, size=size,
                    crop=(win_u if view == 'upper' else win_g), depth_mode='color', include_ir=True)
            return cache[key]

        for name, _, size, view, frames in models:
            if view == 'dual':
                tg = torch.from_numpy(frame('global', size, frames)).unsqueeze(0).to(a.device)
                tu = torch.from_numpy(frame('upper', 224, frames)).unsqueeze(0).to(a.device)
                tg = tg.contiguous(memory_format=torch.channels_last_3d)
                tu = tu.contiguous(memory_format=torch.channels_last_3d)
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
                    logits = nets[name](tg, tu)
            else:
                t = torch.from_numpy(frame(view, size, frames)).unsqueeze(0).to(a.device)
                t = t.contiguous(memory_format=torch.channels_last_3d)
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
                    logits = nets[name](t)
            probs[name][i] = logits.float().softmax(1)[0].cpu().numpy()
        if (i + 1) % 50 == 0:
            print(json.dumps({'done': i + 1, 'total': len(rows), 'sec': round(time.time() - start, 1)}),
                  flush=True)

    for name, path, size, view, frames in models:
        p = probs[name]
        cm = np.bincount(labels * 40 + p.argmax(1), minlength=1600).reshape(40, 40)
        tp = cm.diagonal()
        acc = 100 * tp.sum() / len(labels)
        f1 = 100 * np.mean(2 * tp / np.maximum(1, cm.sum(0) + cm.sum(1)))
        print('%s acc=%.2f f1=%.2f' % (name, acc, f1), flush=True)
        np.savez_compressed(a.out / (name + '.npz'), probabilities=p, labels=labels,
                            sample_ids=np.array(ids))


if __name__ == '__main__':
    main()
