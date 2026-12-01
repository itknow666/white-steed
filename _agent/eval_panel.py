"""在 466 段公开验证集上，用「原始图像」管线（与提交推理完全一致）逐个模型导出概率。

为什么要重跑原始图像：缓存已经不在盘上（v7 的 192 缓存早前被删），
而且只有原始图像端到端跑出来的数字才是能写进报告的数字。

一次解码、多模型前向：同一 size 的模型共享同一批读进来的帧，避免重复解码。

用法：
  python eval_panel.py --models v7s42=/path/best_ema.pt:192 v9=/path/best_ema.pt:224 \
      --out panel/ --device cuda
输出：
  panel/<name>.npz  (probabilities, labels, sample_ids)  — 概率为 40 类 softmax 均值
  panel/index.json  (每个模型的 acc / macro_f1 / 参数)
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
from depth_ir_io import frame_paths, read_frame_lists, uniform_indices  # noqa: E402
from build_cache import crop_window  # noqa: E402
from videomae_model import VideoMAEClassifier  # noqa: E402


def load_val():
    m = json.loads((P / 'runs/training-manifest.json').read_text(encoding='utf-8'))
    rows = [r for r in m['samples'] if r['split'] == 'validation']
    rows.sort(key=lambda r: r['sample_id'])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True, help='name=path:size')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--batch', type=int, default=8)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    models = []
    for spec in a.models:
        name, rest = spec.split('=', 1)
        path, _, size = rest.rpartition(':')
        models.append((name, Path(path), int(size)))
    sizes = sorted({s for _, _, s in models})
    print('models:', [(n, s) for n, _, s in models], 'sizes', sizes)

    rows = load_val()
    if a.limit:
        rows = rows[:a.limit]
    labels = np.array([r['label'] for r in rows])
    ids = [r['sample_id'] for r in rows]

    from ultralytics import YOLO
    det = YOLO(str(P / '运行代码/yolo11n.pt'))
    detector_params = sum(x.numel() for x in det.model.parameters())

    nets = {}
    for name, path, size in models:
        net = VideoMAEClassifier(pretrained=None, dropout=.5, drop_path=.1)
        net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        net.to(a.device).eval()
        net.to(memory_format=torch.channels_last_3d)
        nets[name] = net
        print('loaded', name, 'params', sum(p.numel() for p in net.parameters()))

    probs = {n: np.zeros((len(rows), 40), dtype=np.float32) for n, _, _ in models}
    crops = {}
    start = time.time()
    for i, r in enumerate(rows):
        depth = Path(r['depth_dir'])
        ir = Path(r['ir_dir'])
        if r['sample_id'] not in crops:
            irs = frame_paths(ir)
            probes = [str(irs[int(k)]) for k in sorted(set(uniform_indices(len(irs), 8).tolist()))]
            boxes = []
            for res in det.predict(probes, classes=[0], conf=.25, imgsz=640, verbose=False, device=a.device):
                h, w = res.orig_shape
                if len(res.boxes):
                    boxes.append(res.boxes.xyxy[res.boxes.conf.argmax()].tolist())
            crops[r['sample_id']] = crop_window(boxes, w, h) if boxes else None
        win = crops[r['sample_id']]
        for size in sizes:
            x = read_frame_lists(frame_paths(depth), frame_paths(ir), frames=16, size=size,
                                 crop=win, depth_mode='color', include_ir=True)
            t = torch.from_numpy(x).unsqueeze(0).to(a.device).contiguous(memory_format=torch.channels_last_3d)
            for name, _, s in models:
                if s != size:
                    continue
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
                    logits = nets[name](t)
                probs[name][i] = logits.float().softmax(1)[0].cpu().numpy()
        if (i + 1) % 50 == 0:
            print(json.dumps({'done': i + 1, 'total': len(rows), 'sec': round(time.time() - start, 1)}), flush=True)

    def metrics(p):
        cm = np.bincount(labels * 40 + p.argmax(1), minlength=1600).reshape(40, 40)
        tp = cm.diagonal()
        return {'accuracy': float(100 * tp.sum() / len(labels)),
                'macro_f1': float(100 * np.mean(2 * tp / np.maximum(1, cm.sum(0) + cm.sum(1))))}

    index = {'samples': len(rows), 'detector_parameters': detector_params, 'models': {}}
    for name, path, size in models:
        m = metrics(probs[name])
        m.update(size=size, weights=str(path), parameters=sum(p.numel() for p in nets[name].parameters()))
        index['models'][name] = m
        np.savez_compressed(a.out / (name + '.npz'), probabilities=probs[name], labels=labels,
                            sample_ids=np.array(ids))
        print(name, json.dumps(m))
    (a.out / 'index.json').write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
