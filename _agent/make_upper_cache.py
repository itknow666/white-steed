"""从已缓存的人框（v224 manifest）派生第二个视角缓存，不重跑 YOLO。

两种视角：
  --view upper  人框上部 55% 的收紧正方形窗口（上半身/手部）
  --view global  原 1.4 倍人框窗口，只是换目标分辨率（用于补 192 相机缓存）

用法：
  python make_upper_cache.py --view global --output cache/v192 --size 192 --workers 48
  python make_upper_cache.py --view upper  --output cache/v224u --size 224 --workers 48
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('/root/autodl-tmp/work/开发源码')
import sys
sys.path.insert(0, str(ROOT / 'baseline'))
from depth_ir_io import read_directories  # noqa: E402

UPPER_FRACTION = 0.55
SIDE_SLACK = 0.85


def upper_window(boxes, w, h):
    """人框并集的上半部分 → 源图像素正方形窗口，归一化返回 [x0,y0,x1,y1]。"""
    if boxes:
        b = np.asarray(boxes, dtype=np.float64)
        x0, y0 = b[:, :2].min(0)
        x1, y1 = b[:, 2:].max(0)
    else:
        x0, y0, x1, y1 = 0., 0., float(w), float(h)
    pw, ph = x1 - x0, y1 - y0
    cy = y0 + UPPER_FRACTION * ph / 2.0
    side = max(UPPER_FRACTION * ph, 0.85 * pw) * 1.05
    side = min(side, float(min(w, h)))
    side = max(side, 0.30 * min(w, h))
    cx = (x0 + x1) / 2.0
    xa = min(max(cx - side / 2, 0.), w - side)
    ya = min(max(cy - side / 2, 0.), h - side)
    return [xa / w, ya / h, (xa + side) / w, (ya + side) / h]


def ir_window_from_paths(ir_dir):
    """YOLO 框不到人时的兜底框：IR 里人体最亮，用亮度分位数估框。

    与推理端的 `inference.ir_fallback_window` 逐行一致——训练缓存用同一个框，
    推理时就不会出现「训练看整帧、推理看裁剪」的分布不一致。
    """
    from PIL import Image
    from depth_ir_io import frame_paths, uniform_indices
    paths = frame_paths(Path(ir_dir))
    pixels = None
    for index in uniform_indices(len(paths), 4):
        with Image.open(paths[int(index)]) as image:
            value = np.asarray(image.convert('L'), dtype=np.float32) / 255.
        pixels = value if pixels is None else np.maximum(pixels, value)
    height, width = pixels.shape
    mask = pixels > max(0.35, float(np.percentile(pixels, 97)))
    if mask.sum() < 30:
        return None
    ys, xs = np.nonzero(mask)
    x0, x1 = np.percentile(xs, [3, 97])
    y0, y1 = np.percentile(ys, [3, 97])
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return crop_window_local([[x0, y0, x1, y1]], width, height)


def crop_window_local(boxes, w, h):
    """与 build_cache.crop_window 完全同一算法（1.4 倍正方形窗口）。"""
    b = np.asarray(boxes, dtype=np.float64)
    x0, y0 = b[:, :2].min(0)
    x1, y1 = b[:, 2:].max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(max(x1 - x0, y1 - y0) * 1.4, .35 * max(w, h))
    return [max(0, (cx - side / 2) / w), max(0, (cy - side / 2) / h),
            min(1, (cx + side / 2) / w), min(1, (cy + side / 2) / h)]


def worker(job):
    idx, sample, boxes, res, size, frames, view, crop, fallback = job
    if view == 'upper':
        win = upper_window(boxes, res[0], res[1])
    else:
        win = crop
        if win is None and fallback == 'ir':
            win = ir_window_from_paths(sample['ir_dir'])
    x = read_directories(Path(sample['depth_dir']), Path(sample['ir_dir']),
                         frames=frames, size=size, crop=win, depth_mode='color', include_ir=True)
    return idx, np.clip(np.rint(x * 255), 0, 255).astype(np.uint8), win


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source-manifest', type=Path, default=ROOT / 'cache/v224/manifest.json')
    p.add_argument('--train-manifest', type=Path, default=ROOT / 'runs/training-manifest.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--view', choices=['upper', 'global'], default='upper')
    p.add_argument('--fallback', choices=['none', 'ir'], default='none',
                   help='global 视角下，人物检测失败时用 IR 亮度框而不是整帧')
    p.add_argument('--size', type=int, default=192)
    p.add_argument('--frames', type=int, default=16)
    p.add_argument('--workers', type=int, default=48)
    p.add_argument('--preview', type=int, default=0)
    p.add_argument('--out-preview', type=Path, default=Path('/root/autodl-tmp/work/preview'))
    a = p.parse_args()

    src = json.loads(a.source_manifest.read_text(encoding='utf-8'))
    train = json.loads(a.train_manifest.read_text(encoding='utf-8'))
    by_id = {s['sample_id']: s for s in train['samples']}
    rows = src['samples']
    if any(r['sample_id'] not in by_id for r in rows):
        raise SystemExit('训练清单里缺少样本')
    no_box = sum(1 for r in rows if not r.get('detected_probe_boxes'))
    print('样本 %d，无检测框 %d' % (len(rows), no_box))

    if a.preview:
        a.out_preview.mkdir(parents=True, exist_ok=True)
        picks = [r for r in rows if r.get('detected_probe_boxes')][:a.preview]
        for k, r in enumerate(picks):
            s = by_id[r['sample_id']]
            w, h = r['source_resolution']['Depth_Color']
            up = upper_window(r['detected_probe_boxes'], w, h)
            gi = read_directories(Path(s['depth_dir']), Path(s['ir_dir']), frames=16, size=224,
                                  crop=r.get('crop'), depth_mode='color', include_ir=True)
            ui = read_directories(Path(s['depth_dir']), Path(s['ir_dir']), frames=16, size=224,
                                  crop=up, depth_mode='color', include_ir=True)
            mid = 8
            tile = np.concatenate([gi[:3, mid].transpose(1, 2, 0),
                                   np.repeat(gi[3:4, mid].transpose(1, 2, 0), 3, 2),
                                   ui[:3, mid].transpose(1, 2, 0),
                                   np.repeat(ui[3:4, mid].transpose(1, 2, 0), 3, 2)], axis=1)
            Image.fromarray((np.clip(tile, 0, 1) * 255).astype(np.uint8)).save(
                a.out_preview / ('preview-%02d-label%d.png' % (k, r['label'])))
        print('preview 写出到', a.out_preview)
        return

    if a.output.exists():
        raise SystemExit('输出已存在：%s' % a.output)
    a.output.mkdir(parents=True)
    ch = 4
    counts = {sp: sum(r['split'] == sp for r in rows) for sp in ('train', 'validation')}
    arrays = {sp: np.lib.format.open_memmap(a.output / (sp + '.npy'), mode='w+', dtype=np.uint8,
                                            shape=(counts[sp], ch, a.frames, a.size, a.size))
              for sp in counts}
    jobs, order = [], []
    for r in rows:
        s = by_id[r['sample_id']]
        jobs.append((len(order), s, r.get('detected_probe_boxes') or [],
                     r['source_resolution']['Depth_Color'], a.size, a.frames, a.view, r.get('crop'),
                     a.fallback))
        order.append(r)
    cursor = {sp: 0 for sp in counts}
    start = time.time()
    rows_out = [None] * len(order)
    with mp.get_context('fork').Pool(a.workers) as pool:
        for done, (idx, arr, win) in enumerate(pool.imap_unordered(worker, jobs, chunksize=4), 1):
            r = order[idx]
            sp = r['split']
            arrays[sp][cursor[sp]] = arr
            rows_out[idx] = dict(r, row=cursor[sp], crop=win, view=a.view, source_crop=r.get('crop'))
            cursor[sp] += 1
            if done % 500 == 0:
                print(json.dumps({'cached': done, 'total': len(jobs), 'sec': round(time.time() - start, 1)}),
                      flush=True)
    for ar in arrays.values():
        ar.flush()
    meta = {k: v for k, v in src.items() if k != 'samples'}
    meta.update(samples=rows_out, counts=counts, shape_per_sample=[ch, a.frames, a.size, a.size],
                view=a.view, upper_fraction=UPPER_FRACTION, side_slack=SIDE_SLACK,
                derived_from=str(a.source_manifest), cache_seconds=time.time() - start)
    (a.output / 'manifest.json').write_text(json.dumps(meta), encoding='utf-8')
    print('done', json.dumps({k: v for k, v in meta.items() if k not in ('samples',)}))


if __name__ == '__main__':
    main()
