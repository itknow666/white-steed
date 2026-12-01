#!/usr/bin/env bash
# 目视检查 IR 兜底框是否正确：把 4 段无检测框样本的 IR 首帧整帧 + 框内裁剪并排存图。
set -u
V=/root/autodl-tmp/work/venv/bin/python
cd /root/autodl-tmp/work/开发源码
$V - <<'PY'
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, '/root/autodl-tmp/work/开发源码')
sys.path.insert(0, '/root/autodl-tmp/work/开发源码/baseline')
from make_upper_cache import ir_window_from_paths
from depth_ir_io import frame_paths

man = json.load(open('runs/training-manifest.json', encoding='utf-8'))
cache = json.load(open('cache/v224/manifest.json', encoding='utf-8'))
by_id = {s['sample_id']: s for s in man['samples']}
nobox = [r for r in cache['samples'] if r.get('crop') is None]
out = Path('/root/autodl-tmp/work/nobox_check'); out.mkdir(exist_ok=True)
tiles = []
for i, r in enumerate(nobox[:4]):
    s = by_id[r['sample_id']]
    paths = frame_paths(s['ir_dir'])
    with Image.open(paths[len(paths) // 2]) as im:
        gray = im.convert('L')
    w, h = gray.size
    win = ir_window_from_paths(s['ir_dir'])
    full = gray.convert('RGB').resize((224, 224))
    d = ImageDraw.Draw(full)
    if win:
        d.rectangle([win[0] * 224, win[1] * 224, win[2] * 224, win[3] * 224], outline=(255, 0, 0), width=3)
    crop = gray.crop((round(win[0] * w), round(win[1] * h), round(win[2] * w), round(win[3] * h))).resize((224, 224)).convert('RGB') if win else Image.new('RGB', (224, 224))
    tiles.append(np.concatenate([np.asarray(full), np.asarray(crop)], axis=1))
Image.fromarray(np.concatenate(tiles, axis=0)).save(out / 'nobox.png')
print('写出', out / 'nobox.png', '样本数', len(tiles))
PY
date '+%H:%M'
