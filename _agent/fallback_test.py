"""P0 的可执行结论：YOLO 没检测到人的样本，用 IR 亮度当兜底框。

审计发现：验证集 20 段「人物检测失败」的样本错误率 80.0%，其余 22.4%。
这些样本当前是「整帧」喂给模型，人只占很小一块。IR 里人体最亮，可以直接框出来。

本脚本只在这 20 段上对比三种兜底：
  A 整帧（现状） / B 中心 70% 裁剪 / C IR 亮度分位数框（1.4 倍外扩，与训练同一算法）
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

P = Path('/root/autodl-tmp/work/开发源码')
PKG = Path('/root/autodl-tmp/work/pkg_v4')
sys.path.insert(0, str(P / 'baseline'))
sys.path.insert(0, str(PKG))
from depth_ir_io import frame_paths, read_frame_lists, uniform_indices  # noqa: E402
from build_cache import crop_window  # noqa: E402


def ir_window(ir_paths, scale=1.4):
    """用 IR 亮度分位数估计人体框，再走与训练完全一致的 crop_window。"""
    img = None
    for idx in uniform_indices(len(ir_paths), 4):
        from PIL import Image
        with Image.open(ir_paths[int(idx)]) as im:
            a = np.asarray(im.convert('L'), dtype=np.float32) / 255.
        img = a if img is None else np.maximum(img, a)
    h, w = img.shape
    thr = max(0.35, float(np.percentile(img, 97)))
    m = img > thr
    if m.sum() < 30:
        return None
    ys, xs = np.nonzero(m)
    x0, x1 = np.percentile(xs, [3, 97])
    y0, y1 = np.percentile(ys, [3, 97])
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return crop_window([[x0, y0, x1, y1]], w, h)


def main():
    from inference import Model
    man = json.loads((P / 'runs/training-manifest.json').read_text(encoding='utf-8'))
    cache = json.loads((P / 'cache/v224/manifest.json').read_text(encoding='utf-8'))
    none_ids = {r['sample_id'] for r in cache['samples']
                if r['split'] == 'validation' and r.get('crop') is None}
    rows = [r for r in man['samples'] if r['split'] == 'validation' and r['sample_id'] in none_ids]
    rows.sort(key=lambda r: r['sample_id'])
    print('无检测框的验证样本：%d 段' % len(rows))

    model = Model(json.loads((PKG / 'config.json').read_text()) |
                  {'package_dir': str(PKG), 'weights_path': str(PKG / 'model.pt')}, 'cuda')
    result = {'A': [], 'B': [], 'C': []}
    from PIL import Image
    for r in rows:
        depth, ir = Path(r['depth_dir']), Path(r['ir_dir'])
        irs = frame_paths(ir)
        win_c = ir_window(irs)
        with Image.open(frame_paths(depth)[0]) as im:
            w0, h0 = im.size

        def patch(win, d=depth, i=ir, w=w0, h=h0):
            # 覆盖人物定位：直接把要测的窗口当成唯一裁剪窗口，boxes 置空
            return lambda sample_path=None, all_scales=False: (frame_paths(d), frame_paths(i),
                                                               {1.4: win}, [], (w, h))
        for tag, win in (('A', None), ('B', [0.15, 0.15, 0.85, 0.85]), ('C', win_c)):
            model._paths_crop = patch(win)
            prob = model.predict(depth.parent)
            result[tag].append(int(np.argmax(np.asarray(prob))))
    y = np.array([r['label'] for r in rows])
    for tag in 'ABC':
        p = np.array(result[tag])
        print('%s: 正确 %2d/%2d = %.0f%%' % (tag, (p == y).sum(), len(y), 100 * (p == y).mean()))
        print('   ', ' '.join('%+d' % (0 if a == b else (1 if b == y[i] else -1))
                              for i, (a, b) in enumerate(zip([0] * len(y), p))))
    a, c = np.array(result['A']), np.array(result['C'])
    print('\nA→C 变化：变对 %d，变错 %d' % (((a != y) & (c == y)).sum(), ((a == y) & (c != y)).sum()))
    json.dump({'n': len(y), **{t: int((np.array(result[t]) == y).sum()) for t in 'ABC'}},
              open('/root/autodl-tmp/work/pkg_v4/fallback_test.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
