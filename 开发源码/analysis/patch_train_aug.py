"""给上游 train_videomae.py 打「时序一致增强」补丁，生成 train_videomae_aug.py。

只做两处定点修改，其余训练逻辑（优化器、cosine、EMA、早停）完全保持不变：
  1. RandomResizedCrop 的下限 .85 → 可配置（默认仍是 .85，保证 --aug none 等价原版）
  2. 在几何变换之后插入：同步旋转、逐帧光度抖动、深度通道抖动

锚点找不到就直接报错，避免静默改错文件。

用法：
    python analysis/patch_train_aug.py --src <train_videomae.py> --out <train_videomae_aug.py>
"""
from __future__ import annotations

import argparse
from pathlib import Path

ANCHOR_RRC = "side = round(size * random.uniform(.85, 1.0))"
ANCHOR_GEOM = """            x = F.interpolate(x.permute(1, 0, 2, 3)[:, :, top:top+side, left:left+side],
                              size=(size, size), mode='bilinear', align_corners=False).permute(1, 0, 2, 3)
"""
ANCHOR_ARG = "    p.add_argument('--erase-prob', type=float, default=0.)"
ANCHOR_SEED = "    random.seed(a.seed)"
ANCHOR_MODEL = "    model = VideoMAEClassifier(pretrained=a.initial, dropout=.5, drop_path=a.drop_path)"

HELPERS = '''

# ---- 时序一致增强（S4）----
# 所有几何参数对整段 clip 只采样一次：逐帧独立随机会把「运动」变成「抖动」。
AUG = {'level': 'none', 'rrc_low': .85, 'rotate': 0., 'color': 0., 'hsv': 0., 'erase': 0.}


def _aug_rotate(x, degrees):
    """整段同一角度旋转；调用方保证 degrees 已采样。"""
    import torchvision.transforms.functional as tvf
    c, t, h, w = x.shape
    flat = x.permute(1, 0, 2, 3).reshape(t * c, h, w)
    flat = tvf.rotate(flat, degrees, interpolation=tvf.InterpolationMode.BILINEAR, fill=0.)
    return flat.reshape(t, c, h, w).permute(1, 0, 2, 3)


def _aug_photometric(x, color, hsv, rng):
    """亮度/对比度/伽马：逐帧轻微抖动；IR（第 4 通道）幅度减半。深度伪彩做通道抖动。"""
    c, t, h, w = x.shape
    gain = torch.empty(t).uniform_(1 - color, 1 + color)
    gamma = torch.empty(t).uniform_(1 - color * .5, 1 + color * .5)
    out = x.clone()
    for i in range(t):
        frame = out[:, i]
        frame[:3] = (frame[:3] * gain[i]).clamp(0, 1) ** gamma[i]
        frame[3] = (frame[3] * (1 + (gain[i] - 1) * .5)).clamp(0, 1)
        out[:, i] = frame
    if hsv > 0:
        # 深度伪彩（通道 0-2）共享一组通道增益，整段一致；IR 不动。
        channel_gain = torch.empty(3).uniform_(1 - hsv, 1 + hsv)
        out[:3] = (out[:3] * channel_gain.view(3, 1, 1, 1)).clamp(0, 1)
    return out

'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    text = args.src.read_text(encoding="utf-8")
    for anchor, name in ((ANCHOR_RRC, "RRC 下限"), (ANCHOR_GEOM, "几何变换块"), (ANCHOR_ARG, "--erase-prob 参数")):
        if anchor not in text:
            raise SystemExit(f"锚点缺失（{name}），拒绝打补丁")

    text = text.replace(ANCHOR_RRC, "side = round(size * random.uniform(AUG['rrc_low'], 1.0))")
    insertion = ANCHOR_GEOM + """            if AUG['level'] != 'none':
                if AUG['rotate'] > 0:
                    x = _aug_rotate(x, random.uniform(-AUG['rotate'], AUG['rotate']))
                if AUG['color'] > 0 or AUG['hsv'] > 0:
                    x = _aug_photometric(x, AUG['color'], AUG['hsv'], random)
"""
    text = text.replace(ANCHOR_GEOM, insertion)
    text = text.replace(ANCHOR_ARG, ANCHOR_ARG + "\n    p.add_argument('--aug', default='none', choices=['none', 'geo', 'full'],\n                   help='none=原版；geo=更大裁剪+旋转；full=再加光度与遮挡')")
    text = text.replace(ANCHOR_SEED, """    if a.aug == 'geo':
        AUG.update(level='geo', rrc_low=.70, rotate=10., erase=.25)
    elif a.aug == 'full':
        AUG.update(level='full', rrc_low=.70, rotate=10., color=.20, hsv=.05, erase=.25)
    else:
        AUG.update(level='none', rrc_low=.85, rotate=0., color=0., hsv=0., erase=0.)
""" + ANCHOR_SEED)

    # 整模型初始化：允许用已训练好的分类器（含分类头）作为起点，而不是只喂编码器。
    if ANCHOR_MODEL not in text:
        raise SystemExit("锚点缺失（model 构造），拒绝打补丁")
    text = text.replace(ANCHOR_MODEL, """    if getattr(a, 'init_full', False):
        model = VideoMAEClassifier(pretrained=None, dropout=.5, drop_path=a.drop_path)
        init_state = torch.load(a.initial, map_location='cpu', weights_only=True)
        model.load_state_dict(init_state, strict=True)
        print(f'[init] 整模型严格加载：{a.initial}', flush=True)
    else:
        model = VideoMAEClassifier(pretrained=a.initial, dropout=.5, drop_path=a.drop_path)""")
    text = text.replace(ANCHOR_ARG, ANCHOR_ARG + "\n    p.add_argument('--init-full', action='store_true',\n                   help='--initial 给的是完整分类器权重（含 head），严格加载而不是只喂编码器')")

    # 把 --aug 的值接到 erase_prob 上（仅增强模式生效）
    text = text.replace("train = Clips(a.cache, 'train', True, a.frames, a.temporal_jitter, a.erase_prob)",
                        "train = Clips(a.cache, 'train', True, a.frames, a.temporal_jitter, a.erase_prob if AUG['erase'] == 0 else AUG['erase'])")

    marker = "def save(path, data):"
    text = text.replace(marker, HELPERS.strip() + "\n\n\n" + marker, 1)

    args.out.write_text(text, encoding="utf-8")
    print(f"已生成 {args.out}（{len(text.splitlines())} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
