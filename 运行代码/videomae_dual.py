"""P2 双视角模型（全身 + 上半身，共享 VideoMAE ViT-S 主干 + 逐维门控融合）。

推理侧只需要 forward：两个视角各自过一次共享主干，再按门控逐维混合。
窗口算法必须与训练缓存（cache/v224u）完全一致，否则输入分布偏移。
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from videomae_model import VideoMAEEncoder, four_channels

UPPER_FRACTION = 0.55


def upper_window(boxes, w, h):
    """人框并集的上半部分 → 源图像素正方形窗口，归一化返回 [x0,y0,x1,y1]。

    与训练缓存生成脚本 make_upper_cache.py 的 upper_window 逐行一致。
    """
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


class DualViewClassifier(nn.Module):
    name = 'videomae2_s_dual'

    def __init__(self, pretrained=None, dropout=.5, drop_path=.1):
        super().__init__()
        net = VideoMAEEncoder(drop_path=drop_path)
        if pretrained:
            state = torch.load(pretrained, map_location='cpu', weights_only=False)
            state = state.get('module', state.get('model', state))
            state = {k: v.float() for k, v in state.items() if not k.startswith('head.')}
            net.load_state_dict(state, strict=False)
        net.patch_embed.proj = four_channels(net.patch_embed.proj)
        self.encoder, self.dim = net, net.num_features
        self.gate = nn.Sequential(nn.Linear(2 * self.dim, self.dim), nn.Sigmoid())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * self.dim, 40))
        mean, std = [.485, .456, .406], [.229, .224, .225]
        self.register_buffer('mean', torch.tensor(mean + [sum(mean) / 3]).view(1, 4, 1, 1, 1))
        self.register_buffer('std', torch.tensor(std + [sum(std) / 3]).view(1, 4, 1, 1, 1))

    def _enc(self, x):
        b, c, t, h, w = x.shape
        if (h, w) != (224, 224):
            x = F.interpolate(x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w),
                              size=(224, 224), mode='bilinear', align_corners=False)
            x = x.reshape(b, t, c, 224, 224).permute(0, 2, 1, 3, 4)
        return self.encoder(((x - self.mean) / self.std).contiguous())

    def forward(self, xg, xu):
        fg, fu = self._enc(xg), self._enc(xu)
        g = self.gate(torch.cat([fg, fu], 1))
        return self.head(torch.cat([g * fg, (1 - g) * fu], 1))
