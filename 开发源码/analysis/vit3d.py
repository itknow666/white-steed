"""重建 model(1).pt 的第二个分量：ViT-S/16 的 3D 化版本（22.09 M 参数）。

权重结构证据（与包内 video_swin.VideoSwin 完全不同，故不能用它加载）：
  encoder.patch_embed.proj.weight  (384, 4, 2, 16, 16)   Conv3d 三维 patch
  encoder.blocks.{0..11}           12 层扁平 block，dim=384
  encoder.blocks.N.attn.q_bias / v_bias                 老版 timm 的分离 q/v 偏置
  encoder.fc_norm.*                                     全局池化前的 LayerNorm
  无 pos_embed / cls_token                               → 位置编码与 class token 都不用
  head.1.weight (40, 384)

注意：当前 timm(1.0.31) 的 Attention 不再生成 q_bias/v_bias，
所以这里不依赖 timm 的 Block，自己实现同名的 Attention/Block，保证键名逐键对齐。
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    """与老版 timm 一致：qkv 无 bias，q/v 各带一个独立 bias，k 无 bias。"""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(dim))
        self.v_bias = nn.Parameter(torch.zeros(dim))
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        batch, tokens, dim = x.shape
        bias = torch.cat([self.q_bias, torch.zeros_like(self.q_bias), self.v_bias])
        qkv = F.linear(x, self.qkv.weight, bias).reshape(batch, tokens, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        out = (attn.softmax(dim=-1) @ v).transpose(1, 2).reshape(batch, tokens, dim)
        return self.proj(out)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, hidden: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, hidden)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class PatchEmbed3D(nn.Module):
    def __init__(self, in_chans: int = 4, embed_dim: int = 384, kernel=(2, 16, 16), stride=(2, 16, 16)):
        super().__init__()
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=kernel, stride=stride)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class Encoder(nn.Module):
    def __init__(self, dim=384, depth=12, num_heads=6, mlp_ratio=4.0):
        super().__init__()
        self.patch_embed = PatchEmbed3D(4, dim)
        self.blocks = nn.ModuleList([Block(dim, num_heads, int(dim * mlp_ratio)) for _ in range(depth)])
        self.fc_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        tokens = self.patch_embed(x)
        for block in self.blocks:
            tokens = block(tokens)
        return self.fc_norm(tokens).mean(dim=1)


class VideoViT3D(nn.Module):
    """与 video_swin.VideoSwin 同构的外壳（encoder + head + mean/std），可直接进融合。"""

    def __init__(self, dropout: float = 0.5):
        super().__init__()
        self.encoder = Encoder()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(384, 40))
        mean, std = [.485, .456, .406], [.229, .224, .225]
        self.register_buffer("mean", torch.tensor(mean + [sum(mean) / 3]).view(1, 4, 1, 1, 1))
        self.register_buffer("std", torch.tensor(std + [sum(std) / 3]).view(1, 4, 1, 1, 1))

    def forward(self, x):
        return self.head(self.encoder((x - self.mean) / self.std))


def load(weights: dict) -> tuple[VideoViT3D, dict]:
    model = VideoViT3D()
    target = model.state_dict()
    missing = [k for k in target if k not in weights]
    extra = [k for k in weights if k not in target]
    shape_bad = [k for k in target if k in weights and tuple(weights[k].shape) != tuple(target[k].shape)]
    if not missing and not extra and not shape_bad:
        model.load_state_dict(weights, strict=True)
    return model, {"missing": missing, "extra": extra, "shape_mismatch": shape_bad}
