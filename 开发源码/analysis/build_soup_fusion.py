"""把 seed soup（VideoMAE 参数平均）与原融合权重里的 R34 拼成一个新融合文件。

保持 v7 的前缀约定：`0.` = videomae2_s，`1.` = r34（顺序由 config.json 的 components 决定，
这里按 architecture 名字定位，不硬编码下标）。

用法（在 开发源码 下）：
    python analysis/build_soup_fusion.py --soup analysis/out/seed-soup.pt --out ../运行代码/model-soup.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PKG = ROOT.parent / "运行代码"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--soup", type=Path, default=HERE / "out" / "seed-soup.pt")
    parser.add_argument("--base", type=Path, default=PKG / "model.pt")
    parser.add_argument("--out", type=Path, default=PKG / "model-soup.pt")
    args = parser.parse_args()

    config = json.loads((PKG / "config.json").read_text(encoding="utf-8"))
    architectures = [c["architecture"] for c in config["components"]]
    vm_index = architectures.index("videomae2_s")
    r34_index = architectures.index("r34")
    print(f"components={architectures} → videomae 前缀 '{vm_index}.'，r34 前缀 '{r34_index}.'")

    base = torch.load(args.base, map_location="cpu", weights_only=True)
    soup = torch.load(args.soup, map_location="cpu", weights_only=True)

    new = {k: v for k, v in base.items() if not k.startswith(f"{vm_index}.")}
    replaced = sum(1 for k in base if k.startswith(f"{vm_index}."))
    if replaced != len(soup):
        raise SystemExit(f"分量大小不一致：原 {replaced} 个张量，soup {len(soup)} 个")
    for key, value in soup.items():
        new[f"{vm_index}.{key}"] = value

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new, args.out)
    print(f"已写入 {args.out}（{args.out.stat().st_size / 2**20:.0f} MB，"
          f"{len(new)} 个张量，替换 {replaced} 个）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
