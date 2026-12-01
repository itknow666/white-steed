"""评测 model(1).pt 的第二个分量（ViT-S/16 3D 化），并可做与 R34 的融合扫描。

预处理完全复用赛事入口 inference.Model 的 `_paths_crop` / `_input`（YOLO 裁剪、帧采样、
归一化都一致），只是把网络换成 analysis/vit3d.py 重建的 VideoViT3D。

用法（在 开发源码 下）：
    .venv\\Scripts\\python.exe analysis\\eval_vit3d.py --size 192 --name vit-v1-466
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PKG = ROOT.parent / "运行代码"
DATA = ROOT / "data" / "raw"
OUT = HERE / "out"
NUM_CLASSES = 40

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PKG))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=ROOT.parent / "model(1).pt")
    parser.add_argument("--prefix", default="0", help="该分量在融合文件里的前缀")
    parser.add_argument("--size", type=int, default=192)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--crop-scale", type=float, default=1.4)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--name", default="")
    args = parser.parse_args()

    import vit3d
    from inference import Model as Pipeline

    full = torch.load(args.weights, map_location="cpu", weights_only=True)
    weight_part = {k[len(args.prefix) + 1:]: v for k, v in full.items() if k.startswith(args.prefix + ".")}
    model, report = vit3d.load(weight_part)
    if report["missing"] or report["extra"] or report["shape_mismatch"]:
        raise SystemExit(f"加载失败: {report}")
    model.eval()
    print(f"[eval_vit3d] ViT3D 严格加载通过，参数 {sum(p.numel() for p in model.parameters()):,}", flush=True)

    # 复用赛事入口的预处理（YOLO 裁剪 + 帧采样）。这里只借它的 _paths_crop/_input，
    # 网络本身不用，所以给一份能严格加载的纯 R34 权重（融合权重带前缀，会加载失败）。
    helper_weights = ROOT.parent / "runs" / "imported" / "r34-from-model1.pt"
    if not helper_weights.is_file():
        raise SystemExit(f"缺少预处理用的单模型权重 {helper_weights}（先跑提取脚本）")
    helper = Pipeline({
        "architecture": "r34", "channels": 4, "frames": args.frames, "size": args.size,
        "crop_scale": args.crop_scale, "person_crop": True, "flip_tta": False,
        "amp": True, "channels_last_3d": True, "detector_file": "yolo11n.pt",
        "weights_path": str(helper_weights), "package_dir": str(PKG),
    }, "cpu")

    split_dir = DATA / args.split
    manifest = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
    samples = [s for s in manifest["samples"] if isinstance(s.get("label"), int)]
    if args.limit:
        samples = samples[: args.limit]

    ids, labels, probs = [], [], []
    started = time.time()
    spec = {"frames": args.frames, "size": args.size}
    for index, sample in enumerate(samples, 1):
        path = (split_dir / sample["file"]).resolve()
        depth, ir, crop = helper._paths_crop(str(path))
        x = helper._input(depth, ir, crop, spec)
        tensor = torch.from_numpy(x).unsqueeze(0)
        with torch.inference_mode():
            logits = model(tensor).float().softmax(1)[0].numpy()
        if not np.isfinite(logits).all():
            raise SystemExit(f"非有限输出: {sample['file']}")
        ids.append(sample.get("sample_id", sample["file"] + ".npy"))
        labels.append(int(sample["label"]))
        probs.append(logits)
        if index % 25 == 0 or index == len(samples):
            elapsed = time.time() - started
            print(f"[eval_vit3d] {index}/{len(samples)}  {elapsed:.0f}s（{elapsed / index:.2f}s/段）", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    name = args.name or f"vit-v1-{args.size}"
    target = OUT / f"{name}.npz"
    np.savez_compressed(target, sample_id=np.array(ids, dtype=object),
                        label=np.array(labels, dtype=np.int64),
                        probs=np.vstack(probs), split=np.array(args.split))
    acc = float(np.mean(np.vstack(probs).argmax(1) == np.array(labels)))
    print(f"[eval_vit3d] 写入 {target}；accuracy {acc * 100:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
