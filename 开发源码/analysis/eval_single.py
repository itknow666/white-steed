"""单模型评测：用赛事推理入口跑一个分量，输出与 analysis/scoreboard.py 兼容的概率文件。

用途：验证某个单模型权重（例如从融合权重里抽出来的 R34）在 466 段上的表现，
不训练、不碰提交目录。

用法（在 开发源码 下）：
    .venv\\Scripts\\python.exe analysis\\eval_single.py --weights runs\\imported\\r34-from-model1.pt --arch r34
    .venv\\Scripts\\python.exe analysis\\scoreboard.py report --probs analysis\\out\\r34-model1-466.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PKG = ROOT.parent / "运行代码"
DATA = ROOT / "data" / "raw"
OUT = HERE / "out"
NUM_CLASSES = 40

ARCH_DEFAULT = {"r34": (16, 128), "swin3dt": (16, 192)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--arch", default="r34", choices=("r34", "swin3dt"))
    parser.add_argument("--frames", type=int, default=0, help="默认按架构取（r34=16, swin3dt=16）")
    parser.add_argument("--size", type=int, default=0, help="默认按架构取（r34=128, swin3dt=192）")
    parser.add_argument("--crop-scale", type=float, default=1.4)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", default="")
    args = parser.parse_args()

    frames_default, size_default = ARCH_DEFAULT[args.arch]
    frames = args.frames or frames_default
    size = args.size or size_default

    split_dir = DATA / args.split
    manifest = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
    samples = [s for s in manifest["samples"] if isinstance(s.get("label"), int)]

    sys.path.insert(0, str(PKG))
    from inference import Model  # noqa: E402

    config = {
        "architecture": args.arch,
        "channels": 4,
        "frames": frames,
        "size": size,
        "crop_scale": args.crop_scale,
        "person_crop": True,
        "flip_tta": False,
        "amp": True,
        "channels_last_3d": True,
        "detector_file": "yolo11n.pt",
        "weights_path": str(Path(args.weights).resolve()),
        "package_dir": str(PKG.resolve()),
    }
    model = Model(config, args.device)
    print(f"[eval_single] {args.arch} @ {size}px, crop {args.crop_scale}, 参数 {model.parameters:,}", flush=True)

    ids, labels, probs = [], [], []
    started = time.time()
    for index, sample in enumerate(samples, 1):
        path = (split_dir / sample["file"]).resolve()
        scores = np.asarray(model.predict(str(path)), dtype=np.float64)
        if scores.shape != (NUM_CLASSES,):
            raise SystemExit(f"输出不是 {NUM_CLASSES} 维: {scores.shape}")
        ids.append(sample.get("sample_id", sample["file"] + ".npy"))
        labels.append(int(sample["label"]))
        probs.append(scores)
        if index % 50 == 0 or index == len(samples):
            elapsed = time.time() - started
            print(f"[eval_single] {index}/{len(samples)}  {elapsed:.0f}s（{elapsed / index:.2f}s/段）", flush=True)

    ids_arr = np.array(ids, dtype=object)
    labels_arr = np.array(labels, dtype=np.int64)
    probs_arr = np.vstack(probs)
    OUT.mkdir(parents=True, exist_ok=True)
    name = args.name or f"{args.arch}-{Path(args.weights).stem}"
    target = OUT / f"{name}.npz"
    np.savez_compressed(target, sample_id=ids_arr, label=labels_arr, probs=probs_arr, split=np.array(args.split))
    accuracy = float(np.mean(probs_arr.argmax(1) == labels_arr))
    print(f"[eval_single] 写入 {target}；accuracy {accuracy * 100:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
