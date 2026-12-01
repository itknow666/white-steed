"""S3 参数平均：把三个 seed 的权重逐层平均（weight soup），并在原始图像上复验。

为什么不能只看缓存级概率：上游只对 seed42 做过原图复验，缓存级数字与提交链路之间
差着「YOLO 裁剪 + 帧解码」这一层，必须用原图再量一次才能写进报告。

产出：每次评估一份 40 维概率 npz（sample_id/label/probs）+ 控制台表格，
后续用 seed_ensemble.py 做融合与显著性检验。

用法（GPU 机器，在 开发源码 下）：
    python analysis/seed_raw_eval.py --seeds /root/autodl-tmp/work/seeds --device cuda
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


def build_config(weights: Path, size: int = 192) -> dict:
    return {
        "architecture": "videomae2_s", "channels": 4, "frames": 16, "size": size,
        "crop_scale": 1.4, "person_crop": True, "flip_tta": False, "amp": True,
        "channels_last_3d": False, "detector_file": "yolo11n.pt",
        "weights_path": str(weights), "package_dir": str(PKG.resolve()),
    }


def make_soup(paths: list[Path], out_path: Path) -> Path:
    """逐层平均三个 state_dict；只在 dtype 与形状完全一致时相加，避免静默错位。"""
    states = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    reference = states[0]
    soup = {}
    for key, value in reference.items():
        total = value.clone().float()
        for other in states[1:]:
            if key not in other:
                raise SystemExit(f"soup: 缺少 key {key}")
            if other[key].shape != value.shape:
                raise SystemExit(f"soup: 形状不一致 {key}")
            total += other[key].float()
        soup[key] = (total / len(states)).to(value.dtype)
    torch.save(soup, out_path)
    return out_path


def evaluate(weights: Path, name: str, split: str, device: str, limit: int) -> dict:
    sys.path.insert(0, str(PKG))
    from inference import Model

    split_dir = DATA / split
    manifest = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
    samples = [s for s in manifest["samples"] if isinstance(s.get("label"), int)]
    if limit:
        samples = samples[:limit]

    model = Model(build_config(weights), device)
    torch.set_grad_enabled(False)
    ids, labels, probs = [], [], []
    started = time.perf_counter()
    for index, sample in enumerate(samples, 1):
        scores = np.asarray(model.predict(str((split_dir / sample["file"]).resolve())), dtype=np.float64)
        if scores.shape != (NUM_CLASSES,):
            raise SystemExit(f"输出维度异常: {scores.shape}")
        ids.append(sample.get("sample_id", sample["file"] + ".npy"))
        labels.append(int(sample["label"]))
        probs.append(scores)
        if index % 50 == 0 or index == len(samples):
            elapsed = time.perf_counter() - started
            print(f"[{name}] {index}/{len(samples)}  {elapsed:.0f}s（{elapsed / index:.2f}s/段）", flush=True)

    labels_arr = np.array(labels, dtype=np.int64)
    probs_arr = np.vstack(probs)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", sample_id=np.array(ids, dtype=object),
                        label=labels_arr, probs=probs_arr)
    cm = np.bincount(labels_arr * NUM_CLASSES + probs_arr.argmax(1), minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    tp = cm.diagonal()
    return {"name": name,
            "accuracy": float(np.mean(probs_arr.argmax(1) == labels_arr) * 100),
            "macro_f1": float(np.mean(2 * tp / np.maximum(1, cm.sum(0) + cm.sum(1))) * 100),
            "seconds": time.perf_counter() - started}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    weights = [args.seeds / f"seed-{s}" / "best_ema.pt" for s in (42, 43, 44)]
    for path in weights:
        if not path.is_file():
            raise SystemExit(f"缺少权重 {path}")

    OUT.mkdir(parents=True, exist_ok=True)
    soup_path = OUT / "seed-soup.pt"
    if not soup_path.is_file():
        make_soup(weights, soup_path)
        print(f"[soup] 已生成 {soup_path}（{soup_path.stat().st_size / 2**20:.0f} MB）", flush=True)

    results = []
    for seed, path in zip((42, 43, 44), weights):
        results.append(evaluate(path, f"raw-seed{seed}", args.split, args.device, args.limit))
    results.append(evaluate(soup_path, "raw-soup", args.split, args.device, args.limit))

    print(f"\n{'模型':16}{'accuracy':>10}{'macro F1':>10}{'耗时(s)':>10}")
    for row in results:
        print(f"{row['name']:16}{row['accuracy']:10.2f}{row['macro_f1']:10.2f}{row['seconds']:10.1f}")
    (OUT / "seed-raw-eval.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n已写入 {OUT / 'seed-raw-eval.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
