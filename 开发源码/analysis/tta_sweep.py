"""S1 + S2：v7 概率导出、per-class 基础数据、TTA 精度-延迟扫描。

一次遍历同时产出：
  * 基线（单窗口）40 维概率 → 给 analysis/scoreboard.py 做 per-class 与 τ 扫描（S1）
  * 时间 TTA×3 / 翻转×2 / 时间+翻转×6 / 多片段×2 的精度与延迟（S2）

时间窗的实现方式：`read_frame_lists` 接收帧路径列表，因此把子区间路径传进去，
就能在不修改提交代码的前提下得到不同采样窗口。

用法（在 开发源码 下）：
    python analysis/tta_sweep.py --config config.json --device cuda
    python analysis/tta_sweep.py --limit 20          # 冒烟
"""
from __future__ import annotations

import argparse
import csv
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


def window(length: int, start_fraction: float, span_fraction: float) -> tuple[int, int]:
    """按比例取一段帧区间，至少 2 帧。"""
    span = max(2, int(round(length * span_fraction)))
    start = max(0, min(int(round(length * start_fraction)), length - span))
    return start, start + span


def view_windows(length: int, key: str) -> list[tuple[int, int]]:
    """返回该视角要用到的若干帧区间（已换算成具体下标）。"""
    thirds = 2.0 / 3.0
    if key == "base":
        return [window(length, 0.0, 1.0)]
    if key == "temp3":
        return [window(length, f, thirds) for f in (0.0, 1.0 / 6.0, 1.0 / 3.0)]
    if key == "multi2":
        return [window(length, 0.0, 0.5), window(length, 0.5, 0.5)]
    raise KeyError(key)


# (变体名, 帧区间键, 是否叠加翻转)
VARIANTS = [
    ("base", "base", False),
    ("temp3", "temp3", False),
    ("multi2", "multi2", False),
    ("flip2", "base", True),
    ("temp3_flip", "temp3", True),
    ("multi2_flip", "multi2", True),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--name", default="")
    args = parser.parse_args()

    sys.path.insert(0, str(PKG))
    from inference import Model

    config_path = PKG / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["weights_path"] = str((config_path.parent / config["weights_file"]).resolve())
    config["package_dir"] = str(config_path.parent.resolve())
    model = Model(config, args.device)
    torch.set_grad_enabled(False)   # _scores 没带 inference_mode，这里统一关掉梯度
    specs = config.get("components", []) or [config]
    weights = [float(s.get("weight", 1.0)) for s in specs]
    weight_sum = sum(weights)
    print(f"[tta] {args.config} → {[s.get('architecture') for s in specs]}，参数 {model.parameters:,}", flush=True)

    split_dir = DATA / args.split
    manifest = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
    samples = [s for s in manifest["samples"] if isinstance(s.get("label"), int)]
    if args.limit:
        samples = samples[: args.limit]

    ids, labels = [], []
    scores = {name: [] for name, _, _ in VARIANTS}
    forward_ms = {name: [] for name, _, _ in VARIANTS}
    prep_ms: list[float] = []

    started = time.perf_counter()
    for index, sample in enumerate(samples, 1):
        path = (split_dir / sample["file"]).resolve()
        t0 = time.perf_counter()
        depth, ir, crop = model._paths_crop(str(path))   # YOLO 只做一次，各视角共享
        prep_ms.append((time.perf_counter() - t0) * 1000)
        length = len(depth)

        for name, key, flip in VARIANTS:
            t0 = time.perf_counter()
            fused = None
            for classifier, spec, weight in zip(model.model, specs, weights):
                per_view = []
                for start, stop in view_windows(length, key):
                    x = model._input(depth[start:stop], ir[start:stop], crop, spec)
                    per_view.append(model._scores(classifier, x, flip))
                value = torch.stack(per_view).mean(0).float().cpu().numpy() * weight
                fused = value if fused is None else fused + value
            forward_ms[name].append((time.perf_counter() - t0) * 1000)
            scores[name].append(fused / weight_sum)

        ids.append(sample.get("sample_id", sample["file"] + ".npy"))
        labels.append(int(sample["label"]))
        if index % 25 == 0 or index == len(samples):
            elapsed = time.perf_counter() - started
            print(f"[tta] {index}/{len(samples)}  {elapsed:.0f}s（{elapsed / index:.2f}s/段）", flush=True)

    labels_arr = np.array(labels, dtype=np.int64)
    OUT.mkdir(parents=True, exist_ok=True)
    name = args.name or f"tta-{args.split}"
    np.savez_compressed(OUT / f"{name}-base.npz", sample_id=np.array(ids, dtype=object),
                        label=labels_arr, probs=np.stack(scores["base"]), split=np.array(args.split))
    # 各视角的概率都存下来：只比准确率无法判断 TTA 的增益是否超出抽样噪声。
    np.savez_compressed(OUT / f"{name}-variants.npz", sample_id=np.array(ids, dtype=object),
                        label=labels_arr, **{v: np.stack(scores[v]) for v in scores})

    rows = []
    for variant, key, flip in VARIANTS:
        probs = np.stack(scores[variant])
        preds = probs.argmax(1)
        cm = np.bincount(labels_arr * NUM_CLASSES + preds, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
        tp = cm.diagonal()
        f1 = float(np.mean(2 * tp / np.maximum(1, cm.sum(0) + cm.sum(1))) * 100)
        latency = np.array(forward_ms[variant])
        rows.append({
            "variant": variant,
            "accuracy": float(np.mean(preds == labels_arr) * 100),
            "macro_f1": f1,
            "forward_ms_p50": float(np.median(latency)),
            "forward_ms_p95": float(np.percentile(latency, 95)),
            "forwards_per_sample": len(view_windows(32, key)) * (2 if flip else 1),
        })

    base = rows[0]
    for row in rows:
        row["delta_accuracy"] = row["accuracy"] - base["accuracy"]
        row["latency_ratio"] = row["forward_ms_p50"] / base["forward_ms_p50"]

    payload = {"samples": len(ids), "config": args.config,
               "prep_ms_p50": float(np.median(prep_ms)), "variants": rows}
    (OUT / f"{name}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'方案':14}{'准确率':>9}{'Δacc':>8}{'macroF1':>9}{'p50ms':>8}{'延迟倍数':>10}")
    for row in rows:
        print(f"{row['variant']:14}{row['accuracy']:9.2f}{row['delta_accuracy']:+8.2f}"
              f"{row['macro_f1']:9.2f}{row['forward_ms_p50']:8.1f}{row['latency_ratio']:9.2f}x")
    print(f"\n预处理（YOLO+解码）p50 {np.median(prep_ms):.0f} ms/段")
    print(f"已写入 {OUT / name}.json 和 {name}-base.npz（概率给 scoreboard 用）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
