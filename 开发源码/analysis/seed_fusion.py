"""S3 收口：把原图复验的单模型概率与 R34 融合，并给出显著性。

输入：analysis/out/raw-seed{42,43,44}.npz、raw-soup.npz（seed_raw_eval.py 产出）、
      r34-model1-466.npz（本机原图推理）。
比较：单 seed 融合 / soup 融合 / 三路概率平均融合，全部相对 seed42 融合（当前提交）。

用法（在 开发源码 下）：
    .venv\\Scripts\\python.exe analysis\\seed_fusion.py
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

NUM_CLASSES = 40
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"


def macro_f1(labels, preds):
    cm = np.bincount(labels * NUM_CLASSES + preds, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    tp = cm.diagonal()
    return float(np.mean(2 * tp / np.maximum(1, cm.sum(0) + cm.sum(1))) * 100)


def paired(labels, a, b, n_boot=5000):
    rng = np.random.default_rng(42)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(labels), len(labels))
        lab = labels[idx]
        deltas[i] = np.mean(a[idx] == lab) * 100 - np.mean(b[idx] == lab) * 100
    lo, hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    a_right, b_right = a == labels, b == labels
    n01, n10 = int(np.sum(a_right & ~b_right)), int(np.sum(~a_right & b_right))
    n = n01 + n10
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n)
    return {"delta_acc": float(np.mean(a == labels) * 100 - np.mean(b == labels) * 100),
            "ci95": [lo, hi], "mcnemar": [n01, n10, p], "significant": lo > 0 or hi < 0}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--w", type=float, default=0.75, help="VideoMAE 权重")
    args = parser.parse_args()

    r34 = np.load(OUT / "r34-model1-466.npz", allow_pickle=True)
    ids = [str(x) for x in r34["sample_id"]]
    order = {sid: i for i, sid in enumerate(ids)}
    labels = r34["label"]

    vm = {}
    for name in ("raw-seed42", "raw-seed43", "raw-seed44", "raw-soup"):
        d = np.load(OUT / f"{name}.npz", allow_pickle=True)
        local = {str(s): i for i, s in enumerate(d["sample_id"])}
        idx = [local[s] for s in ids]
        vm[name] = d["probs"][idx]
    vm["raw-probmean"] = np.mean([vm["raw-seed42"], vm["raw-seed43"], vm["raw-seed44"]], axis=0)

    fused = {name: args.w * p + (1 - args.w) * r34["probs"] for name, p in vm.items()}
    base = fused["raw-seed42"].argmax(1)

    rows = []
    print(f"{'方案':18}{'accuracy':>10}{'macroF1':>10}{'Δacc':>8}{'95% CI':>18}{'McNemar':>11}{'p':>8}")
    for name, p in fused.items():
        preds = p.argmax(1)
        acc = float(np.mean(preds == labels) * 100)
        f1 = macro_f1(labels, preds)
        if name == "raw-seed42":
            print(f"{name:18}{acc:10.2f}{f1:10.2f}{'—':>8}{'—':>18}{'—':>11}{'—':>8}")
            rows.append({"variant": name, "accuracy": acc, "macro_f1": f1})
            continue
        st = paired(labels, preds, base)
        print(f"{name:18}{acc:10.2f}{f1:10.2f}{st['delta_acc']:+8.2f}"
              f"{f'[{st['ci95'][0]:+.2f},{st['ci95'][1]:+.2f}]':>18}"
              f"{f'{st['mcnemar'][0]}/{st['mcnemar'][1]}':>11}{st['mcnemar'][2]:8.3f}"
              f"  {'显著' if st['significant'] else '不显著'}")
        rows.append({"variant": name, "accuracy": acc, "macro_f1": f1, **st})

    (OUT / "seed-fusion.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(OUT / "seed-fusion-probs.npz", label=labels,
                        **{k: v for k, v in fused.items()})
    print(f"\n已写入 {OUT / 'seed-fusion.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
