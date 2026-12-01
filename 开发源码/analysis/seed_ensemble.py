"""S3：多 seed 集成的「概率平均」一支（不需要 GPU）。

三种做法分开比较：
  1. 单 seed：seed-42/43/44 各自的 466 段准确率（复现上游数字）
  2. 概率平均：三路 probabilities 逐样本平均后取 argmax
  3. 融合：VideoMAE(0.75) + R34(0.25)，分别用单 seed 与概率平均的 VideoMAE

注意口径：三份 seed NPZ 是**缓存级**预测（上游只对 seed42 做过原图复验），
R34 概率来自本机原图推理（r34-model1-466.npz）。跨来源比较时要在报告里注明。

用法（在 开发源码 下）：
    .venv\\Scripts\\python.exe analysis\\seed_ensemble.py --seeds ..\\.ssh-tools\\seeds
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


def macro_f1(labels: np.ndarray, preds: np.ndarray) -> float:
    cm = np.bincount(labels * NUM_CLASSES + preds, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    tp = cm.diagonal()
    return float(np.mean(2 * tp / np.maximum(1, cm.sum(0) + cm.sum(1))) * 100)


def paired(labels: np.ndarray, a: np.ndarray, b: np.ndarray, n_boot: int = 5000) -> dict:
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
    p_mc = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n)
    return {"delta_acc": float(np.mean(a == labels) * 100 - np.mean(b == labels) * 100),
            "ci95": [lo, hi], "mcnemar": [n01, n10, p_mc], "significant": lo > 0 or hi < 0}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=Path, required=True, help="含 seed-42/43/44 的目录")
    parser.add_argument("--r34", type=Path, default=OUT / "r34-model1-466.npz")
    parser.add_argument("--videomae-weight", type=float, default=0.75)
    args = parser.parse_args()

    probs, labels = {}, None
    for seed in (42, 43, 44):
        data = np.load(args.seeds / f"seed-{seed}" / "best_predictions.npz", allow_pickle=True)
        ids = [str(x) for x in data["sample_ids"]]
        if labels is None:
            base_ids = ids
            labels = data["labels"]
        elif ids != base_ids:
            raise SystemExit(f"seed-{seed} 的 sample_ids 顺序与 seed-42 不一致")
        probs[seed] = data["probabilities"].astype(np.float64)
        print(f"seed-{seed}: {np.mean(probs[seed].argmax(1) == labels) * 100:.2f}%  "
              f"F1 {macro_f1(labels, probs[seed].argmax(1)):.2f}")

    mean_prob = np.mean([probs[s] for s in (42, 43, 44)], axis=0)
    acc_mean = float(np.mean(mean_prob.argmax(1) == labels) * 100)
    print(f"概率平均（3 seed）: {acc_mean:.2f}%  F1 {macro_f1(labels, mean_prob.argmax(1)):.2f}")

    rows = []
    for seed in (42, 43, 44):
        rows.append({"variant": f"seed{seed}", "accuracy": float(np.mean(probs[seed].argmax(1) == labels) * 100),
                     "macro_f1": macro_f1(labels, probs[seed].argmax(1))})
    rows.append({"variant": "prob_mean", "accuracy": acc_mean, "macro_f1": macro_f1(labels, mean_prob.argmax(1))})

    # 融合：VideoMAE 0.75 + R34 0.25
    if args.r34.is_file():
        r34 = np.load(args.r34, allow_pickle=True)
        r34_ids = [str(x) for x in r34["sample_id"]]
        order = {sid: i for i, sid in enumerate(r34_ids)}
        if any(i not in order for i in base_ids):
            raise SystemExit("R34 概率与本批样本 ID 不完全重合")
        r34_probs = r34["probs"][[order[i] for i in base_ids]]
        w = args.videomae_weight
        fused = {}
        for seed in (42, 43, 44):
            fused[f"seed{seed}_fusion"] = w * probs[seed] + (1 - w) * r34_probs
        fused["prob_mean_fusion"] = w * mean_prob + (1 - w) * r34_probs
        print("\n融合（VideoMAE 0.75 + R34 0.25）:")
        for name, p in fused.items():
            acc = float(np.mean(p.argmax(1) == labels) * 100)
            print(f"  {name:18} {acc:6.2f}%  F1 {macro_f1(labels, p.argmax(1)):.2f}")
            rows.append({"variant": name, "accuracy": acc, "macro_f1": macro_f1(labels, p.argmax(1))})
        # 显著性：概率平均融合 vs seed42 融合
        stats = paired(labels, fused["prob_mean_fusion"].argmax(1), fused["seed42_fusion"].argmax(1))
        print(f"\n概率平均融合 vs seed42 融合：Δ={stats['delta_acc']:+.2f}  "
              f"CI [{stats['ci95'][0]:+.2f},{stats['ci95'][1]:+.2f}]  McNemar {stats['mcnemar'][0]}/{stats['mcnemar'][1]} "
              f"p={stats['mcnemar'][2]:.3f}  {'显著' if stats['significant'] else '不显著'}")
        rows.append({"variant": "prob_mean_vs_seed42", **stats})

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "seed-ensemble.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(OUT / "seed-prob-mean.npz", sample_id=np.array(base_ids, dtype=object),
                        label=labels, probs=mean_prob)
    print(f"\n已写入 {OUT / 'seed-ensemble.json'} 与 seed-prob-mean.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
