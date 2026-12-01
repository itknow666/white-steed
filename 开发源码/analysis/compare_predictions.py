"""比较两份预测 CSV：accuracy / macro F1 / 配对 bootstrap / McNemar。

标签来自 data/raw/<split>/manifest.json（不依赖任何预测文件）。
用于比较「旧提交 vs 新候选」是否真的更好，而不是被 466 段的抽样噪声骗了。

用法（在 开发源码 下）：
    .venv\\Scripts\\python.exe analysis\\compare_predictions.py ^
        --a ..\\validation.csv --b ..\\运行代码\\v7-reference.csv --split validation
"""
from __future__ import annotations

import argparse
import csv
import json
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "raw"
NUM_CLASSES = 40


def load_manifest_labels(split: str) -> dict[str, int]:
    manifest = json.loads((DATA / split / "manifest.json").read_text(encoding="utf-8"))
    return {s.get("sample_id", s["file"] + ".npy"): int(s["label"])
            for s in manifest["samples"] if isinstance(s.get("label"), int)}


def load_csv(path: Path) -> dict[str, int]:
    with path.open(encoding="utf-8") as source:
        return {row["sample_id"]: int(row["predicted_class"]) for row in csv.DictReader(source)}


def macro_f1(labels: np.ndarray, preds: np.ndarray) -> float:
    cm = np.bincount(labels * NUM_CLASSES + preds, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    tp = cm.diagonal()
    return float(np.mean(2 * tp / np.maximum(1, cm.sum(0) + cm.sum(1))) * 100)


def mcnemar(labels: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    a_right, b_right = a == labels, b == labels
    n01, n10 = int(np.sum(a_right & ~b_right)), int(np.sum(~a_right & b_right))
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = 2 * sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return n01, n10, min(1.0, p)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", type=Path, required=True, help="旧/基线预测 CSV")
    parser.add_argument("--b", type=Path, required=True, help="新候选预测 CSV")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--n-boot", type=int, default=5000)
    args = parser.parse_args()

    labels_map = load_manifest_labels(args.split)
    a_map, b_map = load_csv(args.a), load_csv(args.b)
    common = sorted(set(a_map) & set(b_map) & set(labels_map))
    ids = np.array(common)
    labels = np.array([labels_map[i] for i in common])
    a = np.array([a_map[i] for i in common])
    b = np.array([b_map[i] for i in common])

    acc_a, acc_b = float(np.mean(a == labels) * 100), float(np.mean(b == labels) * 100)
    f1_a, f1_b = macro_f1(labels, a), macro_f1(labels, b)
    n01, n10, p_mc = mcnemar(labels, b, a)

    rng = np.random.default_rng(42)
    deltas = np.empty(args.n_boot)
    for i in range(args.n_boot):
        idx = rng.integers(0, len(labels), len(labels))
        lab = labels[idx]
        deltas[i] = np.mean(b[idx] == lab) * 100 - np.mean(a[idx] == lab) * 100
    lo, hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    p_boot = float(min(1.0, 2 * min(np.mean(deltas <= 0), np.mean(deltas >= 0))))

    print(f"样本数 {len(ids)}（两份 CSV 与清单三方交集）")
    print(f"{'':14}{'accuracy':>10}{'macro F1':>10}")
    print(f"{'A 旧':14}{acc_a:10.2f}{f1_a:10.2f}")
    print(f"{'B 新':14}{acc_b:10.2f}{f1_b:10.2f}")
    print(f"{'差值 (B-A)':14}{acc_b - acc_a:+10.2f}{f1_b - f1_a:+10.2f}")
    print(f"\n配对 bootstrap：Δacc 95% CI [{lo:+.2f}, {hi:+.2f}]，p={p_boot:.4f}")
    print(f"McNemar：新对旧错 {n01} 条，旧对新错 {n10} 条，p={p_mc:.4g}")
    verdict = "显著" if (lo > 0 or hi < 0) else "不显著（CI 跨 0）"
    print(f"判读：{verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
