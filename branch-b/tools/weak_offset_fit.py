"""在全部验证集上拟合弱类 logit 偏移，输出可直接写入 config.json 的 JSON。
（留一人物交叉验证的收益估计见 weak_threshold.py：acc ±0，F1 +1.01）

用法：
    python /root/autodl-tmp/weak_offset_fit.py
"""
import glob
import json

import numpy as np

WEAK = [25, 24, 26, 35, 19, 18]
ENSEMBLE_NPZ = [
    "/root/autodl-tmp/runs_071/v9-base224/best_predictions.npz",
    "/root/autodl-tmp/runs_071/s5-224-s42/best_predictions.npz",
    "/root/autodl-tmp/runs_cp0/best_predictions.npz",
]
GRID = np.arange(-2.0, 2.01, 0.25)


def macro_f1(y, pred, n=40):
    out = []
    for c in range(n):
        tp = int(np.sum((pred == c) & (y == c)))
        fp = int(np.sum((pred == c) & (y != c)))
        fn = int(np.sum((pred != c) & (y == c)))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        out.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(out))


def apply(logp, offsets):
    adj = logp.copy()
    for c, off in offsets.items():
        if off:
            adj[:, c] += off
    return adj.argmax(1)


def main():
    manifest = json.load(open(glob.glob("/root/autodl-tmp/work/*/cache/v224/manifest.json")[0], encoding="utf-8"))
    _ = [r for r in manifest["samples"] if r["split"] == "validation"]

    d0 = np.load(ENSEMBLE_NPZ[0], allow_pickle=True)
    ids = [str(s) for s in d0["sample_ids"]]
    probs = np.zeros((len(ids), 40))
    for path in ENSEMBLE_NPZ:
        dd = np.load(path, allow_pickle=True)
        m = {str(s): i for i, s in enumerate(dd["sample_ids"])}
        probs += dd["probabilities"][[m[s] for s in ids]]
    probs /= len(ENSEMBLE_NPZ)
    logp = np.log(np.clip(probs, 1e-9, 1.0))
    y = d0["labels"].astype(int)

    offsets = {c: 0.0 for c in WEAK}
    best = macro_f1(y, logp.argmax(1))
    for _ in range(2):
        for c in WEAK:
            keep = offsets[c]
            for delta in GRID:
                offsets[c] = float(delta)
                f1 = macro_f1(y, apply(logp, offsets))
                if f1 > best + 1e-6:
                    best, keep = f1, float(delta)
            offsets[c] = keep

    print(f"全集基线 F1 {macro_f1(y, logp.argmax(1)):.4f} -> 加偏移后 {best:.4f}")
    print(f"acc {np.mean(logp.argmax(1) == y):.4f} -> {np.mean(apply(logp, offsets) == y):.4f}")
    print("\n写入 config.json 的内容：")
    print(json.dumps({"class_offsets": {str(c): round(offsets[c], 2) for c in WEAK if offsets[c]}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
