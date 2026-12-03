"""Take 解码 v2（修正版）：池化算子 × 互异约束，全部按留一被试选。

与 v1 的差别：
  * 互异指派改成返回「类别」而不是分数向量（v1 那版有 bug，把所有预测打成 0 类）；
  * 增加 soft 模式：只对「两个位次撞到同一个标签」的那些位次做重新指派，其余保持 argmax；
  * 选型统一走留一被试，不在 466 段上挑。
"""
from __future__ import annotations

import itertools
import json
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from take_decode import structure, groups, PANEL, DEPLOYED, OUT

LAMBDAS = [0.5, 0.65, 0.75, 0.85, 0.95, 1.0]
OPS = ("mean", "max", "lse")


def load():
    info = structure()
    _, grp = groups(info)
    data, ids = {}, None
    for p in sorted(PANEL.glob("*.npz")):
        with np.load(p) as z:
            data[p.stem] = z["probabilities"].astype(np.float64)
            ids = list(z["sample_ids"])
    return info, grp, data, ids


def blend(base_p, ids, grp, lam, op):
    """返回 sid -> 融合后的 log 分数向量。"""
    idx = {s: i for i, s in enumerate(ids)}
    logp = np.log(np.clip(base_p, 1e-9, 1.0))
    out = {}
    for _, members in grp.items():
        members = [m for m in members if m in idx]
        if not members:
            continue
        stack = np.stack([logp[idx[m]] for m in members])
        if op == "mean":
            agg = stack.mean(0)
        elif op == "max":
            agg = stack.max(0)
        else:
            mx = stack.max(0)
            agg = mx + np.log(np.exp(stack - mx).sum(0))
        for m in members:
            out[m] = (1 - lam) * logp[idx[m]] + lam * agg
    return out


def distinct_labels(score_map, grp, ids, mode):
    """take 内互异指派。返回 sid -> class(int)。

    mode='hard'：整 take 重解；'soft'：只动撞车的位次；'none'：不动。
    """
    idx = {s: i for i, s in enumerate(ids)}
    takes = defaultdict(list)
    for (take, pos), members in grp.items():
        members = [m for m in members if m in idx]
        if members:
            takes[take].append((pos, members))
    labels = {s: int(v.argmax()) for s, v in score_map.items()}
    if mode == "none":
        return labels
    for take, lst in takes.items():
        lst.sort()
        k = len(lst)
        if k < 2:
            continue
        mat = np.stack([score_map[lst[i][1][0]] for i in range(k)])      # k×40
        top = mat.argmax(1)
        if mode == "soft" and len(set(top)) == k:
            continue                                                     # 没撞车就不动
        rows, cols = linear_sum_assignment(-mat)
        for r, c in zip(rows, cols):
            for m in lst[r][1]:
                labels[m] = int(c)
    return labels


def predict(labels, base_pred, ids):
    return np.array([labels.get(s, base_pred[i]) for i, s in enumerate(ids)])


def main():
    info, grp, data, ids = load()
    y = np.array([info[s]["label"] for s in ids])
    subj = np.array([info[s]["subject"] for s in ids])
    base_p = sum(w * data[k] for k, w in DEPLOYED.items())
    base_pred = base_p.argmax(1)
    print(f"基线逐 clip argmax: {100*(base_pred==y).mean():.2f}%  ({int((base_pred==y).sum())}/{len(y)})")

    variants = {}
    for op, lam, mode in itertools.product(OPS, LAMBDAS, ("none", "soft", "hard")):
        sc = blend(base_p, ids, grp, lam, op)
        labels = distinct_labels(sc, grp, ids, mode)
        variants[(op, lam, mode)] = predict(labels, base_pred, ids)

    print("\n全 466 前 10（只观察，不选型）")
    for k, p in sorted(variants.items(), key=lambda kv: -(kv[1] == y).mean())[:10]:
        print(f"  {str(k):26s} {100*(p==y).mean():6.2f}%  ({int((p==y).sum())}/{len(y)})")

    print("\n留一被试选型")
    tot_hit = tot_n = 0
    picks = Counter()
    for s in sorted(set(subj)):
        tr, te = subj != s, subj == s
        best = max(variants, key=lambda k: (variants[k][tr] == y[tr]).mean())
        picks[str(best)] += 1
        hit = int((variants[best][te] == y[te]).sum())
        tot_hit += hit
        tot_n += int(te.sum())
        print(f"  留出 {s:7s}: {str(best):26s} → {100*hit/te.sum():6.2f}%  ({hit}/{int(te.sum())})"
              f"  基线 {100*(base_pred[te]==y[te]).mean():6.2f}%")
    print(f"  pooled LOSO = {100*tot_hit/tot_n:.2f}%  ({tot_hit}/{tot_n})   基线 {100*(base_pred==y).mean():.2f}%")

    print("\n不依赖验证集选型的固定方案")
    for key in (("mean", 1.0, "none"), ("mean", 1.0, "soft"), ("mean", 1.0, "hard"), ("lse", 0.85, "none")):
        p = variants[key]
        per = "  ".join(f"{s}={100*(p[subj==s]==y[subj==s]).mean():.2f}" for s in sorted(set(subj)))
        print(f"  {str(key):24s} {100*(p==y).mean():6.2f}%   [{per}]")

    (OUT / "decode_v2.json").write_text(json.dumps({
        "baseline": float(100 * (base_pred == y).mean()),
        "loso_pooled": float(100 * tot_hit / tot_n),
        "loso_picks": dict(picks),
        "fixed": {str(k): float(100 * (variants[k] == y).mean())
                  for k in (("mean", 1.0, "none"), ("mean", 1.0, "soft"),
                            ("mean", 1.0, "hard"), ("lse", 0.85, "none"))},
        "n_clips": int(len(y)),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出 {OUT/'decode_v2.json'}")


if __name__ == "__main__":
    main()
