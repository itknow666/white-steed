"""离线复算：从 end-to-end 跑出来的 466×40 概率矩阵重放各种解码设置。

用法（不需要 GPU，秒级）：
    python tune_decode_offline.py verify-466-probs.npz
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest

PAT = re.compile(r"_(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})\.(\d{3})_(\d+)\.", re.I)
VAL = Path(r"D:\scientific research\CNN\观行知意_第四轮模型与源码_20261027\开发源码\data\raw\validation")


def scan_clip(d: Path):
    ir = d / "IR"
    fs = sorted(ir.glob("*.png")) if ir.exists() else []
    nums, t = [], None
    for f in fs:
        m = PAT.search(f.name)
        if not m:
            continue
        nums.append(int(m.group(6)))
        if t is None:
            ds, hh, mi, ss, ms, _ = m.groups()
            t = datetime.strptime(f"{ds} {hh}:{mi}:{ss}.{ms}", "%Y-%m-%d %H:%M:%S.%f").timestamp()
    return t, (min(nums) if nums else None)


def clips_from(npz):
    """从 sample_id 反查目录名（索引 CSV 里 dir 就是去掉 .npy 的 sample_id）。"""
    clips = {}
    for i, sid in enumerate(npz["sample_ids"]):
        d = VAL / str(sid).replace(".npy", "")
        t, fmin = scan_clip(d)
        clips[str(sid)] = {"subject": str(npz["subjects"][i]), "t": t or float(npz["times"][i]),
                           "fmin": fmin if fmin is not None else int(npz["fmins"][i])}
    return clips


def recordings(clips, drop=5):
    items = sorted(clips.items(), key=lambda kv: (kv[1]["subject"], kv[1]["t"] or 0, kv[0]))
    recs, cur, prev = [], [], None
    for sid, v in items:
        if v["t"] is None or v["fmin"] is None:
            continue
        if prev is not None and (v["subject"] != prev["subject"] or v["fmin"] < prev["fmin"] - drop):
            recs.append(cur)
            cur = []
        cur.append(sid)
        prev = v
    if cur:
        recs.append(cur)
    return recs


def group_triples(recs, clips, tol=0, gap_max=None):
    by_sub = defaultdict(list)
    for r in recs:
        by_sub[clips[r[0]]["subject"]].append(r)
    grp = defaultdict(list)
    for subj, rs in by_sub.items():
        i = 0
        while i + 2 < len(rs):
            triple = rs[i:i + 3]
            lens = [len(t) for t in triple]
            ok = max(lens) - min(lens) <= tol
            if ok and gap_max is not None:
                span = max(t[-1] and clips[t[-1]]["t"] or 0 for t in triple) - \
                       min(clips[t[0]]["t"] or 0 for t in triple)
                ok = span <= gap_max
            if ok:
                for pos in range(min(lens)):
                    for t in triple:
                        grp[((subj, i), pos)].append(t[pos])
                i += 3
            else:
                i += 1
    return grp


def decode(P, idx_map, grp, use_distinct=True, tau=0.0):
    logp = np.log(np.clip(P, 1e-9, 1.0))
    pred = P.argmax(1).copy()
    for key, members in grp.items():
        ms = [idx_map[m] for m in members if m in idx_map]
        if len(ms) < 2:
            continue
        pooled = np.stack([logp[m] for m in ms]).mean(0)
        o = np.argsort(-pooled)
        if pooled[o[0]] - pooled[o[1]] < tau:
            continue
        for m in ms:
            pred[m] = o[0]
    if use_distinct:
        takes = defaultdict(list)
        for key, members in grp.items():
            ms = [idx_map[m] for m in members if m in idx_map]
            if len(ms) >= 2:
                takes[key[0]].append((key[1], ms))
        for _, lst in takes.items():
            lst.sort()
            if len(lst) < 2:
                continue
            mat = np.stack([np.stack([logp[m] for m in lst[i][1]]).mean(0) for i in range(len(lst))])
            rows, cols = linear_sum_assignment(-mat)
            for r, c in zip(rows, cols):
                for m in lst[r][1]:
                    pred[m] = c
    return pred


def score(pred, y):
    ok = pred == y
    return 100 * ok.mean(), int(ok.sum())


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        Path(r"D:\scientific research\CNN\观行知意_第四轮模型与源码_20261027\deliverables\round9-20261203\v4-466-probs.npz")
    z = np.load(path)
    P = z["probabilities"].astype(np.float64)
    y = z["labels"]
    ids = [str(s) for s in z["sample_ids"]]
    idx_map = {s: i for i, s in enumerate(ids)}
    subj = np.array([str(s) for s in z["subjects"]])
    clips = clips_from(z)
    recs = recordings(clips)
    base = P.argmax(1)
    acc0, c0 = score(base, y)
    print(f"样本 {len(y)}；录制段 {len(recs)}")
    print(f"基线（端到端逐段 argmax） {acc0:.2f}%  ({c0}/{len(y)})")

    results = {}
    for tol in (0, 1):
        grp = group_triples(recs, clips, tol=tol)
        for distinct in (False, True):
            pred = decode(P, idx_map, grp, distinct)
            acc, c = score(pred, y)
            ok0, ok1 = base == y, pred == y
            fixed, broke = int((~ok0 & ok1).sum()), int((ok0 & ~ok1).sum())
            p = binomtest(min(fixed, broke), fixed + broke, .5).pvalue if fixed + broke else 1.0
            key = f"tol{tol}{'+distinct' if distinct else ''}"
            results[key] = {'acc': acc, 'correct': c, 'fixed': fixed, 'broke': broke, 'p': p}
            per = "  ".join(f"{s}={100*(pred[subj==s]==y[subj==s]).mean():.1f}" for s in sorted(set(subj)))
            print(f"  {key:14s} {acc:6.2f}%  ({c}/{len(y)})  +{fixed}/-{broke}  p={p:.4f}  [{per}]")

    out = Path(__file__).resolve().parent / 'offline-decode.json'
    out.write_text(json.dumps({'baseline': acc0, 'correct': c0, 'n': int(len(y)),
                               'variants': results}, ensure_ascii=False, indent=2), encoding='utf-8')
    print('写出', out)


if __name__ == '__main__':
    main()

