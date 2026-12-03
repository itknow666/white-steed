"""方法① 可部署版（修正版）：只用时钟 + 帧号重建「同一动作的多次拍摄」。

与上一版的差别：分组纯度算错了（把「同 take 同轮」当成同一组，实际同组的三段来自不同轮），
这里改成两个正确指标：
  take 纯度  —— 同组成员确实属于同一个 take（被试/会话/次）
  位次纯度  —— 同组成员在各自轮内的位次也相同，即真的是同一个动作
并分别报「只池化」和「池化 + 互异」，把两部分的贡献拆开。
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

BASE = Path(r"D:\scientific research\CNN\观行知意_第四轮模型与源码_20261027")
HERE = Path(__file__).resolve().parent
PANEL = BASE / "deliverables" / "round7-20261202" / "panel"
DEPLOYED = {"d43": .8, "v7s44": .1, "v10s44": .1}


def load_clock():
    rows = list(csv.DictReader((HERE / "val_clock.csv").open(encoding="utf-8")))
    out = {}
    for r in rows:
        if r["split"] != "validation" or not r["t_first"]:
            continue
        out[r["sample_id"]] = {"subject": r["subject"],
                               "t": datetime.strptime(r["t_first"], "%Y-%m-%d %H:%M:%S.%f").timestamp(),
                               "fmin": int(r["frame_min"])}
    return out


def truth():
    m = json.loads((BASE / "deliverables/v4/cloud-state/training-manifest.json").read_text(encoding="utf-8"))
    out = {}
    for r in m["samples"]:
        if r["split"] != "validation":
            continue
        subj, rest = r["source_clip"].split("/")[1], r["source_clip"].split("/")[2]
        sess, take, rep = rest.split("-")
        out[r["sample_id"]] = (subj, sess, take, int(rep))
    return out


def recordings(clock):
    items = sorted(clock.items(), key=lambda kv: (kv[1]["subject"], kv[1]["t"], kv[0]))
    recs, cur, prev = [], [], None
    for sid, v in items:
        if prev is not None and (v["subject"] != prev["subject"] or v["fmin"] < prev["fmin"] - 5):
            recs.append(cur)
            cur = []
        cur.append(sid)
        prev = v
    if cur:
        recs.append(cur)
    return recs


def group_recordings(recs, clock, tol):
    by_sub = defaultdict(list)
    for r in recs:
        by_sub[clock[r[0]]["subject"]].append(r)
    grp = defaultdict(list)
    for subj, rs in by_sub.items():
        i = 0
        while i + 2 < len(rs):
            triple = rs[i:i + 3]
            lens = [len(t) for t in triple]
            if max(lens) - min(lens) <= tol:
                for pos in range(min(lens)):
                    for t in triple:
                        grp[(subj, i, pos)].append(t[pos])
                i += 3
            else:
                i += 1
    return grp


def purity(grp, tru):
    tot = take_ok = rank_ok = 0
    for key, members in grp.items():
        if len(members) < 2:
            continue
        tot += 1
        t = [tru[m] for m in members if m in tru]
        if len(t) < 2:
            continue
        take_ok += len({x[:3] for x in t}) == 1
        rank_ok += len({x[:3] for x in t}) == 1 and len({x[3] for x in t}) == len(t)
    return tot, 100 * take_ok / max(1, tot), 100 * rank_ok / max(1, tot)


def main():
    clock, tru = load_clock(), truth()
    recs = recordings(clock)
    print(f"验证 clip {len(clock)}；重建录制段 {len(recs)}")

    z0 = np.load(PANEL / "d43.npz")
    all_ids, all_lab = list(z0["sample_ids"]), z0["labels"]
    keep = [i for i, s in enumerate(all_ids) if s in clock]
    ids = [all_ids[i] for i in keep]
    y = all_lab[keep]
    data = {}
    for p in sorted(PANEL.glob("*.npz")):
        with np.load(p) as z:
            data[p.stem] = z["probabilities"].astype(np.float64)[keep]
    base_p = sum(w * data[k] for k, w in DEPLOYED.items())
    base_pred = base_p.argmax(1)
    subj = np.array([clock[s]["subject"] for s in ids])
    idx = {s: i for i, s in enumerate(ids)}
    logp = np.log(np.clip(base_p, 1e-9, 1.))
    print(f"基线 {100*(base_pred==y).mean():.2f}%  ({int((base_pred==y).sum())}/{len(y)})")

    for tol in (0, 1):
        grp = group_recordings(recs, clock, tol)
        tot, tp, rp = purity(grp, tru)
        print(f"\ntol={tol}: 组 {tot}  take 纯度 {tp:.1f}%  位次纯度 {rp:.1f}%")
        for tau in (0.0, 0.5, 1.0):
            for distinct in (False, True):
                pred = base_pred.copy()
                for key, members in grp.items():
                    members = [m for m in members if m in idx]
                    if len(members) < 2:
                        continue
                    pooled = np.stack([logp[idx[m]] for m in members]).mean(0)
                    o = np.argsort(-pooled)
                    if pooled[o[0]] - pooled[o[1]] < tau:
                        continue
                    for m in members:
                        pred[idx[m]] = o[0]
                if distinct:
                    takes = defaultdict(list)
                    for (s2, gi, pos), mem in grp.items():
                        mem = [m for m in mem if m in idx]
                        if len(mem) >= 2:
                            takes[(s2, gi)].append((pos, mem))
                    for key, lst in takes.items():
                        lst.sort()
                        if len(lst) < 2:
                            continue
                        mat = np.stack([np.stack([logp[idx[m]] for m in lst[i][1]]).mean(0)
                                        for i in range(len(lst))])
                        rows, cols = linear_sum_assignment(-mat)
                        for r, c in zip(rows, cols):
                            for m in lst[r][1]:
                                pred[idx[m]] = c
                tag = "池化+互异" if distinct else "仅池化"
                per = "  ".join(f"{s}={100*(pred[subj==s]==y[subj==s]).mean():.1f}" for s in sorted(set(subj)))
                print(f"   tau={tau:.1f} {tag:6s} {100*(pred==y).mean():6.2f}%  "
                      f"({int((pred==y).sum())}/{len(y)})  [{per}]")


if __name__ == "__main__":
    main()
