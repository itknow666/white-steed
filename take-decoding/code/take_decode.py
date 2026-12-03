"""Take 结构化解码（拿 466 段验证集直接量）。

结构（全部来自文件名/manifest，不看标签）：
    source_clip = 类别/被试/会话-次-轮
    同一个 (被试, 会话, 次) = 一个 take；一个 take 是同一套动作重复 3 遍；
    轮 = 第三段（1/2/3），轮内按录制时间排序后的第 j 个 clip，
    在 3 个轮里是**同一个动作**。

所以一个动作在验证集里平均被拍了 3 次。模型逐 clip 打分时把这 3 次当独立样本，
等于放弃了 3 倍的证据。解码器把这 3 个后验合并。

三种合并强度：
    λ=0        逐 clip argmax（基线）
    0<λ<1      在 log 概率上做「自身 + 组均值」的凸组合
    λ=1        完全按组池化（等价于组内 3 个 clip 相加后的 argmax）

λ 用留一被试选（3 个被试），再报 pooled，避免在 466 段上挑参数。
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

BASE = Path(r"D:\scientific research\CNN\观行知意_第四轮模型与源码_20261027")
PANEL = BASE / "deliverables" / "round7-20261202" / "panel"
EXTRA = BASE / "deliverables" / "round7-20261202"
OUT = Path(__file__).resolve().parent

DEPLOYED = {"d43": .8, "v7s44": .1, "v10s44": .1}
LAMBDAS = [0.0, 0.25, 0.5, 0.65, 0.75, 0.85, 0.95, 1.0]


def structure():
    """sample_id -> (take_key, rep, time)。完全不使用标签。"""
    m = json.loads((BASE / "deliverables/v4/cloud-state/training-manifest.json").read_text(encoding="utf-8"))
    rows = [r for r in m["samples"] if r["split"] == "validation"]
    out = {}
    for r in rows:
        cls, subj, rest = r["source_clip"].split("/")
        sess, take, rep = rest.split("-")
        d = Path(r["ir_dir"]).parent.name
        ir = BASE / "开发源码" / "data" / "raw" / "validation" / d / "IR"
        t = None
        fs = sorted(ir.glob("*.png")) if ir.exists() else []
        if fs:
            # IR_2025-06-13_16-45-37.316_00000044.png
            s = fs[0].stem.split("_")
            try:
                t = datetime.strptime(f"{s[1]} {s[2]}", "%Y-%m-%d %H-%M-%S.%f").timestamp()
            except Exception:
                t = None
        out[r["sample_id"]] = {"dir": d, "take": (subj, sess, take), "rep": int(rep),
                               "t": t, "label": int(r["label"]), "subject": subj}
    return out


def groups(info):
    """把验证 clip 按 (take, 轮内位次) 分组：同组 = 同一动作的多次拍摄。"""
    by = defaultdict(list)
    for sid, v in info.items():
        by[v["take"]].append((sid, v))
    gid = {}
    order = []
    for take, items in by.items():
        reps = defaultdict(list)
        for sid, v in items:
            reps[v["rep"]].append((sid, v))
        # 轮内按录制时间排序，得到轮内位次
        for r, lst in reps.items():
            lst.sort(key=lambda x: (x[1]["t"] if x[1]["t"] is not None else 0, x[0]))
            for pos, (sid, v) in enumerate(lst):
                gid[sid] = (take, pos)
        order.append(take)
    grp = defaultdict(list)
    for sid, g in gid.items():
        grp[g].append(sid)
    return gid, grp


def logp_from(data, ids, key):
    p = np.clip(data[key], 1e-9, 1.0)
    return np.log(p)


def decode(logp, ids, gid, grp, lam):
    """λ 混合：score = (1-λ)·自身 + λ·(同组均值)。组内只有一个 clip 时退化为自身。"""
    out = {}
    for sid in ids:
        i = ids.index(sid) if False else None
    idx = {s: i for i, s in enumerate(ids)}
    for (take, pos), members in grp.items():
        members = [m for m in members if m in idx]
        if not members:
            continue
        stack = np.stack([logp[idx[m]] for m in members])
        mean = stack.mean(0)
        for m in members:
            own = logp[idx[m]]
            out[m] = (1 - lam) * own + lam * mean
    return out


def main():
    info = structure()
    gid, grp = groups(info)
    print(f"验证 clip {len(info)}；take {len({v['take'] for v in info.values()})}；"
          f"动作组 {len(grp)}；组大小分布 {sorted(__import__('collections').Counter(len(v) for v in grp.values()).items())}")

    data, ids, labels = {}, None, None
    for p in sorted(PANEL.glob("*.npz")):
        with np.load(p) as z:
            data[p.stem] = z["probabilities"].astype(np.float64)
            ids, labels = list(z["sample_ids"]), z["labels"]
    idx = {s: i for i, s in enumerate(ids)}
    # 用部署集的三成员
    base_p = sum(w * data[k] for k, w in DEPLOYED.items())
    logp = np.log(np.clip(base_p, 1e-9, 1.0))

    y = np.array([info[s]["label"] for s in ids])
    subj = np.array([info[s]["subject"] for s in ids])
    base_pred = base_p.argmax(1)
    print(f"\n基线（逐 clip argmax）: {(base_pred==y).sum()}/{len(y)} = {100*(base_pred==y).mean():.2f}%")
    for s in sorted(set(subj)):
        m = subj == s
        print(f"   {s:7s} {100*(base_pred[m]==y[m]).mean():6.2f}%  n={m.sum()}")

    # 结构一致性诊断（用真标签，仅诊断）
    agree = tot = 0
    for g, members in grp.items():
        if len(members) < 2:
            continue
        tot += 1
        if len({info[m]["label"] for m in members}) == 1:
            agree += 1
    print(f"\n结构诊断：{agree}/{tot} 个动作组在真标签上确实同标签 = {100*agree/max(1,tot):.1f}%")

    print("\nλ 扫描（全 466，只用作观察；选 λ 要走留一被试）")
    preds = {}
    for lam in LAMBDAS:
        sc = decode(logp, ids, gid, grp, lam)
        pred = np.empty(len(ids), dtype=int)
        for i, s in enumerate(ids):
            pred[i] = sc[s].argmax() if s in sc else base_pred[i]
        preds[lam] = pred
        print(f"  λ={lam:.2f}  {(pred==y).sum():3d}/{len(y)} = {100*(pred==y).mean():6.2f}%")

    print("\n留一被试选 λ（训练的两个被试上选，第三个被试上报）")
    tot_hit, tot_n = 0, 0
    for s in sorted(set(subj)):
        tr, te = subj != s, subj == s
        best = max(LAMBDAS, key=lambda lam: (preds[lam][tr] == y[tr]).mean())
        hit = int((preds[best][te] == y[te]).sum())
        tot_hit += hit
        tot_n += int(te.sum())
        print(f"  留出 {s:7s}: 选中 λ={best:.2f} → {(hit, int(te.sum()))} = {100*hit/te.sum():6.2f}%"
              f"   (基线 {100*(base_pred[te]==y[te]).mean():6.2f}%)")
    print(f"  pooled LOSO = {100*tot_hit/tot_n:.2f}%  ({tot_hit}/{tot_n})；"
          f"基线 pooled = {100*(base_pred==y).mean():.2f}%")

    # 上界：如果组内取「三票里只要有一票对就算对」
    hit_any = 0
    for (take, pos), members in grp.items():
        members = [m for m in members if m in idx]
        if not members:
            continue
        ok = any(base_pred[idx[m]] == y[idx[m]] for m in members)
        hit_any += ok * len(members)
    print(f"\n组内多数/任一中即算对的粗上界: {hit_any}/{len(y)} = {100*hit_any/len(y):.2f}%")

    (OUT / "decode_sweep.json").write_text(json.dumps({
        "baseline": float(100 * (base_pred == y).mean()),
        "sweep": {str(lam): float(100 * (preds[lam] == y).mean()) for lam in LAMBDAS},
        "loso_pooled": float(100 * tot_hit / tot_n),
        "n_clips": int(len(y)), "n_groups": len(grp),
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
