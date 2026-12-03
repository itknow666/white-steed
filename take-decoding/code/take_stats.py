"""Take 结构解析 + 转移先验质量检查（正式解码器之前的第一步）。

为什么要先做这一步：take 解码只有在「训练集学到的动作顺序能迁移到验证被试」时才有用。
所以先用**真实标签**量一下转移先验的可迁移性——这是诊断，不是成绩。
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

BASE = Path(r"D:\scientific research\CNN\观行知意_第四轮模型与源码_20261027")
RAW = BASE / "开发源码" / "data" / "raw"
OUT = Path(__file__).resolve().parent

# 文件名里的录制时钟：IR_2025-06-13_16-45-37.316_00000044.png
PAT = re.compile(r"_(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})\.(\d{3})_(\d+)\.png$", re.I)
GAP = 180.0          # 同一被试、相邻 clip 起始时刻间隔超过这个秒数就切开
NCLASS = 40


def scan(split: str):
    """返回 (rows, takes)。rows 按时间排序；每个 take 是同一被试的连续录制。"""
    root = RAW / split
    subjects = {}
    labels = {}
    if split == "validation":
        meta = json.loads((BASE / "deliverables/round7-20261202/val_subjects.json").read_text(encoding="utf-8"))
        subjects = {r["sample_id"].replace(".npy", ""): r["subject"] for r in meta}
        labels = {r["sample_id"].replace(".npy", ""): r["label"] for r in meta}
    else:
        man = json.loads((BASE / "开发源码/runs/training-manifest.json").read_text(encoding="utf-8")) \
            if (BASE / "开发源码/runs/training-manifest.json").exists() else None
        if man:
            for r in man["samples"]:
                if r["split"] != "train":
                    continue
                sid = Path(r["ir_dir"]).parent.name
                subjects[sid] = r["subject"]
                labels[sid] = int(r["label"])

    rows = []
    for d in root.iterdir():
        if not d.is_dir():
            continue
        irs = sorted((d / "IR").glob("*.png"))
        if not irs:
            continue
        m = PAT.search(irs[0].name)
        if not m:
            continue
        ds, hh, mm, ss, ms, fn = m.groups()
        t = datetime.strptime(f"{ds} {hh}:{mm}:{ss}.{ms}", "%Y-%m-%d %H:%M:%S.%f")
        rows.append({"id": d.name, "t": t, "frames": len(irs),
                     "subject": subjects.get(d.name), "label": labels.get(d.name)})
    rows.sort(key=lambda r: (r["subject"] or "", r["t"], r["id"]))
    takes, cur = [], []
    for r in rows:
        if cur and (r["subject"] != cur[-1]["subject"]
                    or (r["t"] - cur[-1]["t"]).total_seconds() > GAP):
            takes.append(cur)
            cur = []
        cur.append(r)
    if cur:
        takes.append(cur)
    for i, t in enumerate(takes):
        for r in t:
            r["take"] = i
    return rows, takes


def main():
    train, train_takes = scan("train")
    val, val_takes = scan("validation")
    print(f"train clips={len(train)} takes={len(train_takes)}   val clips={len(val)} takes={len(val_takes)}")
    have_train_lbl = sum(1 for r in train if r["label"] is not None)
    print(f"train 带标签 {have_train_lbl}/{len(train)}；val 带标签 {sum(1 for r in val if r['label'] is not None)}/{len(val)}")
    if have_train_lbl == 0:
        print("!! 训练集没有标签，转移先验无法在训练集上拟合")
        return

    # ---- 训练集 bigram ----
    bigram = Counter()
    for t in train_takes:
        for a, b in zip(t, t[1:]):
            if a["label"] is not None and b["label"] is not None:
                bigram[(a["label"], b["label"])] += 1
    total = sum(bigram.values())
    print(f"\ntrain bigrams={total}  unique={len(bigram)}  (40x40={NCLASS*NCLASS})")
    # 目标标签在训练集里「只有一个后继」的比例：顺序越确定，先验越有用
    succ = defaultdict(set)
    for (a, b) in bigram:
        succ[a].add(b)
    single = sum(1 for a in range(NCLASS) if len(succ.get(a, ())) == 1)
    print(f"训练集里后继唯一的类别数：{single}/{NCLASS}；平均后继数 {sum(len(v) for v in succ.values())/max(1,len(succ)):.1f}")

    # ---- 验证集真实 bigram 有多少落在训练集支持集里 ----
    seen = matched = 0
    for t in val_takes:
        for a, b in zip(t, t[1:]):
            if a["label"] is None or b["label"] is None:
                continue
            seen += 1
            if (a["label"], b["label"]) in bigram:
                matched += 1
    print(f"\n验证集真实 bigram {seen} 个，其中 {matched} 个（{100*matched/max(1,seen):.1f}%）在训练集出现过")

    # ---- 自我对照：训练集内部的留一被试（3 个被试里的 2 个训 1 个测）----
    subs = sorted({r["subject"] for r in train if r["subject"]})
    print(f"训练集被试：{subs}")
    for held in subs:
        bg = Counter()
        for t in train_takes:
            if t and t[0]["subject"] == held:
                continue
            for a, b in zip(t, t[1:]):
                if a["label"] is not None and b["label"] is not None:
                    bg[(a["label"], b["label"])] += 1
        s = m = 0
        for t in train_takes:
            if not t or t[0]["subject"] != held:
                continue
            for a, b in zip(t, t[1:]):
                if a["label"] is None or b["label"] is None:
                    continue
                s += 1
                m += (a["label"], b["label"]) in bg
        print(f"  留出 {held}: bigram 命中 {m}/{s} = {100*m/max(1,s):.1f}%")

    # ---- take 内部标签结构：distinct 与 n 的关系 ----
    print("\ntake 结构（train / val）")
    for name, takes in (("train", train_takes), ("val", val_takes)):
        rows = []
        for t in takes:
            labs = [r["label"] for r in t if r["label"] is not None]
            if len(labs) >= 2:
                rows.append((len(labs), len(set(labs))))
        if not rows:
            continue
        allsame = sum(1 for n, d in rows if n == d)
        rep = sum(1 for n, d in rows if n > d)
        ratios = sorted(n / d for n, d in rows)
        print(f"  {name}: 有效 take {len(rows)}，全不重复 {allsame}，含重复 {rep}，"
              f"n/distinct 中位 {ratios[len(ratios)//2]:.2f}")

    (OUT / "take_tables.json").write_text(json.dumps({
        "gap_seconds": GAP,
        "train": [[{k: (v.isoformat() if k == 't' else v) for k, v in r.items()} for r in t] for t in train_takes],
        "validation": [[{k: (v.isoformat() if k == 't' else v) for k, v in r.items()} for r in t] for t in val_takes],
    }, ensure_ascii=False), encoding="utf-8")
    print(f"\n写出 {OUT/'take_tables.json'}")


if __name__ == "__main__":
    main()
