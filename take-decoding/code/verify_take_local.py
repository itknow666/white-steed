"""本地端到端验证：v4 提交包 + take 结构化解码。

跑的是真正会提交的那条路径（YOLO 定位 → 读原始帧 → 三成员集成），
只是把逐段 argmax 换成「同一动作的多次拍摄先池化、再互异指派」。

一次跑完会把 466×40 的概率矩阵存下来，之后换解码参数不用重跑。
两种分组都算：
  clock  —— 只用帧文件名里的时钟与帧号（**提交时唯一能拿到的**）
  exact  —— 用 source_clip 的会话/次/轮（只在本机有真值时可用，作为上界参照）
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest

PAT = re.compile(r"_(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})\.(\d{3})_(\d+)\.", re.I)


def scan_clip(d: Path):
    """从一个样本目录读出 (起始时刻, 最小帧号)。"""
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


def recordings(clips, gap_drop=5):
    """帧号回落 = 新的一段录制。"""
    items = sorted(clips.items(), key=lambda kv: (kv[1]["subject"], kv[1]["t"] or 0, kv[0]))
    recs, cur, prev = [], [], None
    for sid, v in items:
        if v["t"] is None or v["fmin"] is None:
            continue
        if prev is not None and (v["subject"] != prev["subject"] or v["fmin"] < prev["fmin"] - gap_drop):
            recs.append(cur)
            cur = []
        cur.append(sid)
        prev = v
    if cur:
        recs.append(cur)
    return recs


def group_triples(recs, clips, tol=0):
    """同一被试内，连续三段录制且 clip 数相近 → 认为是同一个 take 的三轮。"""
    by_sub = defaultdict(list)
    for r in recs:
        by_sub[clips[r[0]]["subject"]].append(r)
    grp = defaultdict(list)
    for subj, rs in by_sub.items():
        i = 0
        while i + 2 < len(rs):
            triple = rs[i:i + 3]
            lens = [len(t) for t in triple]
            if max(lens) - min(lens) <= tol:
                for pos in range(min(lens)):
                    for t in triple:
                        grp[((subj, i), pos)].append(t[pos])
                i += 3
            else:
                i += 1
    return grp


def group_exact(clips):
    """用 source_clip 的 (会话, 次, 轮) 精确分组，只作上界参照。"""
    by = defaultdict(list)
    for sid, v in clips.items():
        if v.get("truth") is None:
            continue
        by[v["truth"][:3]].append((sid, v["truth"][3]))
    grp = defaultdict(list)
    for take, items in by.items():
        reps = defaultdict(list)
        for sid, rep in items:
            reps[rep].append(sid)
        for r in reps:
            reps[r].sort(key=lambda s: clips[s]["t"] or 0)
        for pos in range(min(len(v) for v in reps.values())):
            for r, lst in reps.items():
                grp[(take, pos)].append(lst[pos])
    return grp


def decode(prob, grp, use_distinct=True):
    ids = list(range(len(prob)))
    logp = np.log(np.clip(prob, 1e-9, 1.0))
    pred = prob.argmax(1).copy()
    changed = 0
    for key, members in grp.items():
        if len(members) < 2:
            continue
        pooled = np.stack([logp[m] for m in members]).mean(0)
        for m in members:
            pred[m] = pooled.argmax()
        changed += len(members)
    if use_distinct:
        takes = defaultdict(list)
        for key, members in grp.items():
            if len(members) >= 2:
                takes[key[0]].append((key[1], members))        for tkey, lst in takes.items():
            lst.sort()
            if len(lst) < 2:
                continue
            mat = np.stack([np.stack([logp[m] for m in lst[i][1]]).mean(0) for i in range(len(lst))])
            rows, cols = linear_sum_assignment(-mat)
            for r, c in zip(rows, cols):
                for m in lst[r][1]:
                    pred[m] = c
    return pred, changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--package', type=Path, required=True)
    ap.add_argument('--val-root', type=Path, required=True)
    ap.add_argument('--index', type=Path, required=True)
    ap.add_argument('--json-out', type=Path, required=True)
    ap.add_argument('--probs-out', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, default=None, help='含 source_clip 的 manifest（可选，用于 exact 参照）')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    sys.path.insert(0, str(a.package))
    from inference import Model

    cfg = json.loads((a.package / 'config.json').read_text(encoding='utf-8'))
    cfg['package_dir'] = str(a.package)
    cfg['weights_path'] = str(a.package / cfg['weights_file'])

    rows = list(csv.DictReader(a.index.open(encoding='utf-8')))
    rows.sort(key=lambda r: r['sample_id'])
    if a.limit:
        rows = rows[:a.limit]
    model = Model(cfg, a.device)
    print('parameters =', model.parameters, flush=True)

    truth = {}
    if a.manifest and a.manifest.exists():
        m = json.loads(a.manifest.read_text(encoding='utf-8'))
        for r in m['samples']:
            if r['split'] != 'validation':
                continue
            subj, rest = r['source_clip'].split('/')[1], r['source_clip'].split('/')[2]
            sess, take, rep = rest.split('-')
            truth[r['sample_id']] = (subj, sess, take, int(rep))
        print('source_clip 真值 %d 条（仅用于 exact 参照）' % len(truth), flush=True)

    clips, probs, labels, ids, times = {}, [], [], [], []
    t0 = time.time()
    for i, r in enumerate(rows):
        d = a.val_root / r['dir']
        if not d.is_dir():
            raise SystemExit('缺少样本目录：%s' % d)
        t, fmin = scan_clip(d)
        clips[r['sample_id']] = {'subject': r.get('subject', ''), 't': t, 'fmin': fmin,
                                 'truth': truth.get(r['sample_id'])}
        s = time.time()
        p = model.predict(d)
        times.append((time.time() - s) * 1000)
        probs.append(p)
        labels.append(int(r['label']))
        ids.append(r['sample_id'])
        if (i + 1) % 50 == 0:
            el = time.time() - t0
            print(json.dumps({'done': i + 1, 'total': len(rows), 'elapsed_sec': round(el, 1),
                              'eta_sec': round(el / (i + 1) * (len(rows) - i - 1), 1)}), flush=True)

    P = np.asarray(probs, dtype=np.float64)
    y = np.array(labels)
    np.savez_compressed(a.probs_out, probabilities=P, labels=y, sample_ids=np.array(ids),
                        subjects=np.array([clips[s]['subject'] for s in ids]),
                        times=np.array([clips[s]['t'] or 0 for s in ids]),
                        fmins=np.array([clips[s]['fmin'] or 0 for s in ids]))
    print('概率矩阵已存', a.probs_out, P.shape, flush=True)

    subj = np.array([clips[s]['subject'] for s in ids])
    idx_of = {s: i for i, s in enumerate(ids)}
    base = P.argmax(1)
    out = {'parameters': int(model.parameters), 'baseline_acc': float(100 * (base == y).mean()),
           'baseline_correct': int((base == y).sum()), 'total': int(len(y)),
           'latency_ms_p50': float(statistics.median(times)),
           'latency_ms_mean': float(np.mean(times))}
    print(json.dumps(out, indent=2))

    recs = recordings(clips)
    print('重建录制段 %d 段' % len(recs))
    variants = {}
    g_clock = group_triples(recs, clips, tol=0)
    groups = defaultdict(list)
    for key, members in g_clock.items():
        groups[key] = [idx_of[m] for m in members if m in idx_of]
    variants['clock'] = groups
    if truth:
        g_ex = group_exact(clips)
        groups_ex = defaultdict(list)
        for key, members in g_ex.items():
            groups_ex[key] = [idx_of[m] for m in members if m in idx_of]
        variants['exact'] = groups_ex

    for name, grp in variants.items():
        for distinct in (False, True):
            pred, changed = decode(P, grp, distinct)
            acc = 100 * (pred == y).mean()
            ok0, ok1 = base == y, pred == y
            fixed, broke = int((~ok0 & ok1).sum()), int((ok0 & ~ok1).sum())
            p = binomtest(min(fixed, broke), fixed + broke, .5).pvalue if fixed + broke else 1.0
            per = {s: round(100 * (pred[subj == s] == y[subj == s]).mean(), 2) for s in sorted(set(subj))}
            key = f'{name}{"+distinct" if distinct else ""}'
            out[key] = {'acc': float(acc), 'correct': int((pred == y).sum()), 'fixed': fixed,
                        'broke': broke, 'mcnemar_p': float(p), 'groups': len(grp), 'per_subject': per}
            print(f'{key:16s} {acc:6.2f}%  ({int((pred==y).sum())}/{len(y)})  '
                  f'+{fixed}/-{broke}  p={p:.4f}  {per}')
    a.json_out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print('写出', a.json_out)


if __name__ == '__main__':
    main()
