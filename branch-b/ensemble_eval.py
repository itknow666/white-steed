"""集成评估：把多个 best_predictions.npz 的概率平均，报 acc / macro F1。

用法（参数可以是 run 目录，也可以直接给 npz 文件）：
    python ensemble_eval.py v9-base224 s5-224-s42 s5-224-s43 v12-s44

输出：
  1) 每个单模型的 acc / macro F1
  2) 每个成员数量（1/2/3/4…）下的最优组合
  3) 最优组合 vs 最好单模型的配对 bootstrap 置信区间
  4) 最优组合的逐类 recall 变化
"""
import sys
import itertools
from pathlib import Path

import numpy as np

CLASSES = ["Wash_face", "Brush_teeth", "Comb_hair", "Take_off_clothes", "Wipe_hands", "Put_on_clothes",
           "Drink_water", "Eat_food", "Take_and_use_tableware", "Pour_drinks", "Stir_drinks", "Peel_fruits",
           "Sweep_the_floor", "Mop_the_floor", "Wipe_bowls", "Wipe_windows_and_tables", "Fold_clothes",
           "Tap_the_keyboard", "Write", "Make_a_phone_call", "Check_the_time", "Read_documents", "Turn_pages",
           "Listen_to_music_with_headphones", "Use_a_mobile_phone", "Watch_TV", "Play_games", "Take_a_selfie",
           "Jog_in_place", "Do_squats", "Do_jumping_jacks", "Do_stretching_exercises", "Stand_up", "Lie_down",
           "Sit_down", "Do_lunges", "Walk", "Take_medicine", "Massage_oneself", "Take_body_temperature"]


def npz_path(arg):
    p = Path(arg)
    return p / "best_predictions.npz" if p.is_dir() else p


def load(arg):
    d = np.load(npz_path(arg), allow_pickle=True)
    return (np.asarray(d["probabilities"], dtype=np.float64),
            np.asarray(d["labels"], dtype=int),
            [str(s) for s in d["sample_ids"]])


def macro_f1(y, p, n=40):
    out = []
    for c in range(n):
        tp, fp, fn = np.sum((p == c) & (y == c)), np.sum((p == c) & (y != c)), np.sum((p != c) & (y == c))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        out.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(out))


def score(probs, labels):
    pred = probs.argmax(1)
    return float(np.mean(pred == labels)), macro_f1(labels, pred)


def main(argv):
    names = [Path(a).name if Path(a).is_dir() else Path(a).stem for a in argv]
    raw = [load(a) for a in argv]

    base_ids, y = raw[0][2], raw[0][1]
    aligned = []
    for probs, labels, ids in raw:
        idx = {s: i for i, s in enumerate(ids)}
        missing = [s for s in base_ids if s not in idx]
        if missing:
            raise SystemExit(f"sample_id 对不上，缺 {len(missing)} 个，例如 {missing[:3]}")
        aligned.append(probs[[idx[s] for s in base_ids]])

    n = len(y)
    print(f"样本数 {n}，模型 {len(argv)}（1 段 = {100.0 / n:.2f} 点）\n")
    print(f"{'模型':22s} {'acc':>7s} {'macroF1':>8s}")
    for name, probs in zip(names, aligned):
        a, f = score(probs, y)
        print(f"{name:22s} {a:7.4f} {f:8.4f}")
    single_accs = [score(p, y)[0] for p in aligned]
    best_single = int(np.argmax(single_accs))
    print(f"最好单模型：{names[best_single]}  {single_accs[best_single]:.4f}")

    results = []
    for r in range(1, len(argv) + 1):
        for combo in itertools.combinations(range(len(argv)), r):
            probs = np.mean([aligned[i] for i in combo], axis=0)
            a, f = score(probs, y)
            results.append((a, f, combo))

    print(f"\n{'=' * 66}\n每个成员数下的最优组合：")
    print(f"{'成员数':>4s} {'acc':>7s} {'macroF1':>8s}  组合")
    for r in range(1, len(argv) + 1):
        a, f, combo = max((x for x in results if len(x[2]) == r), key=lambda x: (x[0], x[1]))
        print(f"{r:4d} {a:7.4f} {f:8.4f}  {'  '.join(names[i] for i in combo)}")

    a_best, f_best, combo = max(results, key=lambda x: (x[0], x[1]))
    print(f"\n总体最优：{'+'.join(names[i] for i in combo)}  acc {a_best:.4f}  F1 {f_best:.4f}")

    # 配对 bootstrap：0.xx 的差距是不是噪声
    pred_best = np.mean([aligned[i] for i in combo], axis=0).argmax(1)
    pred_single = aligned[best_single].argmax(1)
    rng = np.random.default_rng(0)
    accs_best, accs_single, diffs = [], [], []
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        ab = float(np.mean(pred_best[idx] == y[idx]))
        as_ = float(np.mean(pred_single[idx] == y[idx]))
        accs_best.append(ab)
        accs_single.append(as_)
        diffs.append(ab - as_)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print("\n配对 bootstrap（2000 次重采样，同一批样本）：")
    print(f"  最优集成 acc 95% 区间 {np.percentile(accs_best, 2.5):.4f} ~ {np.percentile(accs_best, 97.5):.4f}")
    print(f"  最好单模型 acc 95% 区间 {np.percentile(accs_single, 2.5):.4f} ~ {np.percentile(accs_single, 97.5):.4f}")
    print(f"  差值 95% 区间 {lo:+.4f} ~ {hi:+.4f}（中位 {np.median(diffs):+.4f}）")
    if lo <= 0 <= hi:
        print("  区间跨 0 → 在 466 段的规模上还不排除噪声")

    rows = []
    for c in range(40):
        m = int(np.sum(y == c))
        if m == 0:
            continue
        rb = float(np.mean(pred_single[y == c] == c))
        rm = float(np.mean(pred_best[y == c] == c))
        rows.append((c, m, rb, rm, rm - rb))
    rows.sort(key=lambda r: r[2])
    print(f"\n{'类':32s} {'n':>3s} {'最好单模型':>9s} {'最优集成':>9s} {'Δ':>7s}")
    for c, m, rb, rm, dd in rows:
        print(f"{c:2d} {CLASSES[c]:29s} {m:3d} {rb:9.2f} {rm:9.2f} {dd:+7.2f}")
    up = sum(1 for r in rows if r[4] > 0.005)
    down = sum(1 for r in rows if r[4] < -0.005)
    print(f"\nrecall 上升 {up} 类，下降 {down} 类，持平 {len(rows) - up - down} 类")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
