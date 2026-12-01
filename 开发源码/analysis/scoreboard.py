"""评分标尺：概率导出 / per-class 诊断 / bootstrap 置信区间 / logit 调整扫描。

只做推理与统计，不训练、不改提交目录，不写根目录。

用法（在 开发源码 下）：
    .venv\\Scripts\\python.exe analysis\\scoreboard.py predict --split validation
    .venv\\Scripts\\python.exe analysis\\scoreboard.py report --probs analysis\\out\\validation-466.npz
    .venv\\Scripts\\python.exe analysis\\scoreboard.py tau    --probs analysis\\out\\validation-466.npz
    .venv\\Scripts\\python.exe analysis\\scoreboard.py all

设计约束（与 tools/project.py 保持一致，便于对账）：
  * macro F1 使用「40 类全部进分母」的口径（无样本的类记 0），与项目内
    `tools/project.py::_macro_f1` 相同，这样 report 能直接对上 63.04%。
  * logit 调整的类别先验只从 train 清单计数得到，绝不用验证集，避免泄漏。
  * bootstrap 固定种子，结果可复现。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                 # 开发源码
PKG = ROOT.parent / "运行代码"      # 赛事推理包
DATA = ROOT / "data" / "raw"
OUT = HERE / "out"
NUM_CLASSES = 40
DEFAULT_TAUS = (0.0, 0.5, 0.75, 1.0)


# --------------------------------------------------------------------------- 基础


def load_manifest(split: str) -> dict:
    path = DATA / split / "manifest.json"
    if not path.is_file():
        sys.exit(f"[scoreboard] 缺少清单 {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def class_counts(manifest: dict) -> np.ndarray:
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for sample in manifest["samples"]:
        label = sample.get("label")
        if isinstance(label, int) and 0 <= label < NUM_CLASSES:
            counts[label] += 1
    return counts


def load_class_names() -> list[str]:
    """类名来自赛事包的 classes.json；缺失时退回纯编号，不影响统计。"""
    path = PKG / "classes.json"
    if not path.is_file():
        return [str(i) for i in range(NUM_CLASSES)]
    try:
        names = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return [str(i) for i in range(NUM_CLASSES)]
    if not isinstance(names, list) or len(names) != NUM_CLASSES:
        return [str(i) for i in range(NUM_CLASSES)]
    return [str(n) for n in names]


def macro_f1_fixed(labels: np.ndarray, preds: np.ndarray) -> float:
    """40 类固定分母的 macro F1，与 tools/project.py 的口径逐位一致。"""
    scores = []
    for label in range(NUM_CLASSES):
        tp = int(np.sum((labels == label) & (preds == label)))
        fp = int(np.sum((labels != label) & (preds == label)))
        fn = int(np.sum((labels == label) & (preds != label)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(sum(scores) / NUM_CLASSES)


def per_class_table(labels: np.ndarray, preds: np.ndarray, train_counts: np.ndarray) -> list[dict]:
    rows = []
    for label in range(NUM_CLASSES):
        tp = int(np.sum((labels == label) & (preds == label)))
        fp = int(np.sum((labels != label) & (preds == label)))
        fn = int(np.sum((labels == label) & (preds != label)))
        support = int(np.sum(labels == label))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({
            "class_id": label,
            "train_n": int(train_counts[label]),
            "val_n": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })
    rows.sort(key=lambda r: (r["recall"], r["class_id"]))
    return rows


def worst_k_recall(rows: list[dict], k: int = 5) -> float:
    """召回最低的 k 个「验证集里有样本」的类的平均召回。"""
    present = [r for r in rows if r["val_n"] > 0]
    present.sort(key=lambda r: (r["recall"], r["class_id"]))
    picked = present[:k]
    return float(np.mean([r["recall"] for r in picked])) if picked else 0.0


def bootstrap(labels: np.ndarray, preds: np.ndarray, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = len(labels)
    accs, f1s = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        accs[i] = float(np.mean(labels[idx] == preds[idx]))
        f1s[i] = macro_f1_fixed(labels[idx], preds[idx])
    out = {}
    for name, values in (("accuracy", accs), ("macro_f1", f1s)):
        out[name] = {
            "point": float(np.mean(labels == preds)) if name == "accuracy" else macro_f1_fixed(labels, preds),
            "ci95": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))],
            "std": float(values.std(ddof=1)),
        }
    out["n_boot"] = n_boot
    out["seed"] = seed
    return out


# --------------------------------------------------------------------------- predict


def cmd_predict(args) -> int:
    split_dir = DATA / args.split
    manifest = load_manifest(args.split)
    if manifest.get("modality") != "depth_ir" or len(manifest.get("classes", [])) != NUM_CLASSES:
        sys.exit("[scoreboard] 需要 40 类 depth_ir 数据集")

    samples = manifest["samples"][: args.limit] if args.limit else manifest["samples"]
    if not all(isinstance(s.get("label"), int) for s in samples):
        sys.exit("[scoreboard] 清单缺少 label，无法做诊断")

    print(f"[scoreboard] 加载模型：{PKG / 'model.pt'}", flush=True)
    sys.path.insert(0, str(PKG))
    from inference import Model  # noqa: E402

    config = json.loads((PKG / "config.json").read_text(encoding="utf-8"))
    config["weights_path"] = str(PKG / "model.pt")
    config["package_dir"] = str(PKG)
    model = Model(config, args.device)

    ids: list[str] = []
    labels: list[int] = []
    probs: list[np.ndarray] = []
    started = time.time()
    for index, sample in enumerate(samples, 1):
        path = (split_dir / sample["file"]).resolve()
        if not path.is_relative_to(split_dir.resolve()):
            sys.exit("[scoreboard] 样本路径越界")
        scores = np.asarray(model.predict(str(path)), dtype=np.float64)
        if scores.shape != (NUM_CLASSES,) or not np.isfinite(scores).all():
            sys.exit(f"[scoreboard] {sample['file']}: 输出不是 40 个有限分数")
        ids.append(sample.get("sample_id", sample["file"] + ".npy"))
        labels.append(int(sample["label"]))
        probs.append(scores)
        if index % 25 == 0 or index == len(samples):
            elapsed = time.time() - started
            print(f"[scoreboard] {index}/{len(samples)}  {elapsed:.0f}s（{elapsed / index:.2f}s/段）", flush=True)

    ids_arr = np.array(ids, dtype=object)
    labels_arr = np.array(labels, dtype=np.int64)
    probs_arr = np.vstack(probs)
    preds_arr = probs_arr.argmax(axis=1)
    confidence = probs_arr.max(axis=1)

    if len({str(x) for x in ids_arr}) != len(ids_arr):
        sys.exit("[scoreboard] 样本 ID 重复")

    OUT.mkdir(parents=True, exist_ok=True)
    name = args.name or f"{args.split}-{len(ids_arr)}"
    npz_path = OUT / f"{name}.npz"
    np.savez_compressed(
        npz_path,
        sample_id=ids_arr,
        label=labels_arr,
        probs=probs_arr,
        split=np.array(args.split),
    )

    csv_path = OUT / f"{name}.csv"
    header = ["sample_id", "label", "predicted_class", "confidence", "correct"] + [f"p_{i}" for i in range(NUM_CLASSES)]
    with csv_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(header)
        for sid, label, pred, conf, row in zip(ids_arr, labels_arr, preds_arr, confidence, probs_arr):
            writer.writerow([sid, int(label), int(pred), f"{conf:.6f}", int(pred == label)] + [f"{v:.6f}" for v in row])

    accuracy = float(np.mean(preds_arr == labels_arr))
    print(f"[scoreboard] 已写入 {npz_path.name} 与 {csv_path.name}", flush=True)
    print(f"[scoreboard] 本次 {len(ids_arr)} 段：accuracy {accuracy * 100:.2f}%  macro F1 {macro_f1_fixed(labels_arr, preds_arr) * 100:.2f}%", flush=True)
    if args.split != "validation":
        print("[scoreboard] 注意：非 validation 划分，这些样本训练时见过，只能当 in-sample 抽检，不能当泛化估计。", flush=True)
    return 0


# --------------------------------------------------------------------------- report


def _load_npz(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    if not path.is_file():
        sys.exit(f"[scoreboard] 缺少概率文件 {path}，先跑 predict")
    with np.load(path, allow_pickle=True) as data:
        split = str(data["split"]) if "split" in data else "unknown"
        return data["sample_id"], data["label"], data["probs"], split


def _plot(rows: list[dict], out_dir: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as error:  # noqa: BLE001  画图是可选增强，缺库不影响结论
        print(f"[scoreboard] 跳过绘图（{type(error).__name__}: {error}）")
        return []

    written = []
    classes = [r["class_id"] for r in rows]
    recalls = [r["recall"] * 100 for r in rows]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar([str(c) for c in classes], recalls, color="#4a7ebb")
    ax.set_xlabel("class id (ascending recall)")
    ax.set_ylabel("recall (%)")
    ax.set_title("per-class recall, 40 classes")
    ax.tick_params(axis="x", labelsize=6)
    fig.tight_layout()
    p1 = out_dir / "per-class-recall.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    written.append(str(p1))

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter([r["train_n"] for r in rows], [r["recall"] * 100 for r in rows], s=18, alpha=0.75)
    ax.set_xlabel("train samples")
    ax.set_ylabel("recall (%)")
    ax.set_title("train count vs recall")
    fig.tight_layout()
    p2 = out_dir / "train-count-vs-recall.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    written.append(str(p2))
    return written


def cmd_report(args) -> int:
    npz_path = Path(args.probs)
    _, labels, probs, split = _load_npz(npz_path)
    preds = probs.argmax(axis=1)

    train_counts = class_counts(load_manifest("train"))
    rows = per_class_table(labels, preds, train_counts)
    names = load_class_names()
    for row in rows:
        row["class_name"] = names[row["class_id"]]
    boots = bootstrap(labels, preds, args.n_boot, args.seed)

    accuracy = float(np.mean(preds == labels))
    f1 = macro_f1_fixed(labels, preds)
    worst5 = worst_k_recall(rows, 5)
    worst_names = "、".join(
        f"{r['class_name']}({r['recall'] * 100:.0f}%, n={r['val_n']})"
        for r in [x for x in rows if x["val_n"] > 0][:5]
    )
    per_class_macro_f1 = float(np.mean([r["f1"] for r in rows]))

    out_dir = OUT / (npz_path.stem + "-report")
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "per-class.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["class_id", "class_name", "train_n", "val_n", "precision", "recall", "f1"])
        for r in rows:
            writer.writerow([r["class_id"], r["class_name"], r["train_n"], r["val_n"],
                             f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1']:.4f}"])

    summary = {
        "split": split,
        "n_samples": int(len(labels)),
        "accuracy": accuracy,
        "macro_f1_fixed40": f1,
        "macro_f1_present_only": per_class_macro_f1,
        "worst5_recall": worst5,
        "bootstrap": boots,
        "pred_distribution_top5": [
            {"class_id": int(c), "n": int(n)}
            for c, n in sorted(
                zip(*np.unique(preds, return_counts=True)), key=lambda kv: -kv[1]
            )[:5]
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        f"# 标尺报告：{npz_path.stem}",
        "",
        f"- 样本数：{len(labels)}",
        f"- accuracy：**{accuracy * 100:.2f}%**  95% CI [{boots['accuracy']['ci95'][0] * 100:.2f}, {boots['accuracy']['ci95'][1] * 100:.2f}]",
        f"- macro F1（40 类固定分母，与项目口径一致）：**{f1 * 100:.2f}%**  95% CI [{boots['macro_f1']['ci95'][0] * 100:.2f}, {boots['macro_f1']['ci95'][1] * 100:.2f}]",
        f"- 最差 5 类平均召回：{worst5 * 100:.2f}%",
        f"- 其中最差 5 类：{worst_names}",
        f"- bootstrap：{boots['n_boot']} 次重采样，seed={boots['seed']}",
        "",
        "## 最容易错的 10 类（按召回升序）",
        "",
        "| class | 类别名 | train_n | val_n | precision | recall | F1 |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows[:10]:
        lines.append(
            f"| {r['class_id']} | {r['class_name']} | {r['train_n']} | {r['val_n']} | {r['precision'] * 100:.1f}% | "
            f"{r['recall'] * 100:.1f}% | {r['f1'] * 100:.1f}% |"
        )
    plots = _plot(rows, out_dir)
    if len(labels) < 200:
        lines.insert(3, "> ⚠️ 样本数 < 200：macro F1 是 40 类固定分母，子集里绝大多数类没有样本、被记 0，"
                        "这个数字会严重虚低（40 段时约 6%），只用于冒烟，不能当结论。")
    if plots:
        lines += ["", "## 图", ""] + [f"- `{Path(p).name}`" for p in plots]
    lines += [
        "",
        "> 口径提醒：这是**当前权重在给定划分上的抽检**。若划分是 validation，样本未参与训练，但该划分曾被用于选型（选择偏差方向是偏高）；"
        "若是 train，则为 in-sample 数字，不能当泛化估计。",
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[scoreboard] accuracy {accuracy * 100:.2f}%  macro F1 {f1 * 100:.2f}%  最差5类均值 {worst5 * 100:.2f}%")
    print(f"[scoreboard] 95% CI: acc [{boots['accuracy']['ci95'][0] * 100:.2f}, {boots['accuracy']['ci95'][1] * 100:.2f}]"
          f"  macro F1 [{boots['macro_f1']['ci95'][0] * 100:.2f}, {boots['macro_f1']['ci95'][1] * 100:.2f}]")
    print(f"[scoreboard] 输出目录 {out_dir}")
    return 0


# --------------------------------------------------------------------------- tau


def cmd_tau(args) -> int:
    npz_path = Path(args.probs)
    _, labels, probs, _ = _load_npz(npz_path)
    train_counts = class_counts(load_manifest("train"))
    if (train_counts == 0).any():
        sys.exit("[scoreboard] train 里有类别的样本数为 0，先验不合法")

    prior = train_counts / train_counts.sum()
    log_prior = np.log(prior)
    log_probs = np.log(np.clip(probs, 1e-12, None))
    baseline = probs.argmax(axis=1)
    base_acc = float(np.mean(baseline == labels))
    base_f1 = macro_f1_fixed(labels, baseline)

    taus = [float(t) for t in args.taus.split(",")] if "," in args.taus else [float(args.taus)]
    if args.all:
        taus = list(DEFAULT_TAUS)

    records = []
    for tau in taus:
        adjusted = log_probs - tau * log_prior
        preds = adjusted.argmax(axis=1)
        rows = per_class_table(labels, preds, train_counts)
        acc = float(np.mean(preds == labels))
        f1 = macro_f1_fixed(labels, preds)
        records.append({
            "tau": tau,
            "accuracy": acc,
            "macro_f1": f1,
            "worst5_recall": worst_k_recall(rows, 5),
            "changed_vs_tau0": int(np.sum(preds != baseline)),
            "delta_acc_pt": (acc - base_acc) * 100,
            "delta_f1_pt": (f1 - base_f1) * 100,
        })

    out_dir = OUT / (npz_path.stem + "-tau")
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "tau-sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["tau", "accuracy", "macro_f1", "worst5_recall", "changed_vs_tau0", "delta_acc_pt", "delta_f1_pt"])
        for r in records:
            writer.writerow([f"{r['tau']:.2f}", f"{r['accuracy']:.6f}", f"{r['macro_f1']:.6f}",
                             f"{r['worst5_recall']:.6f}", r["changed_vs_tau0"],
                             f"{r['delta_acc_pt']:+.2f}", f"{r['delta_f1_pt']:+.2f}"])
    (out_dir / "tau-sweep.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    best = max(records, key=lambda r: (r["macro_f1"], r["accuracy"]))
    lines = [
        f"# logit 调整扫描：{npz_path.stem}",
        "",
        f"调整公式 `log p − τ · log π`，π 为 **train** 类别先验（不用验证集）。基线 τ=0。",
        "",
        "| τ | accuracy | Δacc (pt) | macro F1 | ΔF1 (pt) | 最差5类召回 | 改动条数 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in records:
        mark = " ←" if r is best else ""
        lines.append(
            f"| {r['tau']:.2f} | {r['accuracy'] * 100:.2f}% | {r['delta_acc_pt']:+.2f} | "
            f"{r['macro_f1'] * 100:.2f}% | {r['delta_f1_pt']:+.2f} | {r['worst5_recall'] * 100:.2f}% | "
            f"{r['changed_vs_tau0']} |{mark}"
        )
    lines += [
        "",
        f"按 macro F1 最优：τ={best['tau']:.2f}（macro F1 {best['macro_f1'] * 100:.2f}%，accuracy {best['accuracy'] * 100:.2f}%）。",
        "",
        "> 纪律：这份扫描本身就是一次「看结果→定方案」的决策。按文档 L4 的预算，验证集上的决策次数最多 3 次，τ 的选择会占掉一次，请在实验表里记一笔。",
    ]
    (out_dir / "tau-sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[scoreboard] τ 扫描（{len(records)} 档）：")
    for r in records:
        print(f"  τ={r['tau']:<4}  acc {r['accuracy'] * 100:6.2f}%  macroF1 {r['macro_f1'] * 100:6.2f}%  "
              f"worst5 {r['worst5_recall'] * 100:5.2f}%  改动 {r['changed_vs_tau0']:3d} 条")
    print(f"[scoreboard] 输出目录 {out_dir}")
    return 0


def cmd_all(args) -> int:
    cmd_predict(argparse.Namespace(split="validation", limit=args.limit, device="cpu", name=args.name))
    target = OUT / f"{args.name or 'validation-466'}.npz"
    cmd_report(argparse.Namespace(probs=str(target), n_boot=args.n_boot, seed=args.seed))
    cmd_tau(argparse.Namespace(probs=str(target), taus="0,0.5,0.75,1.0", all=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    predict = sub.add_parser("predict", help="导出逐样本 40 维概率（npz + csv）")
    predict.add_argument("--split", default="validation", choices=("validation", "train"))
    predict.add_argument("--limit", type=int, help="只跑前 N 段，用于冒烟")
    predict.add_argument("--device", default="cpu")
    predict.add_argument("--name", help="输出文件名（默认 <split>-<n>）")
    predict.set_defaults(func=cmd_predict)

    report = sub.add_parser("report", help="per-class 表 + bootstrap 置信区间")
    report.add_argument("--probs", required=True)
    report.add_argument("--n-boot", type=int, default=2000)
    report.add_argument("--seed", type=int, default=42)
    report.set_defaults(func=cmd_report)

    tau = sub.add_parser("tau", help="logit 调整 τ 扫描")
    tau.add_argument("--probs", required=True)
    tau.add_argument("--taus", default="0,0.5,0.75,1.0", help="逗号分隔，如 0,0.5,0.75,1.0")
    tau.add_argument("--all", action="store_true", help="用默认四档")
    tau.set_defaults(func=cmd_tau)

    full = sub.add_parser("all", help="predict + report + tau 一条龙")
    full.add_argument("--limit", type=int)
    full.add_argument("--name")
    full.add_argument("--n-boot", type=int, default=2000)
    full.add_argument("--seed", type=int, default=42)
    full.set_defaults(func=cmd_all)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
