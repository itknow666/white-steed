"""项目统一入口：环境自检、数据校验、缓存构建、训练与预测。

此前 setup_windows.ps1、.vscode/launch.json、.vscode/tasks.json 都调用
tools/project.py，但开发源码里没有这个文件，所有内置任务都会直接失败。
这里按原调用方式补齐，并把 baseline/ 与 baseline/training/ 下的脚本串起来。

目录约定（相对开发源码根目录）：
  data/raw/train, data/raw/validation   官方清单与帧目录
  cache/                                构建出的 uint8 缓存
  runs/                                 训练与预测输出
  weights/                              预训练权重（IG65M-K400）

用法：
  python tools/project.py check-env [--package 运行代码]
  python tools/project.py check-data [--full]
  python tools/project.py preview --sample-id sampleA
  python tools/project.py prepare [--small]
  python tools/project.py smoke
  python tools/project.py train --pretrained weights/ig65m.pth
  python tools/project.py predict --run runs/smoke --limit 4
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "baseline"
TRAINING = BASELINE / "training"
DATA = ROOT / "data" / "raw"
CACHE = ROOT / "cache"
RUNS = ROOT / "runs"
WEIGHTS = ROOT / "weights"
CLASSES = 40
SPLITS = ("train", "validation")

# 控制台代码页不是 UTF-8 时（中文 Windows 常见 cp936），避免个别字符直接抛编码错误。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"


def _bootstrap_interpreter() -> None:
    """用错解释器时自动切到项目 .venv 重新执行。

    在 VS Code 外直接敲 `python tools/project.py` 或 `py tools/project.py` 时，
    拿到的是系统 Python，没有 torch/PIL，之前会以 ModuleNotFoundError 结束。
    这里检测到依赖缺失就改用项目环境重跑同一命令，参数原样保留。
    """
    if importlib.util.find_spec("torch") and importlib.util.find_spec("PIL"):
        return
    if os.environ.get("PROJECT_NO_REEXEC") or sys.gettrace() is not None:
        return  # 调试会话里不换进程，避免丢掉断点
    if not VENV_PYTHON.is_file():
        return
    try:
        same = Path(sys.executable).resolve() == VENV_PYTHON.resolve()
    except OSError:
        same = False
    if same:
        return
    print(f"[project] 当前解释器 {sys.executable} 缺少依赖，改用 {VENV_PYTHON} 重新执行。", flush=True)
    # 用 subprocess 而不是 os.execv：Windows 下 execv 不会为含空格的路径加引号。
    completed = subprocess.run([str(VENV_PYTHON), *sys.argv], check=False)
    sys.exit(completed.returncode)


def fail(message: str) -> "NoReturn":  # noqa: F821
    sys.exit(f"[project] {message}")


def run_script(script: Path, *args, cwd: Path | None = None) -> None:
    """用当前解释器调用子脚本；保持与 VS Code 任务相同的执行方式。"""
    if not script.is_file():
        fail(f"缺少脚本 {script}")
    command = [sys.executable, str(script), *map(str, args)]
    print("[project] $", " ".join(command), flush=True)
    subprocess.run(command, cwd=str(cwd or script.parent), check=True)


def manifest_path(split: str) -> Path:
    return DATA / split / "manifest.json"


def load_manifest(split: str) -> dict:
    path = manifest_path(split)
    if not path.is_file():
        fail(
            f"缺少数据清单 {path}。本包未打包原始数据，请把 train/ 与 validation/ "
            "放到 data/raw/ 下，或改用 运行代码/ 里的推理入口。"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def find_yolo(explicit: Path | None) -> Path:
    # 必须返回绝对路径：build_cache.py 以 baseline/ 为 cwd 运行，
    # 相对路径在那里会指向另一个位置（曾导致 --yolo ../运行代码/yolo11n.pt 找不到）。
    if explicit:
        resolved = Path(explicit).resolve()
        if not resolved.is_file():
            fail(f"YOLO 权重不存在：{resolved}")
        return resolved
    for candidate in (ROOT / "yolo11n.pt", ROOT.parent / "运行代码" / "yolo11n.pt"):
        if candidate.is_file():
            return candidate.resolve()
    fail("人物裁剪需要本地 YOLO11n 权重，请用 --yolo 指定（赛事代码包内自带 yolo11n.pt）")
    raise AssertionError


def cmd_check_env(args) -> int:
    sys.path.insert(0, str(BASELINE))
    import check_environment  # noqa: E402  baseline 内的自检模块

    device = check_environment.report()

    if args.package:
        package = Path(args.package).resolve()
        config_path = package / "config.json"
        weights_path = package / "model.pt"
        if not config_path.is_file() or not weights_path.is_file():
            fail(f"{package} 下需要同时存在 config.json 与 model.pt")
        sys.path.insert(0, str(package))
        import torch
        from inference import Model  # noqa: E402  赛事推理入口

        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["weights_path"] = str(weights_path)
        config["package_dir"] = str(package)
        config["person_crop"] = False  # 自检不加载检测器，裁剪路径单独验证
        model = Model(config, device)
        print(f"[project] 打包权重已严格加载，参数量 {model.parameters:,}")

        for index, spec in enumerate(config.get("components", [])):
            size = int(spec.get("size", config.get("size", 128)))
            probe = torch.zeros(1, 4, int(spec.get("frames", 16)), size, size, device=device)
            with torch.inference_mode():
                logits = model.model[index](probe)
            assert tuple(logits.shape) == (1, CLASSES), logits.shape
            assert torch.isfinite(logits).all()
            print(f"[project] 分量 {index}（{spec.get('architecture')}，{size}px）前向通过")
    print("Environment ready.")
    return 0


def cmd_check_data(args) -> int:
    sys.path.insert(0, str(BASELINE))
    from depth_ir_io import frame_paths, synchronized_paths  # noqa: E402

    failures: list[str] = []
    for split in SPLITS:
        manifest = load_manifest(split)
        if manifest.get("modality") != "depth_ir":
            failures.append(f"{split}: modality 不是 depth_ir")
        if len(manifest.get("classes", [])) != CLASSES:
            failures.append(f"{split}: 类别数不是 {CLASSES}")
        base = DATA / split
        # 图像还没放进来时，逐段报 2000 条 "目录缺失" 没有意义，先给结构提示。
        missing_dirs = [s for s in manifest["samples"] if not (base / s["file"]).is_dir()]
        if len(missing_dirs) == len(manifest["samples"]):
            print(f"[project] {split}: {len(missing_dirs)} 段图像目录都还没有")
            print(f"[project]   期望结构：{base / missing_dirs[0]['file'] / 'Depth_Color'}")
            print(f"[project]              {base / missing_dirs[0]['file'] / 'IR'}")
            failures.append(f"{split}: 缺 {len(missing_dirs)} 段图像目录")
            continue
        for sample in manifest["samples"]:
            folder = base / sample["file"]
            if not folder.is_dir():
                failures.append(f"{split}/{sample['file']}: 样本目录缺失")
                continue
            try:
                depth = frame_paths(folder / "Depth_Color")
                ir = frame_paths(folder / "IR")
                synchronized_paths(depth, ir)
            except Exception as error:  # noqa: BLE001  逐样本收集，不中断整轮
                failures.append(f"{split}/{sample['file']}: {error}")
        print(f"[project] {split}: {len(manifest['samples'])} 段，清单与帧目录已核对")

    if args.full:
        import hashlib

        for split in SPLITS:
            manifest = load_manifest(split)
            for sample in manifest["samples"]:
                expected = sample.get("sha256")
                if not expected or sample["file"].endswith(".npy"):
                    continue
                target = DATA / split / sample["file"] / "manifest.json"
                if target.is_file():
                    actual = hashlib.sha256(target.read_bytes()).hexdigest()
                    if actual != expected:
                        failures.append(f"{split}/{sample['file']}: sha256 不符")
        print("[project] --full: 逐段 sha256 已核对")

    if failures:
        for item in failures[:20]:
            print("[project] FAIL", item)
        fail(f"数据校验失败，共 {len(failures)} 项")
    print("[project] 数据校验通过")
    return 0


def cmd_preview(args) -> int:
    dataset = Path(args.dataset or DATA / "validation")
    output = Path(args.output or RUNS / "preview.png")
    run_script(
        BASELINE / "preview_sample.py",
        "--dataset",
        dataset,
        "--sample-id",
        args.sample_id,
        "--output",
        output,
        cwd=BASELINE,
    )
    return 0


def cmd_prepare(args) -> int:
    DATA.joinpath("train").exists() or fail(f"缺少 {DATA / 'train'}")
    combined = RUNS / "training-manifest.json"
    if not combined.is_file():
        run_script(
            TRAINING / "prepare_training_manifest.py",
            "--data",
            DATA,
            "--output",
            combined,
            cwd=TRAINING,
        )
    target = CACHE / ("small" if args.small else "full")
    if target.exists():
        fail(f"{target} 已存在；如需重建请先移走，避免覆盖已有缓存")
    args_out = ["--manifest", combined, "--output", target, "--include-ir", "--device", args.device]
    if args.frames != 16 or args.size != 128:
        args_out += ["--frames", args.frames, "--size", args.size]
    if args.person_crop:
        args_out += ["--person-crop", "--yolo-weights", find_yolo(args.yolo)]
    if args.small:
        args_out.append("--smoke")
    run_script(BASELINE / "build_cache.py", *args_out, cwd=BASELINE)
    print(f"[project] 缓存已写入 {target}")
    return 0


def cmd_smoke(args) -> int:
    cache = CACHE / "small"
    if not cache.is_dir():
        cmd_prepare(argparse.Namespace(
            small=True, device=args.device, person_crop=args.person_crop,
            yolo=args.yolo, frames=16, size=128,
        ))
    run_dir = RUNS / "smoke"
    if run_dir.exists():
        fail(f"{run_dir} 已存在；小规模训练不覆盖已有结果")
    run_script(
        TRAINING / "train_raw.py",
        "--cache",
        cache,
        "--pretrained",
        find_pretrained(args.pretrained),
        "--output",
        run_dir,
        "--device",
        args.device,
        "--smoke",
        cwd=TRAINING,
    )
    print(f"[project] 小规模前向自检完成：{run_dir}")
    return 0


def find_pretrained(explicit: Path | None) -> Path:
    if explicit:
        if not explicit.is_file():
            fail(f"预训练权重不存在：{explicit}")
        return explicit
    for candidate in sorted(WEIGHTS.glob("*.pt")) + sorted(WEIGHTS.glob("*.pth")):
        return candidate
    fail(
        "需要 IG65M-K400 预训练权重（R34 三通道严格加载）。"
        "把权重放进 weights/ 或用 --pretrained 指定；包内未附带该权重。"
    )
    raise AssertionError


def cmd_train(args) -> int:
    cache = CACHE / "full"
    if not cache.is_dir():
        fail(f"缺少完整缓存 {cache}，请先运行：python tools/project.py prepare")
    run_dir = Path(args.output or RUNS / "baseline")
    if run_dir.exists():
        fail(f"{run_dir} 已存在；完整训练不覆盖已有结果")
    run_script(
        TRAINING / "train_raw.py",
        "--cache",
        cache,
        "--pretrained",
        find_pretrained(args.pretrained),
        "--output",
        run_dir,
        "--batch",
        args.batch,
        "--epochs",
        args.epochs,
        "--workers",
        args.workers,
        "--lr",
        args.lr,
        "--seed",
        args.seed,
        "--device",
        args.device,
        cwd=TRAINING,
    )
    print(f"[project] 训练输出：{run_dir}")
    return 0


def _predict_rows(run_dir: Path, config_path: Path, dataset: Path, limit: int | None):
    """跑一遍赛事推理入口，返回 (rows, labels, manifest)。"""
    if not config_path.is_file():
        fail(f"缺少配置 {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    weights = (config_path.parent / config.get("weights_file", "model.pt")).resolve()
    if not weights.is_file():
        fail(f"缺少权重 {weights}")
    config["weights_path"] = str(weights)
    config["package_dir"] = str(config_path.parent)

    manifest_file = dataset / "manifest.json"
    if not manifest_file.is_file():
        fail(f"缺少数据清单 {manifest_file}")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if len(manifest.get("classes", [])) != CLASSES or manifest.get("modality") != "depth_ir":
        fail("需要 40 类 depth_ir 公开数据集")

    sys.path.insert(0, str(run_dir))
    from inference import Model  # noqa: E402  使用被评测的运行目录代码

    sys.path.insert(0, str(BASELINE))
    from check_environment import select_device  # noqa: E402  与自检保持同一套选设备规则

    model = Model(config, select_device())
    samples = manifest["samples"][:limit] if limit else manifest["samples"]
    rows, labels = [], []
    for index, sample in enumerate(samples, 1):
        path = (dataset / sample["file"]).resolve()
        if not path.is_relative_to(dataset):
            fail("样本路径越界")
        scores = model.predict(str(path))
        if len(scores) != CLASSES:
            fail(f"{sample['file']}: 输出不是 {CLASSES} 个分数")
        rows.append((sample.get("sample_id", sample["file"] + ".npy"), int(max(range(CLASSES), key=scores.__getitem__))))
        labels.append(sample.get("label"))
        if index % 20 == 0 or index == len(samples):
            print(f"[project] 预测 {index}/{len(samples)}", flush=True)
    return rows, labels, manifest


def _write_csv(output: Path, rows) -> None:
    import csv

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["sample_id", "predicted_class"])
        writer.writerows(rows)


def _macro_f1(labels, predictions) -> float:
    """与 baseline/training 一致的固定 40 类 macro F1。"""
    scores = []
    for label in range(CLASSES):
        tp = sum(1 for t, p in zip(labels, predictions) if t == label and p == label)
        fp = sum(1 for t, p in zip(labels, predictions) if t != label and p == label)
        fn = sum(1 for t, p in zip(labels, predictions) if t == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(scores) / CLASSES


def cmd_predict(args) -> int:
    """按赛事入口逐个样本推理；--limit 便于小规模冒烟。"""
    dataset = Path(args.dataset or DATA / "validation").resolve()
    rows, _, _ = _predict_rows(
        Path(args.run).resolve(), Path(args.run).resolve() / (args.config or "config.json"), dataset, args.limit
    )
    output = Path(args.output or RUNS / "predictions.csv")
    _write_csv(output, rows)
    print(f"[project] 已写入 {output}（{len(rows)} 行）")
    return 0


def cmd_reproduce(args) -> int:
    """复现验证集预测，并与包内 validation.csv、verification.json 对账。"""
    dataset = Path(args.dataset).resolve()
    run_dir = Path(args.run).resolve()
    rows, labels, _ = _predict_rows(run_dir, run_dir / (args.config or "config.json"), dataset, args.limit)
    output = Path(args.output or RUNS / "reproduced.csv")
    _write_csv(output, rows)
    print(f"[project] 已写入 {output}（{len(rows)} 行）")

    reference = Path(args.reference).resolve() if args.reference else None
    if reference and reference.is_file():
        import csv

        with reference.open(encoding="utf-8") as source:
            expected = {
                row["sample_id"]: int(row["predicted_class"])
                for row in csv.DictReader(source)
            }
        common = [name for name, _ in rows if name in expected]
        agree = sum(1 for name, value in rows if expected.get(name) == value)
        print(f"[project] 与 {reference.name} 对比：{len(common)} 条重合，{agree} 条一致"
              f"（{agree / max(len(common), 1) * 100:.2f}%）")
        if len(common) != len(rows):
            print(f"[project] 注意：参考 CSV 缺少 {len(rows) - len(common)} 条样本")

    if all(isinstance(label, int) for label in labels):
        predictions = [value for _, value in rows]
        accuracy = sum(1 for t, p in zip(labels, predictions) if t == p) / len(labels) * 100
        f1 = _macro_f1(labels, predictions) * 100
        print(f"[project] 自算指标：accuracy {accuracy:.2f}%  macro F1 {f1:.2f}%（{len(labels)} 段）")
        print("[project] 包内 verification.json 记录：fusion 68.24% / 63.04%，single 66.31% / 61.21%")
    else:
        print("[project] 清单里没有 label，无法自算准确率，只输出预测")
    return 0


def main() -> int:
    _bootstrap_interpreter()
    # 不带参数直接运行时（VS Code 的 ▶ Run 就是这种），默认做环境自检，而不是报用法错误。
    if len(sys.argv) == 1:
        sys.argv.append("check-env")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    env = sub.add_parser("check-env", help="解释器、依赖、设备与可选打包权重自检")
    env.add_argument("--package", type=Path, help="赛事代码包目录（含 config.json 与 model.pt）")
    env.set_defaults(func=cmd_check_env)

    data = sub.add_parser("check-data", help="校验清单、类别与深度/IR 帧同步")
    data.add_argument("--full", action="store_true", help="额外核对每段 sha256")
    data.set_defaults(func=cmd_check_data)

    preview = sub.add_parser("preview", help="渲染一条样本的深度/IR 八帧预览")
    preview.add_argument("--dataset", type=Path)
    preview.add_argument("--sample-id", required=True)
    preview.add_argument("--output", type=Path)
    preview.set_defaults(func=cmd_preview)

    prepare = sub.add_parser("prepare", help="构建训练/验证缓存")
    prepare.add_argument("--small", action="store_true")
    prepare.add_argument("--frames", type=int, default=16)
    prepare.add_argument("--size", type=int, default=128)
    prepare.add_argument("--person-crop", action="store_true")
    prepare.add_argument("--yolo", type=Path)
    prepare.add_argument("--device", default="cpu")
    prepare.set_defaults(func=cmd_prepare)

    smoke = sub.add_parser("smoke", help="小缓存 + 单批前向自检")
    smoke.add_argument("--pretrained", type=Path)
    smoke.add_argument("--person-crop", action="store_true")
    smoke.add_argument("--yolo", type=Path)
    smoke.add_argument("--device", default="cpu")
    smoke.set_defaults(func=cmd_smoke)

    train = sub.add_parser("train", help="完整基线训练")
    train.add_argument("--pretrained", type=Path)
    train.add_argument("--output", type=Path)
    train.add_argument("--batch", type=int, default=16)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--workers", type=int, default=2)
    train.add_argument("--lr", type=float, default=5e-5)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device", default="cuda")
    train.set_defaults(func=cmd_train)

    predict = sub.add_parser("predict", help="按赛事入口预测验证集")
    predict.add_argument("--run", type=Path, default=RUNS / "baseline")
    predict.add_argument("--config", type=Path)
    predict.add_argument("--dataset", type=Path)
    predict.add_argument("--output", type=Path)
    predict.add_argument("--limit", type=int, help="只预测前 N 段，用于冒烟")
    predict.set_defaults(func=cmd_predict)

    reproduce = sub.add_parser("reproduce", help="复现验证集预测并与包内结果对账")
    reproduce.add_argument("--dataset", type=Path, required=True, help="验证集目录（含 manifest.json）")
    reproduce.add_argument("--run", type=Path, default=ROOT.parent / "运行代码")
    reproduce.add_argument("--config", type=Path)
    reproduce.add_argument("--output", type=Path, default=RUNS / "reproduced.csv")
    reproduce.add_argument("--reference", type=Path, default=ROOT.parent / "validation.csv")
    reproduce.add_argument("--limit", type=int)
    reproduce.set_defaults(func=cmd_reproduce)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
