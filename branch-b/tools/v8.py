"""v8：把两个 VideoMAE 检查点打包成推理用的集成权重，并在验证集上核对准确率。

    # 1) 打包（在 /root/autodl-tmp 下执行）
    python v8.py pack runs_071/v9-base224 runs_071/s5-224-s42

    # 2) 验证（在 v7code 包目录下执行，因为要 import inference）
    cd /root/autodl-tmp/v7code/*/ && python /root/autodl-tmp/v8.py verify \
        --config /root/autodl-tmp/config_v8.json \
        --manifest /root/autodl-tmp/manifest_re.json --split validation

pack 生成 v8_model.pt（键前缀 0./1. 的 ModuleList 权重）和 config_v8.json。
verify 走和提交完全相同的路径：YOLO 检测 -> crop_window(1.4) -> 16 帧 224 四通道 -> 两个模型概率平均。
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

CLASSES = 40


def write_config(path, components, weights_file):
    """组件数必须等于打包进去的检查点个数，权重文件名必须指向刚写出的那个文件。"""
    config = {
        "num_classes": 40,
        "input_version": 2,
        "channels": 4,
        "depth_mode": "color",
        "frames": 16,
        "size": 224,
        "weights_file": weights_file,
        "weights_format": "pytorch",
        "person_crop": True,
        "flip_tta": False,
        "amp": True,
        "channels_last_3d": False,
        "crop_scale": 1.4,
        "architecture": "ensemble",
        "ir_contrast": False,
        "components": [
            {"architecture": "videomae2_s", "frames": 16, "size": 224,
             "crop_scale": 1.4, "flip_tta": False, "weight": 1.0}
            for _ in range(components)
        ],
        "detector_file": "yolo11n.pt",
    }
    Path(path).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config


def cmd_pack(args):
    merged, total = {}, 0
    for index, run in enumerate(args.runs):
        checkpoint = Path(run) / "best_ema.pt"
        if not checkpoint.is_file():
            raise SystemExit(f"缺少文件：{checkpoint}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        for key, value in state.items():
            merged[f"{index}.{key}"] = value
        count = sum(v.numel() for v in state.values())
        total += count
        print(f"[{index}] {checkpoint}  张量 {len(state)}  参数 {count:,}")
    torch.save(merged, args.out_weights)
    config = write_config(args.out_config, len(args.runs), Path(args.out_weights).name)
    size = Path(args.out_weights).stat().st_size
    print(f"已写出 {args.out_weights}  {size / 2**20:.1f} MiB  张量 {len(merged)}")
    print(f"已写出 {args.out_config}  组件 {len(config['components'])}  合计参数 {total:,}")
    print(f"参数占用 {total / 1e6:.2f}M / 100M 上限（另加 YOLO 约 2.6M）")


def macro_f1(y, p, n=CLASSES):
    out = []
    for c in range(n):
        tp = int(np.sum((p == c) & (y == c)))
        fp = int(np.sum((p == c) & (y != c)))
        fn = int(np.sum((p != c) & (y == c)))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        out.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(out))


def cmd_verify(args):
    from inference import Model

    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["weights_path"] = str((config_path.parent / config["weights_file"]).resolve())
    config["package_dir"] = str(Path.cwd().resolve())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Model(config, device)
    print(f"设备 {device}  推理参数合计 {model.parameters:,}（上限 100,000,000）", flush=True)

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    rows = [r for r in manifest["samples"] if r.get("split") == args.split]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit(f"manifest 里没有 split={args.split} 的样本")
    print(f"{args.split} 样本 {len(rows)} 段", flush=True)

    probabilities, labels, ids = [], [], []
    started = time.time()
    for index, row in enumerate(rows):
        sample = Path(row["depth_dir"]).resolve().parent
        scores = np.asarray(model.predict(str(sample)), dtype=np.float64)
        if scores.shape != (CLASSES,) or not np.isfinite(scores).all():
            raise SystemExit(f"第 {index} 段输出异常：{scores.shape}")
        probabilities.append(scores)
        labels.append(int(row["label"]))
        ids.append(row["sample_id"])
        if (index + 1) % 25 == 0 or index + 1 == len(rows):
            done = index + 1
            elapsed = time.time() - started
            eta = elapsed / done * (len(rows) - done)
            print(f"{done}/{len(rows)}  已用 {elapsed:.0f}s  预计剩余 {eta:.0f}s", flush=True)

    probabilities = np.stack(probabilities)
    labels = np.asarray(labels, dtype=int)
    predicted = probabilities.argmax(1)
    accuracy = float(np.mean(predicted == labels))
    print(f"\nacc {accuracy:.4f}   macro F1 {macro_f1(labels, predicted):.4f}   用时 {time.time() - started:.0f}s")
    print(f"（目标：acc 0.7232 / F1 0.6832，与集成评估脚本一致）")

    if args.out:
        np.savez_compressed(args.out, probabilities=probabilities.astype(np.float32),
                            labels=labels, sample_ids=np.array(ids))
        print(f"概率已保存 {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    pack = sub.add_parser("pack")
    pack.add_argument("runs", nargs="+", help="包含 best_ema.pt 的 run 目录，按顺序对应组件")
    pack.add_argument("--out-weights", default="v8_model.pt")
    pack.add_argument("--out-config", default="config_v8.json")
    pack.set_defaults(func=cmd_pack)

    verify = sub.add_parser("verify")
    verify.add_argument("--config", default="config_v8.json")
    verify.add_argument("--manifest", required=True)
    verify.add_argument("--split", default="validation")
    verify.add_argument("--limit", type=int, default=0)
    verify.add_argument("--out", default="")
    verify.set_defaults(func=cmd_verify)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
