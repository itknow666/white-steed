"""测量集成方案的端到端延迟：解码只做一次，比较 1/2/3 个分类器的额外开销。

关键问题：概率平均要用 3 个模型，但 466 段上解码占了绝大部分时间，
所以真实延迟代价可能远小于 3 倍。这里在同一批样本上分别计时。

用法（GPU 机器，在 开发源码 下）：
    python analysis/latency_probe.py --seeds /root/autodl-tmp/work/seeds --samples 30
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PKG = ROOT.parent / "运行代码"
DATA = ROOT / "data" / "raw"
OUT = HERE / "out"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    sys.path.insert(0, str(PKG))
    from inference import Model

    def cfg(arch, size, weights):
        return {"architecture": arch, "channels": 4, "frames": 16, "size": size, "crop_scale": 1.4,
                "person_crop": True, "flip_tta": False, "amp": True, "channels_last_3d": False,
                "detector_file": "yolo11n.pt", "weights_path": str(weights), "package_dir": str(PKG.resolve())}

    r34 = Model(cfg("r34", 128, PKG / "model.pt"), args.device) if False else None
    # R34 单模型权重：优先用已抽好的文件，否则从融合权重里按 components 顺序抽出来
    r34_weights = ROOT.parent / "runs" / "imported" / "r34-from-model1.pt"
    if not r34_weights.is_file():
        fusion_cfg = json.loads((PKG / "config.json").read_text(encoding="utf-8"))
        index = [c["architecture"] for c in fusion_cfg["components"]].index("r34")
        full = torch.load(PKG / fusion_cfg["weights_file"], map_location="cpu", weights_only=True)
        prefix = f"{index}."
        part = {k[len(prefix):]: v for k, v in full.items() if k.startswith(prefix)}
        r34_weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save(part, r34_weights)
        print(f"[probe] 已从融合权重抽出 R34 → {r34_weights}", flush=True)
    r34 = Model(cfg("r34", 128, r34_weights), args.device)

    vms = []
    for seed in (42, 43, 44):
        m = Model(cfg("videomae2_s", 192, args.seeds / f"seed-{seed}" / "best_ema.pt"), args.device)
        vms.append(m)
    soup = Model(cfg("videomae2_s", 192, OUT / "seed-soup.pt"), args.device)

    torch.set_grad_enabled(False)
    split_dir = DATA / args.split
    manifest = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
    samples = [s for s in manifest["samples"] if isinstance(s.get("label"), int)][: args.samples]

    vm_spec = vms[0].config
    r34_spec = r34.config
    timings = {"decode": [], "vm1": [], "vm2": [], "vm3": [], "vm4_soup": [], "r34": []}

    for sample in samples:
        path = (split_dir / sample["file"]).resolve()
        t0 = time.perf_counter()
        depth, ir, crop = vms[0]._paths_crop(str(path))
        x_vm = vms[0]._input(depth, ir, crop, vm_spec)
        x_r34 = r34._input(depth, ir, crop, r34_spec)
        timings["decode"].append((time.perf_counter() - t0) * 1000)

        def timeit(key, fn):
            t = time.perf_counter()
            fn()
            timings[key].append((time.perf_counter() - t) * 1000)

        timeit("vm1", lambda: vms[0]._scores(vms[0].model, x_vm, False))
        timeit("vm2", lambda: [vms[0]._scores(vms[0].model, x_vm, False), vms[1]._scores(vms[1].model, x_vm, False)])
        timeit("vm3", lambda: [vms[0]._scores(vms[0].model, x_vm, False), vms[1]._scores(vms[1].model, x_vm, False),
                               vms[2]._scores(vms[2].model, x_vm, False)])
        timeit("vm4_soup", lambda: [vms[0]._scores(vms[0].model, x_vm, False), vms[1]._scores(vms[1].model, x_vm, False),
                                    vms[2]._scores(vms[2].model, x_vm, False), soup._scores(soup.model, x_vm, False)])
        timeit("r34", lambda: r34._scores(r34.model, x_r34, False))

    med = {k: statistics.median(v) for k, v in timings.items()}
    base = med["decode"] + med["vm1"] + med["r34"]
    rows = [
        ("1 模型（seed42 或 soup）", base),
        ("2 模型（soup+seed42）", med["decode"] + med["vm2"] + med["r34"]),
        ("3 模型（三 seed）", med["decode"] + med["vm3"] + med["r34"]),
        ("4 模型（三 seed + soup）", med["decode"] + med["vm4_soup"] + med["r34"]),
    ]
    print(f"解码 p50 {med['decode']:.1f} ms | 单个 VideoMAE 前向 {med['vm1']:.1f} ms | R34 前向 {med['r34']:.1f} ms")
    print(f"{'方案':26}{'端到端 p50 (ms)':>18}{'相对倍数':>10}")
    out = []
    for name, value in rows:
        print(f"{name:26}{value:18.1f}{value / base:10.2f}x")
        out.append({"plan": name, "end_to_end_ms": value, "ratio": value / base})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "latency-probe.json").write_text(json.dumps({"median_ms": med, "plans": out}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n已写入 {OUT / 'latency-probe.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
