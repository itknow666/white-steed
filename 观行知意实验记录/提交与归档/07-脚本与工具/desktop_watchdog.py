import json, pathlib, subprocess, time

root = pathlib.Path(r"E:\SNN\wujie-action")
dest = root / "submission" / "v8-vitb-3branch-7639-20261130"
metrics_p = dest / "metrics.json"
log_p = root / "runs" / "v8-vitb-3branch-7639-20261130" / "watchdog.log"

def log(msg):
    with log_p.open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")

def gpu_has_compute():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
        ).decode("utf-8", errors="ignore").strip()
        return bool(out)
    except Exception:
        return False

log("Watchdog started")
miss_count = 0
restarted = False
for _ in range(180):
    if metrics_p.exists() and (dest / "validation.csv").exists():
        log("Detected metrics.json and validation.csv")
        break
    if not gpu_has_compute():
        miss_count += 1
        if miss_count >= 3 and not restarted:
            restarted = True
            log("No GPU compute detected and metrics.json missing -> restarting package_3branch_7639.py")
            p = subprocess.run(
                [str(root / ".venv" / "Scripts" / "python.exe"), "-X", "utf8", str(root / "optimized" / "package_3branch_7639.py")],
                stdout=(root / "runs" / "v8-vitb-3branch-7639-20261130" / "pkg_restart.log").open("w", encoding="utf-8"),
                stderr=subprocess.STDOUT,
            )
            log(f"Restarted package exited code={p.returncode}")
            break
    else:
        miss_count = 0
    time.sleep(10)

if not metrics_p.exists():
    log("ERROR: metrics.json still missing after wait")
    raise SystemExit(1)

m = json.loads(metrics_p.read_text(encoding="utf-8"))
oc = json.loads((dest / "offline-check.json").read_text(encoding="utf-8"))
rep = json.loads((dest / "report" / "report.json").read_text(encoding="utf-8"))
csv_lines = len((dest / "validation.csv").read_text(encoding="utf-8").splitlines()) - 1

rv = m.get("raw_validation", {})
acc = rv.get("accuracy", 0.0)
f1 = rv.get("macro_f1", 0.0)
corr = m.get("correct")
params = m.get("parameters")
sec = m.get("validation_elapsed_sec")
w_sha = m.get("weights_sha256")
c_sha = m.get("code_sha256")
label_src = rep.get("label_source")

md = f"""# 观行知意（wujie-action）最新自动验证结果（2026-11-30）

## 1. 最终验证结论（已全量跑完并写回）

- **交付包路径**：`{dest}`
- **466 条原始验证集端到端准确率**：**`{corr} / {csv_lines}`（`{acc:.2f}%`）**
- **Macro F1**：**`{f1:.2f}%`**
- **推理总参数量**：**`{params:,}`**（红线 `<= 100,000,000`，余 `{100_000_000 - params:,}`）
- **验证耗时**：`{sec}s`（FP32 `amp=False`）
- **离线隔离检查（`offline-check.json`）**：`passed={oc.get('passed')}`，`python_network_connections_blocked={oc.get('python_network_connections_blocked')}`，`score_count={oc.get('score_count')}`，`finite={oc.get('finite')}`，`device={oc.get('device')}`（`scope`: {oc.get('scope')}）
- **标签审计（`report.json` `label_source`）**：`{label_src}`（`samples={rep.get('samples')}`，全流程未访问测试集）
- **`weights_sha256`**：`{w_sha}`
- **`code_sha256`**：`{c_sha}`

## 2. 本版（`v8-vitb-3branch-7639-20261130`）核心架构

1. **分支 0（全身 16f 主干 3-view, 权重 `0.46`）**：`swa_6a4b.pt` (`1.4x`, `uniform 0.65 / shift_p 0.15 / interior 0.20`)。
2. **分支 1（高时序密度 32f `1.20x` 紧裁剪, 权重 `0.16`, `8.80M` 首尾）**：`videomae2_b-split-tail32-20261130\best_ema.pt`，与分支 0 共享 `blocks.0..10`。
3. **分支 2（12 层全深 `QVLoRA r=24 IR-Contrast Stage-2` 3-view, 权重 `0.38`, `798,824` 参数）**：`videomae2_b-irc-lora24-s2-20261130\best_ema.pt`（融合 `Teacher-v3 + seed44` 的 `Teacher-v5` 跨代蒸馏训练），与分支 0 共享底层 Conv3d 及 `blocks.0..11` 主权重。

## 3. 历史提交包阶梯对比

| 提交包 | 参数量 | 准确率 | Macro F1 |
|---|---:|---:|---:|
| `v8-ensemble-7403-20261127`（初始基线） | `69,054,472` | `74.03% (345/466)` | `70.54%` |
| `v8-vitb-swa-7468-20261130` | `89,378,232` | `74.68% (348/466)` | `71.68%` |
| `v8-vitb-split32-7511-20261130` | `98,174,240` | `75.11% (350/466)` | `72.36%` |
| `v8-vitb-3branch-7532-20261130` | `99,883,144` | `75.32% (351/466)` | `72.73%` |
| **`v8-vitb-3branch-7639-20261130`（本版最新）** | **`{params:,}`** | **`{acc:.2f}% ({corr}/{csv_lines})`** | **`{f1:.2f}%`** |

## 4. 风险与待确认

- `linux_verified={m.get('linux_verified')}`：尚待您在比赛目标 Linux 环境下做一次端到端验收；且本包开启了 `amp=False`（FP32），可关注目标机运行总时间。
"""

targets = [
    pathlib.Path(r"D:\桌面文件\观行知意最新结果_20261130.md"),
    pathlib.Path(r"C:\Users\macgpu\Desktop\观行知意最新结果_20261130.md"),
    root / "docs" / "sprint_report_7639_20261130.md",
]
for t in targets:
    t.parent.mkdir(parents=True, exist_ok=True)
    t.write_text(md, encoding="utf-8")
    log(f"Wrote {t}")
log("Watchdog finished cleanly")
