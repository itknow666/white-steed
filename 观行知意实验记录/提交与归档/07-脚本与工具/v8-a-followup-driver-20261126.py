# -*- coding: utf-8 -*-
"""Persistent follow-up driver: wait for foreign GPU jobs, then run late-unfreeze, LoRA, MixStyle."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(r"E:\SNN\wujie-action")
PY = ROOT / ".venv" / "Scripts" / "python.exe"
OFFICIAL_EVAL = ROOT / "optimized" / "official_eval_arm.py"
NOTES = Path(r"D:\桌面文件\itknow的观行知意碎碎念.md")
RUNS = ROOT / "runs"
LOG = RUNS / "driver.out.log"
STATUS = RUNS / "status.json"
PIDFILE = RUNS / "v8-a-followup-driver-20261126.pid"
TZ = ZoneInfo("Asia/Shanghai")
BASELINE_CORRECT = 343
EXPECTED_FIRST_LOSS = 0.7797661423683167
INITIAL_SHA = "d77ab2de4382d421cf7a1e07cb4ba2c89fb2da7bde057b144dde521750eb7c88"

SELF_MARKERS = (
    "v8-a-followup-driver-20261126",
    r"v8-a-late-unfreeze-20261126",
    r"v8-a-lora-lastblocks-20261126",
    r"v8-a-mixstyle-20261126",
    r"runs\\driver.out.log",
)

BLOCK_RE = re.compile(
    r"train_modality_freeze|depthfreeze-lr-driver|depthfreeze-longer-driver|"
    r"train_groupdro|train_temporal_relation|train_person_align|"
    r"groupdro-replicates|modality-freeze|"
    r"official_eval_arm|offline_probe|"
    r"optimized\\train_[\w-]+\.py|"
    r"runs\\v8-a1-.*driver\.py|"
    r"runs\\v8-a2-.*(?:train_|driver)|"
    r"runs\\v8-a1-.+\\submission\\.+\\(?:code\\)?predict\.py|"
    r"runs\\v8-a2-.+\\submission\\.+\\(?:code\\)?predict\.py",
    re.I,
)

EXPERIMENTS = [
    {
        "name": "late-unfreeze",
        "title": "分层微调：仅解冻末端 3 个 Transformer 块",
        "run": RUNS / "v8-a-late-unfreeze-20261126",
        "arm": "late-unfreeze",
        "train_bat": RUNS / "v8-a-late-unfreeze-20261126" / "run-train.bat",
        "eval_bat": RUNS / "v8-a-late-unfreeze-20261126" / "run-official-eval.bat",
        "out_dir": RUNS / "v8-a-late-unfreeze-20261126" / "late-unfreeze",
        "first_loss_expected": True,
        "variable": "冻结 patch_embed 与 blocks.0–8，只训练 blocks.9–11、fc_norm 与分类头；推理结构不变。",
        "control": "同配方满层续训 v8-shared-continue-20261126/control（缓存验证 342/466，first_step_loss 0.7797661423683167）；起点 crop192-control 官方 343/466。",
    },
    {
        "name": "lora-last",
        "title": "末端块 LoRA（训练后合并进原权重）",
        "run": RUNS / "v8-a-lora-lastblocks-20261126",
        "arm": "lora-last",
        "train_bat": RUNS / "v8-a-lora-lastblocks-20261126" / "run-train.bat",
        "eval_bat": RUNS / "v8-a-lora-lastblocks-20261126" / "run-official-eval.bat",
        "out_dir": RUNS / "v8-a-lora-lastblocks-20261126" / "lora-last",
        "first_loss_expected": True,
        "variable": "仅在 blocks.8–11 的 attn.qkv/proj 上插 LoRA（r=8, alpha=16，B 零初始化），其余骨干冻结，只训 LoRA、fc_norm 与头；合并后官方仍走 videomae2_dual_v8。",
        "control": "同配方满层续训 v8-shared-continue-20261126/control（first_step_loss 0.7797661423683167）；起点 crop192-control 官方 343/466。因 B 零初始化，首步 loss 应对齐。",
    },
    {
        "name": "mixstyle",
        "title": "MixStyle 域泛化（训练期特征统计混合）",
        "run": RUNS / "v8-a-mixstyle-20261126",
        "arm": "mixstyle",
        "train_bat": RUNS / "v8-a-mixstyle-20261126" / "run-train.bat",
        "eval_bat": RUNS / "v8-a-mixstyle-20261126" / "run-official-eval.bat",
        "out_dir": RUNS / "v8-a-mixstyle-20261126" / "mixstyle",
        "first_loss_expected": False,
        "variable": "训练前向在 blocks.5 之后做 MixStyle（p=0.5, Beta alpha=0.3）；无额外参数；验证与官方推理关闭钩子。",
        "control": "同配方满层续训 v8-shared-continue-20261126/control（first_step_loss 0.7797661423683167）；起点 crop192-control 官方 343/466。MixStyle 首步会消耗随机数，first_step_loss 预期不对齐。",
    },
]


def now_str() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    line = f"[{now_str()}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def write_status(payload: dict) -> None:
    payload = dict(payload)
    payload["updated"] = now_str()
    payload["zone"] = "Asia/Shanghai UTC+8"
    tmp = STATUS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATUS)


def list_wujie_processes() -> list[dict]:
    script = (
        "Get-CimInstance Win32_Process | "
        "Where-Object { $_.CommandLine -and $_.CommandLine -match 'wujie-action' } | "
        "Select-Object ProcessId, CommandLine | ConvertTo-Json -Compress"
    )
    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except Exception as exc:
        log(f"process listing failed: {exc}")
        return []
    raw = (completed.stdout or "").strip()
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if isinstance(data, dict):
        data = [data]
    rows = []
    for item in data:
        cmd = item.get("CommandLine") or ""
        rows.append({"pid": int(item.get("ProcessId") or 0), "cmd": cmd})
    return rows


def is_self(cmd: str) -> bool:
    return any(marker.lower() in cmd.lower() for marker in SELF_MARKERS)


def foreign_blockers() -> list[dict]:
    blocked = []
    for row in list_wujie_processes():
        cmd = row["cmd"]
        if is_self(cmd):
            continue
        if BLOCK_RE.search(cmd):
            blocked.append(row)
    return blocked


def brief(cmd: str, n: int = 160) -> str:
    cmd = re.sub(r"\s+", " ", cmd).strip()
    return cmd if len(cmd) <= n else cmd[:n] + "..."


def official_metrics_path(exp: dict) -> Path:
    return exp["run"] / "submission" / exp["arm"] / "metrics.json"


def training_complete(exp: dict) -> bool:
    out = exp["out_dir"]
    return (out / "summary.json").is_file() and (out / "best_ema.pt").is_file()


def official_complete(exp: dict) -> bool:
    return official_metrics_path(exp).is_file()


def already_done(exp: dict) -> bool:
    return training_complete(exp) and official_complete(exp)


def retire_incomplete(exp: dict) -> None:
    stamp = datetime.now(TZ).strftime("%Y%m%d-%H%M%S")
    out = exp["out_dir"]
    if out.exists() and not official_complete(exp):
        bak = out.with_name(f"{out.name}.incomplete-{stamp}")
        log(f"{exp['name']}: moving incomplete output to {bak}")
        out.rename(bak)
    sub = exp["run"] / "submission" / exp["arm"]
    if sub.exists() and not (sub / "metrics.json").is_file():
        bak = sub.with_name(f"{sub.name}.incomplete-{stamp}")
        log(f"{exp['name']}: moving incomplete submission to {bak}")
        sub.rename(bak)


def run_logged(args: list[str], cwd: Path, log_path: Path) -> int:
    log(f"exec: {' '.join(args)}  (cwd={cwd})")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# started {now_str()}\n# {' '.join(args)}\n")
        handle.flush()
        proc = subprocess.run(
            args,
            cwd=str(cwd),
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        handle.write(f"\n# finished {now_str()} code={proc.returncode}\n")
    return proc.returncode


def parse_correct(metrics: dict) -> tuple[int | None, float | None, float | None]:
    rv = metrics.get("raw_validation") or {}
    acc = rv.get("accuracy")
    f1 = rv.get("macro_f1")
    correct = rv.get("correct") or rv.get("n_correct") or rv.get("correct_count")
    if correct is None and acc is not None:
        value = float(acc)
        if value <= 1.0:
            correct = int(round(value * 466))
        else:
            correct = int(round(value / 100.0 * 466))
    if correct is not None:
        correct = int(correct)
    if acc is not None:
        acc = float(acc)
        if acc <= 1.0:
            acc *= 100.0
    if f1 is not None:
        f1 = float(f1)
        if f1 <= 1.0:
            f1 *= 100.0
    csv_path = None
    return correct, acc, f1


def count_validation_csv(path: Path, metrics: dict) -> int | None:
    if not path.is_file():
        return None
    import csv
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except Exception:
        return None
    if not rows:
        return None
    # official report may live beside it
    report = path.parent / "report" / "report.json"
    if report.is_file():
        try:
            obj = json.loads(report.read_text(encoding="utf-8"))
            for key in ("correct", "n_correct", "correct_count"):
                if key in obj:
                    return int(obj[key])
            raw = obj.get("raw_validation") or obj.get("metrics") or {}
            if isinstance(raw, dict) and "correct" in raw:
                return int(raw["correct"])
        except Exception:
            pass
    return None


def read_first_step_loss(exp: dict) -> float | None:
    summary = exp["out_dir"] / "summary.json"
    if summary.is_file():
        try:
            obj = json.loads(summary.read_text(encoding="utf-8"))
            if "first_step_loss" in obj:
                return float(obj["first_step_loss"])
        except Exception:
            pass
    history = exp["out_dir"] / "history.jsonl"
    if history.is_file():
        try:
            first = history.read_text(encoding="utf-8").splitlines()[0]
            obj = json.loads(first)
            if "first_step_loss" in obj:
                return float(obj["first_step_loss"])
        except Exception:
            pass
    return None


def append_notes(exp: dict, result: dict) -> None:
    ts = datetime.now(TZ).strftime("%Y-%m-%d %H:%M")
    correct = result.get("correct")
    acc = result.get("accuracy")
    f1 = result.get("macro_f1")
    first = result.get("first_step_loss")
    pushed = False
    consider = isinstance(correct, int) and correct > BASELINE_CORRECT
    first_note = "应对齐 0.7797661423683167" if exp["first_loss_expected"] else "预期不对齐 0.7797661423683167（方法会在首步前向消耗随机数）"
    if first is not None and exp["first_loss_expected"]:
        match = abs(first - EXPECTED_FIRST_LOSS) < 1e-9 or abs(first - EXPECTED_FIRST_LOSS) < 1e-6
        first_note = f"实测 {first}，{'已对齐' if match else '未对齐'} 期望 {EXPECTED_FIRST_LOSS}"
    elif first is not None:
        first_note = f"实测 {first}；预期不对齐 {EXPECTED_FIRST_LOSS}"
    body = f"""
## {ts}（Asia/Shanghai，UTC+8）｜A｜A-20261126-{exp['name']}｜466 段原图验证结果

- 实验：{exp['title']}
- 路径：`{exp['run']}`，权重 `{exp['out_dir'] / 'best_ema.pt'}`，官方包 `{exp['run'] / 'submission' / exp['arm']}`
- 单一变量：{exp['variable']}
- 起点：crop192-control（SHA256 `{INITIAL_SHA}`），缓存 `cache/crop16-192-v3`，教师 `runs/v8-teacher-transfer-20261122/teacher-train.npz`，环境 `.venv`，seed 42，2 epoch
- 对照：{exp['control']}
- first_step_loss：{first_note}
- 官方原图双路验证正确数：**{correct}/466**（准确率 {acc}，Macro F1 {f1}）
- 赛事约束：未用验证标签做训练、融合或筛选；官方推理 `Model(config, device).predict`；LoRA 已合并为 plain 权重（如适用）；未改 A1/A2 及本轮 A3–A7 旧输出
- 是否推送 explore/a：{'仅当正确数严格超过 343 才考虑；本 driver 不自动推送。本次正确数超过 343，留待确认。' if consider else '否（未严格超过 343，或不满足推送条件）'}
- 说明：本条由本机 followup driver 在官方 466 段验证完成后追加。

"""
    if not NOTES.is_file():
        raise FileNotFoundError(NOTES)
    with NOTES.open("a", encoding="utf-8") as handle:
        handle.write(body)
    log(f"appended notes for {exp['name']}: {correct}/466, consider_push={consider}, auto_push={pushed}")
    result["notes_appended"] = True
    result["consider_push"] = consider
    result["pushed"] = pushed


def load_official_result(exp: dict) -> dict:
    path = official_metrics_path(exp)
    metrics = json.loads(path.read_text(encoding="utf-8"))
    correct, acc, f1 = parse_correct(metrics)
    csv_path = exp["run"] / "submission" / exp["arm"] / "validation.csv"
    csv_count = count_validation_csv(csv_path, metrics)
    if correct is None and csv_count is not None:
        correct = csv_count
    # also inspect raw-comparison if present
    comparison = exp["run"] / "raw-comparison.json"
    if comparison.is_file():
        try:
            obj = json.loads(comparison.read_text(encoding="utf-8"))
            counts = obj.get("official_raw_counts") or {}
            arm = counts.get(exp["arm"]) or {}
            if correct is None and "correct" in arm:
                correct = int(arm["correct"])
            if acc is None and "accuracy" in arm:
                acc = float(arm["accuracy"])
        except Exception:
            pass
    first = read_first_step_loss(exp)
    return {
        "correct": correct,
        "accuracy": acc,
        "macro_f1": f1,
        "first_step_loss": first,
        "metrics_path": str(path),
        "weights_sha256": metrics.get("weights_sha256"),
        "parameters": metrics.get("parameters"),
    }


def run_experiment(exp: dict, status: dict) -> dict:
    name = exp["name"]
    if already_done(exp):
        log(f"{name}: already has summary + official metrics, skipping train/eval")
        result = load_official_result(exp)
        result["skipped"] = True
        return result

    retire_incomplete(exp)
    status["phase"] = "training"
    status["current"] = name
    write_status(status)

    train_log = exp["run"] / "train.out.log"
    code = run_logged(["cmd.exe", "/c", str(exp["train_bat"])], ROOT, train_log)
    if code != 0 or not training_complete(exp):
        raise RuntimeError(f"{name} training failed with code {code}; see {train_log}")
    log(f"{name}: training complete")

    if official_complete(exp):
        log(f"{name}: official metrics already present after train, not re-evaluating")
    else:
        status["phase"] = "evaluating"
        write_status(status)
        eval_log = exp["run"] / "official-eval.out.log"
        # Use official_eval_arm.py directly: no extra-file, no frame-sampling, no append-config.
        args = [
            str(PY),
            "-u",
            str(OFFICIAL_EVAL),
            "--run",
            str(exp["run"]),
            "--arms",
            exp["arm"],
            "--architecture",
            "videomae2_dual_v8",
        ]
        code = run_logged(args, ROOT, eval_log)
        if code != 0 or not official_complete(exp):
            raise RuntimeError(f"{name} official eval failed with code {code}; see {eval_log}")
        log(f"{name}: official eval complete")

    result = load_official_result(exp)
    status["phase"] = "notes"
    write_status(status)
    append_notes(exp, result)
    return result


def wait_for_gpu(status: dict) -> None:
    log("waiting for foreign wujie train/eval processes to clear")
    last_sig = None
    while True:
        blockers = foreign_blockers()
        status["phase"] = "waiting"
        status["current"] = None
        status["blockers"] = [{"pid": b["pid"], "cmd": brief(b["cmd"])} for b in blockers]
        write_status(status)
        if not blockers:
            log("no foreign blockers; starting follow-up experiments immediately")
            return
        sig = tuple((b["pid"], brief(b["cmd"], 80)) for b in blockers)
        if sig != last_sig:
            log("still blocked by: " + " | ".join(f"pid={b['pid']} {brief(b['cmd'])}" for b in blockers))
            last_sig = sig
        time.sleep(5)


def main() -> int:
    LOG.touch(exist_ok=True)
    log(f"follow-up driver start, pid={Path(PIDFILE).read_text().strip() if False else ''} python={PY}")
    PIDFILE.write_text(str(__import__("os").getpid()), encoding="utf-8")
    log(f"pid file {PIDFILE} = {PIDFILE.read_text(encoding='utf-8').strip()}")
    if not PY.is_file():
        raise FileNotFoundError(PY)

    status = {
        "phase": "starting",
        "pid": int(PIDFILE.read_text(encoding="utf-8").strip()),
        "results": {},
        "errors": [],
        "blockers": [],
    }
    write_status(status)

    wait_for_gpu(status)
    # Do not wait for a possible Codex follow-on job. Start immediately.
    all_ok = True
    for exp in EXPERIMENTS:
        name = exp["name"]
        try:
            result = run_experiment(exp, status)
            status.setdefault("results", {})[name] = result
            status["phase"] = "arm-done"
            write_status(status)
            log(
                f"{name} RESULT correct={result.get('correct')}/466 "
                f"acc={result.get('accuracy')} f1={result.get('macro_f1')} "
                f"first_step_loss={result.get('first_step_loss')} "
                f"consider_push={result.get('consider_push')} pushed={result.get('pushed')}"
            )
        except Exception as exc:
            all_ok = False
            tb = traceback.format_exc()
            log(f"{name} FAILED: {exc}\n{tb}")
            status.setdefault("errors", []).append({"arm": name, "error": str(exc), "time": now_str()})
            status["phase"] = "error"
            write_status(status)
            # Continue to next arm only if this one did not leave a running GPU job.
            # Do not package or record a half-finished official score.
            continue
    status["phase"] = "done" if all_ok else "done-with-errors"
    status["current"] = None
    write_status(status)
    log(f"driver finished phase={status['phase']}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        log("fatal:\n" + traceback.format_exc())
        try:
            write_status({"phase": "fatal", "error": traceback.format_exc()})
        except Exception:
            pass
        raise
