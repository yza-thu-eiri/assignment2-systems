"""CS336 A2 §4.2: bounded torch.compile comparisons (Linux/WSL).

Historical eager attention data is reused; only compiled attention is rerun.
Transformer is rebenchmarked in eager/compiled modes under identical settings.
Every case runs in a fresh process with allocator and wall-time limits.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from datetime import datetime
from timeit import default_timer as timer

from cs336_systems.benchmark import write_csv, write_json

BASELINE = Path("data/experiments/attention/20261218_120251/summary.json")
LENGTHS = (256, 1024, 4096, 8192, 16384)
DIMS = (16, 32, 64, 128)


def bounded_case(cmd, root, name, labels, deadline, timeout_s):
    case = root / name
    remaining = deadline - timer()
    if remaining <= 0:
        return dict(labels, status="SKIP_TIME_BUDGET",
                    detail="Section wall-time budget exhausted")
    cap = min(timeout_s, remaining)
    log_path = root / (name + ".log")
    print(f"\n=== {name} (timeout {cap:.0f}s) ===", flush=True)
    t0 = timer()
    timed_out = False
    with log_path.open("w") as log:
        # A timeout kills compiler descendants as well as the Python worker.
        with subprocess.Popen(cmd + ["--out", str(case)], stdout=log,
                              stderr=subprocess.STDOUT, start_new_session=True) as proc:
            try:
                rc = proc.wait(timeout=cap)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                rc = proc.wait()
                if isinstance(exc, KeyboardInterrupt):
                    raise
                timed_out = True
    elapsed = timer() - t0
    result = case / "summary.json"
    if timed_out:
        row = dict(labels, status="TIMEOUT", detail=f"Case exceeded {cap:.1f}s")
    elif result.exists():
        row = dict(labels)  # labels survive even if child omitted metadata
        row.update(json.loads(result.read_text()))
        if rc and row.get("status") == "OK":
            row.update(status="ERROR", detail=f"Child exited {rc} despite OK summary")
    else:
        row = dict(labels, status="ERROR", detail=f"Child exited {rc} without summary")
    row["case_wall_s"] = elapsed
    row["case_timeout_s"] = cap
    if row["status"] != "OK" and log_path.exists():
        # Preserve a short error excerpt in tracked JSON (logs are gitignored).
        with log_path.open("rb") as log:
            log.seek(max(0, log_path.stat().st_size - 4000))
            row["log_tail"] = log.read().decode(errors="replace")
    print(f"{name}: {row['status']}, wall={elapsed:.1f}s", flush=True)
    return row


def save_rows(out, filename, rows):
    write_json(out / (filename + ".json"), rows)
    write_csv(out / (filename + ".csv"), rows)


def attention_comparison(args, root):
    root.mkdir()
    old = json.loads(args.baseline.read_text())
    if any(r.get("batch_size") != 8 or r.get("dtype") != "float32"
           or r.get("mask") != "causal" or r.get("steps") != 100
           or r.get("warmup") != 5 or r.get("tf32") is not False
           or r.get("seed") != 42
           for r in old):
        raise ValueError("Historical eager data does not match benchmark settings")
    baseline = {(r["seq_len"], r["head_dim"]): r for r in old}
    deadline = timer() + args.attention_budget
    compiled = []
    comparison = []
    for t in LENGTHS:
        for d in DIMS:
            labels = dict(seq_len=t, head_dim=d, compiled=True)
            name = f"T{t}_D{d}"
            cmd = [sys.executable, "-m", "cs336_systems.attention_benchmark",
                   "--case", "--compile", "--strict-capacity", "--seq-lens", str(t),
                   "--head-dims", str(d), "--warmup", "5", "--steps", "100",
                   "--mask", "causal", "--device", args.device, "--seed", "42"]
            row = bounded_case(cmd, root, name, labels, deadline, args.attention_timeout)
            compiled.append(row)
            eager = baseline.get((t, d), {})
            pair = dict(seq_len=t, head_dim=d, eager_status=eager.get("status", "NOT_COMPLETED"),
                        eager_oversubscription_flag=eager.get("reserved_exceeds_initial_free"),
                        compiled_status=row["status"], compiled_completed_steps=row.get("completed_steps", 0))
            for key in ("forward_ms_mean", "backward_ms_mean",
                        "before_backward_allocated_bytes_mean", "step_peak_allocated_bytes"):
                pair["eager_" + key] = eager.get(key)
                pair["compiled_" + key] = row.get(key)
            if (eager.get("status") == row["status"] == "OK"
                    and eager.get("completed_steps") == row.get("completed_steps") == 100
                    and not eager.get("reserved_exceeds_initial_free")
                    and eager.get("gpu") == row.get("gpu")
                    and eager.get("torch_version") == row.get("torch_version")):
                for phase in ("forward", "backward"):
                    key = phase + "_ms_mean"
                    pair[phase + "_speedup"] = eager[key] / row[key]
            comparison.append(pair)
            save_rows(root, "compiled_summary", compiled)
            save_rows(root, "comparison", comparison)
    return compiled


def model_comparison(args, root):
    root.mkdir()
    deadline = timer() + args.model_budget
    rows = []
    for compiled in (False, True):
        for mode in ("forward", "full"):
            name = f"small_{mode}_{'compiled' if compiled else 'eager'}"
            labels = dict(model="small", mode=mode, compiled=compiled)
            cmd = [sys.executable, "-m", "cs336_systems.benchmark",
                   "--model", "small", "--mode", mode, "--batch-size", "4",
                   "--context-length", "512", "--vocab-size", "10000",
                   "--precision", "fp32", "--warmup", "5", "--steps", "10",
                   "--seed", "42", "--device", args.device,
                   "--strict-capacity", "--allocator-cap"]
            if compiled:
                cmd.append("--compile")
            row = bounded_case(cmd, root, name, labels, deadline, args.model_timeout)
            rows.append(row)
            save_rows(root, "summary", rows)
    comparison = []
    for mode in ("forward", "full"):
        eager, compiled = [r for r in rows if r["mode"] == mode]
        pair = dict(model="small", mode=mode, eager_status=eager["status"],
                    compiled_status=compiled["status"])
        for k in ("forward_ms_mean", "backward_ms_mean", "optimizer_ms_mean",
                  "step_ms_mean", "peak_allocated_bytes"):
            pair["eager_" + k] = eager.get(k)
            pair["compiled_" + k] = compiled.get(k)
            if (eager["status"] == compiled["status"] == "OK"
                    and eager.get("completed_steps") == compiled.get("completed_steps") == 10
                    and k.endswith("_ms_mean") and eager.get(k) and compiled.get(k)):
                pair[k.replace("_ms_mean", "_speedup")] = eager[k] / compiled[k]
        comparison.append(pair)
    save_rows(root, "comparison", comparison)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--baseline", type=Path, default=BASELINE)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--attention-timeout", type=float, default=120)
    p.add_argument("--attention-budget", type=float, default=900)
    p.add_argument("--model-timeout", type=float, default=180)
    p.add_argument("--model-budget", type=float, default=480)
    p.add_argument("--section", choices=("both", "attention", "model"), default="both")
    args = p.parse_args()
    if min(args.attention_timeout, args.attention_budget, args.model_timeout, args.model_budget) <= 0:
        p.error("timeouts and budgets must be positive seconds")
    if args.section != "model" and not args.baseline.is_file():
        p.error(f"Missing historical baseline: {args.baseline}")
    out = (args.out or Path("data/experiments/compile") /
           datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        p.error(f"Output directory not empty: {out}")
    print(f"Output: {out}", flush=True)
    write_json(out / "config.json", {**vars(args), "baseline": str(args.baseline),
                                      "out": str(out)})
    results = []
    if args.section in ("both", "attention"):
        results.extend(attention_comparison(args, out / "attention"))
    if args.section in ("both", "model"):
        results.extend(model_comparison(args, out / "transformer"))
    counts = {s: sum(r["status"] == s for r in results)
              for s in sorted({r["status"] for r in results})}
    write_json(out / "run_summary.json", counts)
    print(f"\nResults: {out}\n{counts}", flush=True)
    return int(any(r["status"] == "ERROR" for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
