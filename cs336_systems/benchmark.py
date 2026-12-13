#!/usr/bin/env python3
"""CS336 Spring 2026 A2 §2.1.3: benchmark infrastructure, not written answers.

Run from assignment2-systems with its uv environment:
  uv run --locked python /path/to/a2_benchmark.py --model small --mode full
  uv run --locked python /path/to/a2_benchmark.py --sweep --models small medium

Default sweep: all three modes, warmups 5/0/1/2, ten measured steps.
A separate process is used per case. No model weights or datasets are saved.
"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics
import subprocess
import sys
from timeit import default_timer as timer

MODELS = {
    "small": (768, 3072, 12, 12),
    "medium": (1024, 4096, 24, 16),
    "large": (1280, 5120, 36, 20),
    "xl": (2560, 10240, 32, 32),
    "10B": (4608, 12288, 50, 36),
}
MODES = ("forward", "forward_backward", "full")
TIMES = ("forward_ms", "backward_ms", "optimizer_ms", "step_ms")


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def config(args):
    d, f, l, h = MODELS[args.model]
    return dict(vocab_size=args.vocab_size, context_length=args.context_length,
                d_model=d, d_ff=f, num_layers=l, num_heads=h)


def run_case(args, out):
    import torch
    from cs336_basics.model import BasicsTransformerLM
    from cs336_basics.nn_utils import cross_entropy
    from cs336_basics.optimizer import AdamW

    cfg = config(args)
    meta = dict(model=args.model, mode=args.mode, warmup=args.warmup,
                steps=args.steps, batch_size=args.batch_size, seed=args.seed,
                dtype="float32", tf32=False, lr=args.lr,
                optimizer="staff AdamW" if args.mode == "full" else None,
                config=cfg, torch_version=torch.__version__,
                cuda_version=torch.version.cuda, python=sys.version,
                model_source=sys.modules[BasicsTransformerLM.__module__].__file__,
                timing_scope="forward includes loss in training modes; "
                             "step includes zero_grad and phase synchronization",
                gpu_requested=args.device)
    write_json(out / "config.json", meta)
    rows = []
    summary = dict(model=args.model, mode=args.mode, warmup=args.warmup,
                   steps=args.steps, batch_size=args.batch_size,
                   context_length=args.context_length, vocab_size=args.vocab_size)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        device = torch.device(args.device)
        if device.type != "cuda":
            raise ValueError("This assignment benchmark requires a CUDA device")
        torch.cuda.set_device(device)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.set_default_dtype(torch.float32)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        free, total = torch.cuda.mem_get_info(device)
        meta.update(gpu=torch.cuda.get_device_name(device),
                    gpu_total_bytes=total, gpu_free_before_bytes=free)
        # Teacher model: untied embeddings, three SwiGLU projections, two norms/block.
        d, f, l, _ = MODELS[args.model]
        p = 2 * args.vocab_size * d + l * (4*d*d + 3*d*f + 2*d) + d
        lower = p * {"forward": 4, "forward_backward": 8, "full": 16}[args.mode]
        meta.update(estimated_parameters=p, state_lower_bound_bytes=lower)
        write_json(out / "config.json", meta)
        summary.update(gpu=meta["gpu"], parameter_estimate=p,
                       state_lower_bound_bytes=lower)
        if lower > free:
            summary.update(status="SKIP_CAPACITY_ESTIMATE",
                           detail="Minimum model state exceeds available GPU memory; not an observed OOM")
            write_json(out / "summary.json", summary)
            print(json.dumps(summary))
            return 0

        model = BasicsTransformerLM(**cfg).to(device)
        model.train(args.mode != "forward")
        actual = sum(p.numel() for p in model.parameters())
        summary["parameters"] = actual
        if actual != p:
            raise RuntimeError(f"Unexpected parameter count: estimated={p}, actual={actual}")
        x = torch.randint(args.vocab_size, (args.batch_size, args.context_length), device=device)
        y = torch.randint(args.vocab_size, x.shape, device=device)
        opt = AdamW(model.parameters(), lr=args.lr) if args.mode == "full" else None

        def sync():
            torch.cuda.synchronize(device)

        def step(i):
            sync()
            torch.cuda.reset_peak_memory_stats(device)
            t0 = timer()
            if args.mode != "forward":
                model.zero_grad(set_to_none=True)
            sync()
            t1 = timer()
            if args.mode == "forward":
                with torch.no_grad():
                    logits = model(x)
                loss = None
            else:
                logits = model(x)
                loss = cross_entropy(logits, y)
            sync()
            t2 = timer()
            if loss is not None:
                loss.backward()
            sync()
            t3 = timer()
            if opt is not None:
                opt.step()
            sync()
            t4 = timer()
            row = dict(step=i, forward_ms=1000*(t2-t1),
                       backward_ms=1000*(t3-t2) if loss is not None else None,
                       optimizer_ms=1000*(t4-t3) if opt is not None else None,
                       step_ms=1000*(t4-t0),
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                       tokens_per_s=x.numel()/(t4-t0))
            # Locals (including logits and loss) die before the next iteration.
            return row

        for i in range(args.warmup):
            step(i)
        for i in range(args.steps):
            row = step(i)
            rows.append(row)
            print(f"step {i+1}/{args.steps}: {row['step_ms']:.3f} ms", flush=True)
        summary["status"] = "OK"
        for key in (*TIMES, "tokens_per_s"):
            values = [r[key] for r in rows if r[key] is not None]
            if values:
                summary[key + "_mean"] = statistics.mean(values)
                summary[key + "_std"] = statistics.stdev(values) if len(values) > 1 else None
        for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
            summary[key] = max(r[key] for r in rows)
        return_code = 0
    except torch.OutOfMemoryError as exc:
        summary.update(status="OOM", detail=str(exc))
        return_code = 0
    except Exception as exc:
        summary.update(status="ERROR", detail=f"{type(exc).__name__}: {exc}")
        return_code = 1
    summary["completed_steps"] = len(rows)
    write_csv(out / "metrics.csv", rows)
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return return_code


def sweep(args, out):
    summaries = []
    failed = False
    for model in args.models:
        for mode in args.modes:
            for warmup in args.warmups:
                case = out / f"{model}_{mode}_w{warmup}"
                case.mkdir()
                cmd = [sys.executable, str(Path(__file__).resolve()), "--model", model,
                       "--mode", mode, "--warmup", str(warmup),
                       "--steps", str(args.steps), "--batch-size", str(args.batch_size),
                       "--context-length", str(args.context_length),
                       "--vocab-size", str(args.vocab_size), "--seed", str(args.seed),
                       "--lr", str(args.lr), "--device", args.device, "--out", str(case)]
                print(f"\n=== {case.name} ===", flush=True)
                with (out / f"{case.name}.log").open("w") as log:
                    p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True, bufsize=1)
                    for line in p.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                    rc = p.wait()
                result_path = case / "summary.json"
                if result_path.exists():
                    row = json.loads(result_path.read_text())
                else:
                    row = dict(model=model, mode=mode, warmup=warmup, status="ERROR",
                               detail=f"Child exited {rc} without summary; see run.log")
                summaries.append(row)
                write_csv(out / "summary.csv", summaries)
                failed |= rc != 0 or row.get("status") == "ERROR"
    print(f"\nResults: {out / 'summary.csv'}")
    return int(failed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, default="small")
    p.add_argument("--mode", choices=MODES, default="full")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--context-length", type=int, default=512)
    p.add_argument("--vocab-size", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path)
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    p.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    p.add_argument("--warmups", type=int, nargs="+", default=[5, 0, 1, 2])
    args = p.parse_args()
    if min(args.steps, args.batch_size, args.context_length, args.vocab_size) <= 0:
        p.error("steps, batch size, context length and vocabulary must be positive")
    if args.warmup < 0 or min(args.warmups) < 0:
        p.error("warmup counts must be nonnegative")
    out = (args.out or Path("data/benchmarks") /
           datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Do not mix results from separate invocations.
    if any(out.iterdir()):
        p.error(f"Output directory is not empty: {out}")
    print(f"Output: {out}", flush=True)
    return sweep(args, out) if args.sweep else run_case(args, out)


if __name__ == "__main__":
    raise SystemExit(main())
