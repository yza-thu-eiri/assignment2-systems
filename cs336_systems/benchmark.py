#!/usr/bin/env python3
"""CS336 Spring 2026 A2 §2.1.3 / §2.1.5 / §2.1.6: benchmark infrastructure, not written answers.

Run from assignment2-systems:
  python -m cs336_systems.benchmark --model small --mode full
  python -m cs336_systems.benchmark --sweep --models small medium --modes forward_backward --warmups 5 --precisions fp32 bf16 --strict-capacity

Default sweep: all three modes, warmups 5/0/1/2, ten measured steps.
A separate process is used per case. No model weights or datasets are saved.
--memory-profile captures one additional warmed-up step in memory_snapshot.pickle;
the snapshot is separate from the normal timing measurements.
"""
import argparse
import csv
from contextlib import nullcontext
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
PRECISIONS = ("fp32", "bf16")


class CapacityExceeded(RuntimeError):
    """Observed reserved memory above the initial free device memory budget."""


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
    meta = dict(checkpoint_size=args.checkpoint_size, model=args.model, mode=args.mode, warmup=args.warmup,
                steps=args.steps, batch_size=args.batch_size, seed=args.seed,
                compiled=args.compile,
                dtype="float32", precision=args.precision,
                autocast_dtype="bfloat16" if args.precision == "bf16" else None,
                loss_input_dtype="float32", strict_capacity=args.strict_capacity,
                memory_profile=args.memory_profile,
                tf32=False, lr=args.lr,
                optimizer="staff AdamW" if args.mode == "full" else None,
                config=cfg, torch_version=torch.__version__,
                cuda_version=torch.version.cuda, python=sys.version,
                model_source=sys.modules[BasicsTransformerLM.__module__].__file__,
                timing_scope="forward includes loss in training modes; "
                             "step includes zero_grad and phase synchronization",
                gpu_requested=args.device)
    write_json(out / "config.json", meta)
    rows = []
    summary = dict(checkpoint_size=args.checkpoint_size, model=args.model, mode=args.mode, warmup=args.warmup,
                   steps=args.steps, batch_size=args.batch_size,
                   context_length=args.context_length, vocab_size=args.vocab_size,
                   precision=args.precision, compiled=args.compile)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        device = torch.device(args.device)
        if device.type != "cuda":
            raise ValueError("This assignment benchmark requires a CUDA device")
        torch.cuda.set_device(device)
        if args.precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Native CUDA BF16 is not supported on this device")
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.set_default_dtype(torch.float32)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        free, total = torch.cuda.mem_get_info(device)
        meta.update(gpu=torch.cuda.get_device_name(device),
                    gpu_total_bytes=total, gpu_free_before_bytes=free)
        limit = free
        if args.allocator_cap:
            fraction = min(0.90, 0.95 * free / total)
            torch.cuda.set_per_process_memory_fraction(fraction, device)
            limit = int(fraction * total)
            meta["allocator_limit_bytes"] = limit
            summary["allocator_limit_bytes"] = limit
        # Teacher model: untied embeddings, three SwiGLU projections, two norms/block.
        d, f, l, _ = MODELS[args.model]
        p = 2 * args.vocab_size * d + l * (4*d*d + 3*d*f + 2*d) + d
        lower = p * {"forward": 4, "forward_backward": 8, "full": 16}[args.mode]
        meta.update(estimated_parameters=p, state_lower_bound_bytes=lower)
        write_json(out / "config.json", meta)
        summary.update(gpu=meta["gpu"], parameter_estimate=p,
                       state_lower_bound_bytes=lower)
        if lower > limit:
            summary.update(status="SKIP_CAPACITY_ESTIMATE",
                           detail="Minimum model state exceeds available GPU memory; not an observed OOM")
            write_json(out / "summary.json", summary)
            print(json.dumps(summary))
            return 0

        model = BasicsTransformerLM(**cfg)
        if args.checkpoint_size:
            from cs336_systems.checkpoint_benchmark import CheckpointModel
            model = CheckpointModel(model, args.checkpoint_size)
        model = model.to(device)
        model.train(args.mode != "forward")
        actual = sum(p.numel() for p in model.parameters())
        summary["parameters"] = actual
        if actual != p:
            raise RuntimeError(f"Unexpected parameter count: estimated={p}, actual={actual}")
        x = torch.randint(args.vocab_size, (args.batch_size, args.context_length), device=device)
        y = torch.randint(args.vocab_size, x.shape, device=device)
        opt = AdamW(model.parameters(), lr=args.lr) if args.mode == "full" else None

        forward_model = torch.compile(model) if args.compile else model

        def sync():
            torch.cuda.synchronize(device)

        def precision_context():
            if args.precision == "bf16":
                return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            return nullcontext()

        def step(i, validate=False):
            sync()
            torch.cuda.reset_peak_memory_stats(device)
            t0 = timer()
            if args.mode != "forward":
                model.zero_grad(set_to_none=True)
            sync()
            t1 = timer()
            with precision_context():
                if args.mode == "forward":
                    with torch.no_grad():
                        logits = forward_model(x)
                    loss = None
                else:
                    logits = forward_model(x)
                    # The staff loss is a custom function, not F.cross_entropy.
                    # Keep the loss input FP32 for both comparison modes.
                    loss = cross_entropy(logits.float(), y)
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
            if args.strict_capacity and row["peak_reserved_bytes"] > free:
                summary.update(observed_peak_reserved_bytes=row["peak_reserved_bytes"],
                               initial_free_bytes=free)
                raise CapacityExceeded("Reserved memory exceeded initial free device memory; "
                                       "possible oversubscription, not an observed CUDA OOM")
            # Validation is outside the timed region and recorded memory peaks.
            if validate:
                param = next(model.parameters())
                grad = param.grad
                checks = dict(parameter_dtype=str(param.dtype), logits_dtype=str(logits.dtype),
                              loss_dtype=str(loss.dtype) if loss is not None else None,
                              sample_gradient_dtype=str(grad.dtype) if grad is not None else None,
                              loss_finite=bool(torch.isfinite(loss).item()) if loss is not None else None,
                              sample_gradient_finite=bool(torch.isfinite(grad).all().item()) if grad is not None else None)
                summary["dtype_checks"] = checks
                if checks["loss_finite"] is False or checks["sample_gradient_finite"] is False:
                    raise RuntimeError("Non-finite loss or sampled parameter gradient")
            # Locals (including logits and loss) die before the next iteration.
            return row

        warmup_start = timer()
        for i in range(args.warmup):
            step(i)
        summary["warmup_wall_s"] = timer() - warmup_start
        for i in range(args.steps):
            row = step(i, validate=(i == args.steps - 1))
            rows.append(row)
            print(f"step {i+1}/{args.steps}: {row['step_ms']:.3f} ms", flush=True)
        for key in (*TIMES, "tokens_per_s"):
            values = [r[key] for r in rows if r[key] is not None]
            if values:
                summary[key + "_mean"] = statistics.mean(values)
                summary[key + "_std"] = statistics.stdev(values) if len(values) > 1 else None
        for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
            summary[key] = max(r[key] for r in rows)

        if args.memory_profile:
            # Capture an extra step, outside the ordinary timing samples.
            # Warmup and the measured steps have already initialized AdamW state
            # in full mode; the snapshot describes a steady-state training step.
            snapshot = out / "memory_snapshot.pickle"
            sync()
            torch.cuda.memory._record_memory_history(max_entries=1000000)
            try:
                profile_row = step(args.steps)
                sync()
                torch.cuda.memory._dump_snapshot(str(snapshot))
            finally:
                torch.cuda.memory._record_memory_history(enabled=None)
            summary.update(memory_snapshot=snapshot.name,
                           profile_peak_allocated_bytes=profile_row["peak_allocated_bytes"],
                           profile_peak_reserved_bytes=profile_row["peak_reserved_bytes"])
            print(f"Memory snapshot: {snapshot}", flush=True)
        summary["status"] = "OK"
        return_code = 0
    except CapacityExceeded as exc:
        summary.update(status="CAPACITY_EXCEEDED", detail=str(exc))
        return_code = 0
    except torch.OutOfMemoryError as exc:
        summary.update(status="OOM_UNDER_CAP" if args.allocator_cap else "OOM", detail=str(exc))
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
                for precision in (args.precisions or [args.precision]):
                    suffix = f"_{precision}" if args.precisions or precision != "fp32" else ""
                    case = out / f"{model}_{mode}_w{warmup}{suffix}"
                    case.mkdir()
                    cmd = [sys.executable, "-m", "cs336_systems.benchmark", "--model", model,
                           "--mode", mode, "--warmup", str(warmup),
                           "--steps", str(args.steps), "--batch-size", str(args.batch_size),
                           "--context-length", str(args.context_length),
                           "--vocab-size", str(args.vocab_size), "--seed", str(args.seed),
                           "--lr", str(args.lr), "--device", args.device, "--out", str(case),
                           "--precision", precision]
                    if args.checkpoint_size:
                        cmd.extend(["--checkpoint-size", str(args.checkpoint_size)])
                    if args.compile:
                        cmd.append("--compile")
                    if args.allocator_cap:
                        cmd.append("--allocator-cap")
                    if args.strict_capacity:
                        cmd.append("--strict-capacity")
                    if args.memory_profile:
                        cmd.append("--memory-profile")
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
                        row = dict(model=model, mode=mode, warmup=warmup, precision=precision, status="ERROR",
                                   detail=f"Child exited {rc} without summary; see run.log")
                    summaries.append(row)
                    write_csv(out / "summary.csv", summaries)
                    failed |= rc != 0 or row.get("status") == "ERROR"
    print(f"\nResults: {out / 'summary.csv'}")
    return int(failed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-size", type=int, default=0)
    p.add_argument("--model", choices=MODELS, default="small")
    p.add_argument("--mode", choices=MODES, default="full")
    p.add_argument("--precision", choices=PRECISIONS, default="fp32")
    p.add_argument("--precisions", choices=PRECISIONS, nargs="+",
                   help="Run each listed precision in a sweep")
    p.add_argument("--compile", action="store_true", help="Compile the model, not loss or optimizer")
    p.add_argument("--allocator-cap", action="store_true", help="Cap CUDA allocator below initial free memory")
    p.add_argument("--strict-capacity", action="store_true",
                   help="Reject a completed step if peak reserved memory exceeds initial free memory")
    p.add_argument("--memory-profile", action="store_true",
                   help="Save a PyTorch CUDA memory snapshot of one extra warmed-up step")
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
    if args.checkpoint_size < 0:
        p.error("checkpoint size must be nonnegative")
    if args.compile and (args.warmup < 1 or (args.sweep and min(args.warmups) < 1)):
        p.error("compiled runs require warmup to exclude compilation")
    if args.precisions and not args.sweep:
        p.error("--precisions requires --sweep; use --precision for a single case")
    if args.precisions and len(set(args.precisions)) != len(args.precisions):
        p.error("--precisions must not contain duplicates")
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
