"""CS336 A2 §4.1.1: benchmark the existing eager, single-head attention.

Run from the assignment repository:
    python -m cs336_systems.attention_benchmark
Default: B=8, FP32, 20 configurations, 5 warmups, 100 measured FWD/BWD pairs.
Each configuration runs in its own process; failed cases do not stop the sweep.
"""
import argparse
from datetime import datetime
from pathlib import Path
import json
import statistics
import subprocess
import sys
from timeit import default_timer as timer

from cs336_systems.benchmark import write_csv, write_json


class CapacityExceeded(RuntimeError):
    pass


def run_case(args, out):
    import torch
    from cs336_basics.model import scaled_dot_product_attention

    t, d = args.seq_lens[0], args.head_dims[0]
    meta = dict(seq_len=t, head_dim=d, batch_size=8, dtype="float32",
                mask=args.mask, warmup=args.warmup, steps=args.steps,
                compiled=args.compile, strict_capacity=args.strict_capacity,
                device=args.device, seed=args.seed, tf32=False,
                implementation="cs336_basics.model.scaled_dot_product_attention",
                model_source=sys.modules[scaled_dot_product_attention.__module__].__file__,
                torch_version=torch.__version__, cuda_version=torch.version.cuda,
                timing_scope="attention only; fixed dO; CUDA sync after each pass",
                memory_scope="allocated bytes; before forward includes Q/K/V, dO and mask")
    summary = dict(meta)
    rows = []
    stage = "setup"
    phase = "setup"
    iteration = None
    last_pre_backward_bytes = None
    device = None
    cuda_ready = False
    write_json(out / "config.json", meta)

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        device = torch.device(args.device)
        if device.type != "cuda":
            raise ValueError("CUDA device required")
        torch.cuda.set_device(device)
        cuda_ready = True
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.set_default_dtype(torch.float32)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        free, total = torch.cuda.mem_get_info(device)
        meta.update(gpu=torch.cuda.get_device_name(device),
                    gpu_free_before_bytes=free, gpu_total_bytes=total)
        if args.strict_capacity:
            fraction = min(0.90, 0.95 * free / total)
            torch.cuda.set_per_process_memory_fraction(fraction, device)
            meta["allocator_limit_bytes"] = int(fraction * total)
        summary.update(meta)
        write_json(out / "config.json", meta)
        attention = (torch.compile(scaled_dot_product_attention) if args.compile
                     else scaled_dot_product_attention)

        shape = (8, t, d)
        q, k, v = (torch.randn(shape, device=device, requires_grad=True)
                   for _ in range(3))
        dO = torch.randn(shape, device=device)
        mask = None
        if args.mask == "causal":
            pos = torch.arange(t, device=device)
            mask = pos[:, None] >= pos[None, :]
            del pos
        torch.cuda.synchronize(device)

        def one_step():
            nonlocal stage, last_pre_backward_bytes
            stage = "reset"
            last_pre_backward_bytes = None
            for x in (q, k, v):
                x.grad = None
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            base = torch.cuda.memory_allocated(device)

            stage = "forward"
            start = timer()
            output = attention(q, k, v, mask=mask)
            torch.cuda.synchronize(device)
            end = timer()
            forward_ms = (end - start) * 1000
            before_bw = torch.cuda.memory_allocated(device)
            last_pre_backward_bytes = before_bw
            forward_peak = torch.cuda.max_memory_allocated(device)

            stage = "backward"
            start = timer()
            output.backward(dO)
            torch.cuda.synchronize(device)
            end = timer()
            row = dict(forward_ms=forward_ms, backward_ms=(end-start)*1000,
                       before_forward_allocated_bytes=base,
                       before_backward_allocated_bytes=before_bw,
                       forward_live_delta_bytes=before_bw-base,
                       forward_peak_allocated_bytes=forward_peak,
                       step_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       step_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
            if args.strict_capacity and row["step_peak_reserved_bytes"] > free:
                raise CapacityExceeded("Peak reserved exceeds initial free GPU memory")
            # No retain_graph: each measured backward uses a fresh forward graph.
            # Locals die before the next step. Gradient buffers are cleared above.
            return row

        phase = "warmup"
        warmup_start = timer()
        for iteration in range(1, args.warmup + 1):
            one_step()
        summary["warmup_wall_s"] = timer() - warmup_start

        phase = "measurement"
        for iteration in range(1, args.steps + 1):
            row = dict(step=iteration, **one_step())
            rows.append(row)
            if iteration == 1 or iteration % 10 == 0 or iteration == args.steps:
                print(f"step {iteration}/{args.steps}: "
                      f"FW {row['forward_ms']:.3f} ms, BW {row['backward_ms']:.3f} ms",
                      flush=True)

        summary["status"] = "OK"
    except CapacityExceeded as exc:
        summary.update(status="CAPACITY_EXCEEDED", failure_phase=phase,
                       failure_stage=stage, failure_iteration=iteration, detail=str(exc))
    except torch.OutOfMemoryError as exc:
        summary.update(status="OOM_UNDER_CAP" if args.strict_capacity else "OOM", failure_phase=phase, failure_stage=stage,
                       failure_iteration=iteration, detail=str(exc))
    except Exception as exc:
        summary.update(status="ERROR", failure_phase=phase, failure_stage=stage,
                       failure_iteration=iteration,
                       detail=f"{type(exc).__name__}: {exc}")

    if summary["status"] != "OK" and cuda_ready:
        # Preserve observations even if the first warmup fails.
        summary.update(failure_last_before_backward_bytes=last_pre_backward_bytes,
                       failure_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       failure_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    summary["completed_steps"] = len(rows)
    if rows:
        for key in ("forward_ms", "backward_ms"):
            values = [r[key] for r in rows]
            summary[key + "_mean"] = statistics.mean(values)
            summary[key + "_std"] = statistics.stdev(values) if len(values) > 1 else None
        for key in ("before_forward_allocated_bytes", "before_backward_allocated_bytes",
                    "forward_live_delta_bytes"):
            summary[key + "_mean"] = statistics.mean(r[key] for r in rows)
        for key in ("forward_peak_allocated_bytes", "step_peak_allocated_bytes",
                    "step_peak_reserved_bytes"):
            summary[key] = max(r[key] for r in rows)
        if "gpu_free_before_bytes" in meta:
            # A diagnostic only, not proof of OOM or GPU oversubscription.
            summary["reserved_exceeds_initial_free"] = (
                summary["step_peak_reserved_bytes"] > meta["gpu_free_before_bytes"])
    write_csv(out / "metrics.csv", rows)
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return int(summary["status"] == "ERROR")


def sweep(args, out):
    summaries = []
    failed = False
    for t in args.seq_lens:
        for d in args.head_dims:
            case = out / f"T{t}_D{d}"
            cmd = [sys.executable, "-m", "cs336_systems.attention_benchmark",
                   "--case", "--seq-lens", str(t), "--head-dims", str(d),
                   "--warmup", str(args.warmup), "--steps", str(args.steps),
                   "--device", args.device, "--seed", str(args.seed),
                   "--mask", args.mask, "--out", str(case)]
            if args.compile:
                cmd.append("--compile")
            if args.strict_capacity:
                cmd.append("--strict-capacity")
            print(f"\n=== {case.name} ===", flush=True)
            with (out / f"{case.name}.log").open("w") as log:
                with subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
                    for line in proc.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                    rc = proc.wait()
            result = case / "summary.json"
            row = json.loads(result.read_text()) if result.exists() else dict(
                seq_len=t, head_dim=d, batch_size=8, status="ERROR",
                detail=f"child exited {rc} without summary; see {case.name}.log")
            summaries.append(row)
            write_csv(out / "summary.csv", summaries)
            write_json(out / "summary.json", summaries)
            failed |= rc != 0 or row["status"] == "ERROR"
    counts = {status: sum(r["status"] == status for r in summaries)
              for status in sorted({r["status"] for r in summaries})}
    print(f"\n{counts}\nResults: {out / 'summary.csv'}", flush=True)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-lens", type=int, nargs="+",
                        default=[256, 1024, 4096, 8192, 16384])
    parser.add_argument("--head-dims", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--mask", choices=["causal", "none"], default="causal")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compile", action="store_true", help="Use torch.compile on attention")
    parser.add_argument("--strict-capacity", action="store_true", help="Cap CUDA allocator below initial free memory")
    parser.add_argument("--case", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.warmup < 0 or args.steps <= 0
            or min(args.seq_lens + args.head_dims) <= 0):
        parser.error("positive dimensions and steps required; warmup must be nonnegative")
    if (len(set(args.seq_lens)) != len(args.seq_lens)
            or len(set(args.head_dims)) != len(args.head_dims)):
        parser.error("duplicate configurations are not supported")
    if args.compile and args.warmup < 1:
        parser.error("compiled runs require warmup to exclude compilation")
    if args.case and (len(args.seq_lens) != 1 or len(args.head_dims) != 1):
        parser.error("--case requires exactly one configuration")
    out = (args.out or Path("data/experiments/attention") /
           datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        parser.error(f"Output directory not empty: {out}")
    print(f"Output: {out}", flush=True)
    return run_case(args, out) if args.case else sweep(args, out)


if __name__ == "__main__":
    raise SystemExit(main())
