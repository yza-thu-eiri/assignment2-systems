"""Raw, paired backward-only benchmark for CS336 A2 Algorithm 2.

Run with the existing project interpreter; no environment setup is needed.
Both methods receive the same Q/K/V/O/dO/L. Forward, random input generation
and first-call compilation are excluded from the measured samples.
"""
import argparse
import csv
import gc
import json
import platform
import subprocess
import time
from pathlib import Path

import torch
import triton

from cs336_systems.flash_attention_backward import compiled_flash_attention_backward
from cs336_systems.flash_attention_backward_triton import flash_attention_backward_triton
from cs336_systems.flash_attention_triton import flash_forward_kernel


DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
BQ, BK, WARPS = 16, 32, 4
FIELDS = [
    "case_id", "nq", "nk", "d", "batch", "dtype", "causal", "backend",
    "backend_order", "sample", "elapsed_ms", "baseline_allocated_bytes",
    "peak_allocated_bytes", "extra_peak_allocated_bytes",
    "end_allocated_bytes", "baseline_reserved_bytes", "peak_reserved_bytes",
]
CASE_FIELDS = [
    "case_id", "nq", "nk", "d", "batch", "dtype", "causal", "backend",
    "backend_order", "status", "first_call_wall_s", "warmups", "samples_written",
    "error_type", "error",
]


def git_head():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def is_oom(exc):
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )


@torch.no_grad()
def shared_inputs(n, d, dtype, causal, seed, device):
    generator = torch.Generator(device=device).manual_seed(seed)
    q, k, v, dout = (
        torch.randn((1, n, d), dtype=dtype, device=device, generator=generator)
        for _ in range(4)
    )
    out = torch.empty_like(q)
    lse = torch.empty((1, n), device=device, dtype=torch.float32)
    flash_forward_kernel[(triton.cdiv(n, BQ), 1)](
        q, k, v, out, lse, n, n, d,
        *q.stride(), *k.stride(), *v.stride(),
        *out.stride(), *lse.stride(), d ** -0.5,
        Bq=BQ, Bk=BK, Bd=max(16, triton.next_power_of_2(d)),
        is_causal=causal, num_warps=WARPS,
    )
    torch.cuda.synchronize(device)
    return q, k, v, out, dout, lse


def backward(backend, args, causal):
    if backend == "compiled":
        grads = compiled_flash_attention_backward(*args, causal)
        # Same output dtype contract as the existing autograd wrapper.
        return tuple(g.to(x.dtype) for g, x in zip(grads, args[:3]))
    return flash_attention_backward_triton(*args, causal)


def log_case(writer, handle, row):
    writer.writerow(row)
    handle.flush()
    print(json.dumps(row, ensure_ascii=False), flush=True)


@torch.no_grad()
def measure(backend, inputs, case, warmups, repeats, device, writer, handle):
    status = dict(case, backend=backend, status="OK", first_call_wall_s="",
                  warmups=warmups, samples_written=0, error_type="", error="")
    try:
        # Reset compiler specialization bookkeeping between shapes. Reuse the
        # existing compiled function; first-call compilation is not timed.
        if backend == "compiled":
            torch.compiler.reset()
        cleanup()
        torch.cuda.synchronize(device)
        before = time.perf_counter()
        output = backward(backend, inputs, case["causal"])
        torch.cuda.synchronize(device)
        status["first_call_wall_s"] = time.perf_counter() - before
        del output
        for _ in range(warmups):
            output = backward(backend, inputs, case["causal"])
            torch.cuda.synchronize(device)
            del output

        for i in range(repeats):
            # Previous outputs have been released; inputs and shared forward
            # tensors remain live. Peak allocated includes the returned grads.
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(device)
            initial_alloc = torch.cuda.memory_allocated(device)
            initial_reserved = torch.cuda.memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)
            start.record()
            output = backward(backend, inputs, case["causal"])
            end.record()
            end.synchronize()
            peak = torch.cuda.max_memory_allocated(device)
            row = dict(case, backend=backend, sample=i,
                       elapsed_ms=start.elapsed_time(end),
                       baseline_allocated_bytes=initial_alloc,
                       peak_allocated_bytes=peak,
                       extra_peak_allocated_bytes=peak - initial_alloc,
                       end_allocated_bytes=torch.cuda.memory_allocated(device),
                       baseline_reserved_bytes=initial_reserved,
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
            writer.writerow(row)
            handle.flush()
            status["samples_written"] += 1
            del output
    except Exception as exc:
        status["status"] = "OOM" if is_oom(exc) else "ERROR"
        status["error_type"] = type(exc).__name__
        status["error"] = str(exc)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+",
                        default=[256, 1024, 4096, 8192, 16384])
    parser.add_argument("--dims", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--dtypes", nargs="+", choices=DTYPES, default=["fp32", "bf16"])
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=336)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--non-causal", action="store_true")
    args = parser.parse_args()
    if min(args.lengths + args.dims + [args.repeats]) <= 0 or args.warmups < 0:
        parser.error("lengths, dims, repeats must be positive and warmups nonnegative")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("CUDA is required")
    torch.cuda.set_device(device)
    device = torch.device("cuda", torch.cuda.current_device())
    # FP32 dots in Triton explicitly request IEEE. Use the same precision
    # policy for the compiled PyTorch baseline.
    torch.set_float32_matmul_precision("highest")
    causal = not args.non_causal
    args.output.mkdir(parents=True, exist_ok=False)
    meta = {
        "git_head": git_head(),
        "gpu": torch.cuda.get_device_name(device),
        "gpu_total_bytes": torch.cuda.get_device_properties(device).total_memory,
        "gpu_free_before_bytes": torch.cuda.mem_get_info(device)[0],
        "torch": torch.__version__, "triton": triton.__version__,
        "cuda": torch.version.cuda, "python": platform.python_version(),
        "lengths": args.lengths, "dims": args.dims, "dtypes": args.dtypes,
        "batch": 1, "causal": causal, "seed": args.seed,
        "bq": BQ, "bk": BK, "num_warps": WARPS,
        "warmups_after_first_call": args.warmups, "repeats": args.repeats,
        "fp32_matmul_precision": torch.get_float32_matmul_precision(),
        "scope": "backward only, including D and returned gradients in both cases; shared forward excluded",
        "precision": "compiled FP32 intermediates then cast outputs; Triton FP32 accumulators with input-dtype dot operands",
        "memory": "peak allocated minus baseline allocated; outputs included; reserved bytes also recorded",
        "timing": "one CUDA event pair per call, synchronize before and after, first call excluded",
        "backend_order": "alternates by case",
    }
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (args.output / "samples.csv").open("w", newline="") as sf, (
         args.output / "cases.csv").open("w", newline="") as cf:
        samples, cases = csv.DictWriter(sf, fieldnames=FIELDS), csv.DictWriter(cf, fieldnames=CASE_FIELDS)
        samples.writeheader()
        cases.writeheader()
        case_id = 0
        # Larger cases last, keeping partial results if interrupted.
        for n in args.lengths:
            for d in args.dims:
                for dtype_name in args.dtypes:
                    base = dict(case_id=case_id, nq=n, nk=n, d=d, batch=1,
                                dtype=dtype_name, causal=causal)
                    order = ("compiled", "triton") if case_id % 2 == 0 else ("triton", "compiled")
                    case_id += 1
                    if dtype_name == "bf16" and not torch.cuda.is_bf16_supported():
                        for idx, backend in enumerate(order):
                            log_case(cases, cf, dict(base, backend=backend, backend_order=idx,
                                     status="SKIP", error="BF16 unsupported", samples_written=0))
                        continue
                    cleanup()
                    inputs = None
                    forward_failure = None
                    try:
                        inputs = shared_inputs(n, d, DTYPES[dtype_name], causal, args.seed, device)
                    except Exception as exc:
                        forward_failure = ("OOM" if is_oom(exc) else "ERROR",
                                           type(exc).__name__, str(exc))
                    if forward_failure:
                        kind, typ, msg = forward_failure
                        for idx, backend in enumerate(order):
                            log_case(cases, cf, dict(base, backend=backend, backend_order=idx,
                                     status=kind, error_type=typ,
                                     error="shared forward: " + msg, samples_written=0))
                        cleanup()
                        if kind == "ERROR":
                            raise RuntimeError(msg)
                        continue
                    for idx, backend in enumerate(order):
                        case = dict(base, backend_order=idx)
                        status = measure(backend, inputs, case, args.warmups, args.repeats,
                                         device, samples, sf)
                        log_case(cases, cf, status)
                        cleanup()
                        if status["status"] == "ERROR":
                            raise RuntimeError(status["error"])
                    del inputs
                    cleanup()
    print(f"Raw results: {args.output}", flush=True)


if __name__ == "__main__":
    main()
