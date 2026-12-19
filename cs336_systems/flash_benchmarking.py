"""CS336 A2 P28: FlashAttention-2 benchmarking (learner scaffold).

Complete only the three bench_* functions. They must return elapsed GPU
milliseconds using triton.testing.do_bench. The driver handles the sweep,
inputs, method selection, CSV and OOMs.

Run a small smoke test before the full 80-configuration sweep.
"""

from __future__ import annotations

import argparse
import csv
import gc
import itertools
import math
from datetime import datetime
from pathlib import Path

import torch
from triton.testing import do_bench

from cs336_systems.flash_attention_triton import FlashAttentionTriton


SEQ_LENGTHS = [2**i for i in range(7, 17)]
HEAD_DIMS = [16, 32, 64, 128]
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def pytorch_attention(q, k, v):
    """Regular (unfused), causal attention; no SDPA/FlashAttention dispatch."""
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    q_rows = torch.arange(q.shape[-2], device=q.device)
    k_rows = torch.arange(k.shape[-2], device=k.device)
    scores = scores.masked_fill(q_rows[:, None] < k_rows[None, :], float("-inf"))
    return torch.softmax(scores, dim=-1) @ v


def flash_attention(q, k, v):
    return FlashAttentionTriton.apply(q, k, v, True)


# Add a separate entry when the optional Triton backward is implemented.
IMPLEMENTATIONS = {
    "pytorch": pytorch_attention,
    "flash_compiled": flash_attention,
}


def bench_forward(attention, q, k, v, dout, *, warmup_ms, rep_ms):
    """TODO (learner): measure training forward only, in milliseconds.

    Inputs already exist and require gradients. Use do_bench; do not include
    backward or random input generation. Exclude first-call compilation.
    """

    def run():
        return attention(q, k, v)

    run()
    torch.cuda.synchronize()    

    return do_bench(run, warmup=warmup_ms, rep=rep_ms)

def bench_backward(attention, q, k, v, dout, *, warmup_ms, rep_ms):
    """TODO (learner): measure backward only, in milliseconds.

    Prepare the forward result outside the measured callable. It must support
    repeated backward calls without freeing the required graph or accumulating
    gradients across repetitions. Exclude first-call compilation.
    """
    out = attention(q, k, v)

    def run():
        out.backward(dout, retain_graph=True)

    run()
    torch.cuda.synchronize()

    q.grad = None
    k.grad = None
    v.grad = None

    return do_bench(
        run,
        warmup=warmup_ms,
        rep=rep_ms,
        grad_to_none=[q, k, v],
    )


def bench_forward_backward(attention, q, k, v, dout, *, warmup_ms, rep_ms):
    """TODO (learner): measure a complete fresh forward + backward per call.

    Inputs already exist. Exclude compilation and avoid persistent gradient
    accumulation. Return milliseconds measured by do_bench, not fw + bw.
    """
    def run():
        out = attention(q, k, v)
        out.backward(dout)

    run()
    torch.cuda.synchronize()

    q.grad = None
    k.grad = None
    v.grad = None

    return do_bench(
        run,
        warmup=warmup_ms,
        rep=rep_ms,
        grad_to_none=[q, k, v],
    )


BENCHMARKS = {
    "forward": bench_forward,
    "backward": bench_backward,
    "forward_backward": bench_forward_backward,
}


def make_inputs(seq_len, head_dim, dtype, device, seed):
    """Generate identical inputs for each method and mode at a given shape."""
    generator = torch.Generator(device=device).manual_seed(seed)
    shape = (1, seq_len, head_dim)

    def tensor(requires_grad):
        return torch.randn(
            shape, dtype=dtype, device=device, generator=generator,
            requires_grad=requires_grad,
        )

    return tensor(True), tensor(True), tensor(True), tensor(False)


def is_oom(exc):
    """Recognize CUDA OOM even when surfaced through a compilation wrapper."""
    visited = set()
    while exc is not None and id(exc) not in visited:
        visited.add(id(exc))
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
        if "CUDA out of memory" in str(exc):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def run_case(impl, mode, seq_len, head_dim, dtype_name, args, device):
    try:
        inputs = make_inputs(seq_len, head_dim, DTYPES[dtype_name], device, args.seed)
        elapsed = BENCHMARKS[mode](
            IMPLEMENTATIONS[impl], *inputs,
            warmup_ms=args.warmup_ms, rep_ms=args.rep_ms,
        )
        torch.cuda.synchronize(device)
        elapsed = float(elapsed)
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError(f"Invalid benchmark latency: {elapsed}")
        return "ok", elapsed, ""
    except Exception as exc:
        if not is_oom(exc):
            raise  # Do not hide implementation bugs, unsupported ops, or TODOs.
        return "oom", "", str(exc).splitlines()[0]
    finally:
        # Release inputs and any partial state before the next measurement.
        # The driver also collects after this frame has returned.
        if "inputs" in locals():
            del inputs


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-lens", nargs="+", type=int, default=SEQ_LENGTHS)
    parser.add_argument("--head-dims", nargs="+", type=int, default=HEAD_DIMS)
    parser.add_argument("--dtypes", nargs="+", choices=DTYPES, default=list(DTYPES))
    parser.add_argument("--impls", nargs="+", choices=IMPLEMENTATIONS, default=list(IMPLEMENTATIONS))
    parser.add_argument("--modes", nargs="+", choices=BENCHMARKS, default=list(BENCHMARKS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup-ms", type=int, default=25)
    parser.add_argument("--rep-ms", type=int, default=100)
    parser.add_argument("--seed", type=int, default=336)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if any(n <= 0 for n in args.seq_lens + args.head_dims):
        parser.error("Sequence lengths and head dimensions must be positive.")
    if min(args.warmup_ms, args.rep_ms) <= 0:
        parser.error("Timing durations must be positive.")
    return args


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required.")
    torch.cuda.set_device(device)
    device = torch.device("cuda", torch.cuda.current_device())
    if "bf16" in args.dtypes and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support BF16; use --dtypes fp32.")

    # Match the current Triton forward's IEEE float32 dot-product policy.
    torch.set_float32_matmul_precision("highest")

    output = args.output or Path(
        "data/benchmarks",
        datetime.now().strftime("flash_%Y%m%d_%H%M%S_%f"),
        "results.csv",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "impl", "mode", "batch_size", "seq_len", "head_dim", "dtype",
        "causal", "latency_ms", "status", "error", "gpu", "torch_version",
        "warmup_ms", "rep_ms",
    ]
    gpu = torch.cuda.get_device_name(device)
    total = math.prod(map(len, (
        args.seq_lens, args.head_dims, args.dtypes, args.impls, args.modes,
    )))
    print(f"GPU: {gpu}; {total} measurements; output: {output}", flush=True)
    cases = itertools.product(
        args.seq_lens, args.head_dims, args.dtypes, args.impls, args.modes,
    )
    with output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        f.flush()
        for index, (seq_len, head_dim, dtype_name, impl, mode) in enumerate(cases, 1):
            status, elapsed, error = run_case(
                impl, mode, seq_len, head_dim, dtype_name, args, device,
            )
            writer.writerow(dict(
                impl=impl, mode=mode, batch_size=1, seq_len=seq_len,
                head_dim=head_dim, dtype=dtype_name, causal=True,
                latency_ms=elapsed, status=status, error=error, gpu=gpu,
                torch_version=torch.__version__, warmup_ms=args.warmup_ms,
                rep_ms=args.rep_ms,
            ))
            f.flush()
            print(
                f"[{index}/{total}] {impl} {mode} N={seq_len} d={head_dim} "
                f"{dtype_name}: {elapsed if status == 'ok' else status} "
                f"{'ms' if status == 'ok' else ''}", flush=True,
            )
            gc.collect()
            torch.cuda.empty_cache()
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
