"""CS336 A2: profile the existing FA2 forward kernel across head dimensions.

Run from the repository root: uv run python -m cs336_systems.flash_profile
Requires CUDA and the Linux/WSL Nsight Compute CLI (ncu).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

SECTIONS = (
    "SpeedOfLight", "ComputeWorkloadAnalysis", "MemoryWorkloadAnalysis",
    "LaunchStats", "Occupancy", "SchedulerStats", "WarpStateStats",
    "InstructionStats",
)
WARMUP = 3


def worker(n: int, d: int, device: str) -> None:
    import torch
    from cs336_systems.flash_attention_triton import FlashAttentionTriton

    dev = torch.device(device)
    torch.cuda.set_device(dev)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is unavailable on this device.")
    g = torch.Generator(device=dev).manual_seed(336)
    q, k, v = [
        torch.randn((1, n, d), device=dev, dtype=torch.bfloat16,
                    generator=g, requires_grad=True)
        for _ in range(3)
    ]
    for _ in range(WARMUP):
        out = FlashAttentionTriton.apply(q, k, v, True)
    torch.cuda.synchronize(dev)
    # Only this matching kernel launch will be profiled by ncu.
    out = FlashAttentionTriton.apply(q, k, v, True)
    torch.cuda.synchronize(dev)
    print(f"GPU={torch.cuda.get_device_name(dev)} torch={torch.__version__} "
          f"N={n} d={d} dtype=bf16 output={tuple(out.shape)}", flush=True)


def capture(args: argparse.Namespace) -> None:
    ncu = shutil.which(args.ncu)
    if ncu is None:
        raise SystemExit("ncu not found. Install/locate Nsight Compute in this CUDA environment, "
                         "then pass --ncu /path/to/ncu.")
    root = args.output or Path("data/benchmarks") / (
        "flash_ncu_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    version = subprocess.check_output([ncu, "--version"], text=True)
    metadata = {
        "seq_len": args.seq_len, "head_dims": args.head_dims,
        "batch_size": 1, "dtype": "bf16", "causal": True,
        "device": args.device, "warmup_launches": WARMUP,
        "kernel": "flash_forward_kernel", "sections": SECTIONS,
        "ncu_version": version,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    (root / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Results: {root}", flush=True)

    for d in args.head_dims:
        prefix = root / f"d{d}"
        report = prefix.with_suffix(".ncu-rep")
        cmd = [
            ncu, "--target-processes", "all", "--kernel-name",
            "regex:flash_forward_kernel", "--launch-skip", str(WARMUP),
            "--launch-count", "1", "--export", str(prefix),
        ]
        for section in SECTIONS:
            cmd += ["--section", section]
        cmd += [
            sys.executable, "-m", "cs336_systems.flash_profile", "--worker",
            "--seq-len", str(args.seq_len), "--head-dims", str(d),
            "--device", args.device,
        ]
        print(f"\n=== Profiling d={d} ===", flush=True)
        process = subprocess.run(cmd, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True)
        prefix.with_suffix(".txt").write_text(process.stdout)
        print(process.stdout, flush=True)
        process.check_returncode()
        if not report.is_file():
            raise RuntimeError(f"No report generated for d={d}; check the profiling log.")
        for page in ("raw", "details"):
            result = subprocess.run(
                [ncu, "--import", str(report), "--page", page, "--csv"],
                check=True, capture_output=True, text=True,
            )
            if "flash_forward_kernel" not in result.stdout:
                raise RuntimeError(f"Missing target kernel in d={d} {page} export.")
            (root / f"d{d}_{page}.csv").write_text(result.stdout)
    print(f"\nAll profiles saved: {root}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-len", type=int, default=8192)
    parser.add_argument("--head-dims", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ncu", default="ncu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.seq_len < 1 or any(d not in (16, 32, 64, 128) for d in args.head_dims):
        parser.error("Use a positive sequence length and head dimensions 16/32/64/128.")
    if len(args.head_dims) != len(set(args.head_dims)):
        parser.error("Duplicate head dimensions are not supported.")
    if args.worker:
        if len(args.head_dims) != 1:
            parser.error("Worker expects exactly one head dimension.")
        worker(args.seq_len, args.head_dims[0], args.device)
    else:
        capture(args)


if __name__ == "__main__":
    main()
