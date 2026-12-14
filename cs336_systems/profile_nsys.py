"""CS336 A2 §2.1.4: Nsight Systems profiling, using the staff model.

Run from repo root with the existing A1 Python + A2 PYTHONPATH, or uv.
Default: small, T=256/512/1024, inference and complete training.
Each case has a fresh process, unprofiled baseline, and one captured step.
"""
import argparse
from contextlib import nullcontext
from datetime import datetime
import functools
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from timeit import default_timer as timer

from cs336_systems.benchmark import MODELS, write_csv, write_json

REPORTS = ("cuda_gpu_kern_sum", "cuda_gpu_trace", "nvtx_gpu_proj_sum", "nvtx_kern_sum")


def worker(args, out):
    import torch
    import cs336_basics.model as staff
    from cs336_basics.nn_utils import cross_entropy
    from cs336_basics.optimizer import AdamW
    from einops import einsum

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    d, f, l, h = MODELS[args.model]
    cfg = dict(vocab_size=args.vocab_size, context_length=args.length,
               d_model=d, d_ff=f, num_layers=l, num_heads=h)
    free, total = torch.cuda.mem_get_info(device)
    meta = dict(model=args.model, length=args.length, mode=args.mode,
                batch_size=args.batch_size, seed=args.seed, warmup=args.warmup,
                baseline_steps=args.baseline_steps, config=cfg, dtype="float32",
                tf32=False, gpu=torch.cuda.get_device_name(device),
                torch_version=torch.__version__, cuda_version=torch.version.cuda,
                model_source=staff.__file__, gpu_total_bytes=total,
                gpu_free_before_bytes=free, optimizer="staff AdamW")
    write_json(out / "config.json", meta)
    result = dict(model=args.model, length=args.length, mode=args.mode)
    try:
        model = staff.BasicsTransformerLM(**cfg).to(device)
        model.train(args.mode == "full")
        x = torch.randint(args.vocab_size, (args.batch_size, args.length), device=device)
        y = torch.randint(args.vocab_size, x.shape, device=device)
        opt = AdamW(model.parameters(), lr=1e-3) if args.mode == "full" else None
        sync = lambda: torch.cuda.synchronize(device)
        nvtx = torch.cuda.nvtx

        def step(tag=False):
            def rng(name):
                return nvtx.range(name) if tag else nullcontext()
            times = {}
            sync()
            torch.cuda.reset_peak_memory_stats(device)
            start = timer()
            with rng("step"):
                with rng("zero_grad"):
                    if opt is not None:
                        opt.zero_grad(set_to_none=True)
                    sync()
                t0 = timer()
                with rng("forward"):
                    if opt is None:
                        with torch.no_grad():
                            logits = model(x)
                    else:
                        logits = model(x)
                    sync()
                t1 = timer()
                times["forward_ms"] = (t1-t0)*1000
                if opt is not None:
                    with rng("loss"):
                        loss = cross_entropy(logits, y)
                        sync()
                    t2 = timer()
                    with rng("backward"):
                        loss.backward()
                        sync()
                    t3 = timer()
                    with rng("optimizer"):
                        opt.step()
                        sync()
                    t4 = timer()
                    times.update(loss_ms=(t2-t1)*1000,
                                 forward_with_loss_ms=(t2-t0)*1000,
                                 backward_ms=(t3-t2)*1000,
                                 optimizer_ms=(t4-t3)*1000)
            times.update(step_ms=(timer()-start)*1000,
                         peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                         peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
            return times

        # Stop if allocator reservation exceeds initially available VRAM minus
        # headroom. This is a capacity guard, not proof of physical residency.
        budget = max(0, free - int(args.headroom_gib * 2**30))
        def guard(row):
            if row["peak_reserved_bytes"] > budget:
                result.update(status="SKIP_VRAM_GUARD", last_step=row,
                              detail=f"peak reserved exceeds budget {budget} bytes")
                write_json(out / "result.json", result)
                return False
            return True

        for _ in range(args.warmup):
            if not guard(step()):
                return 0
        baseline = []
        for _ in range(args.baseline_steps):
            row = step()
            baseline.append(row)
            if not guard(row):
                return 0
        write_csv(out / "baseline.csv", baseline)
        result["baseline_mean"] = {k: statistics.mean(r[k] for r in baseline)
                                   for k in baseline[0]}
        # Match the pinned teacher SDPA expression exactly; only add labels.
        # The original function accepts uppercase Q/K/V keyword arguments.
        def annotated_sdpa(Q, K, V, mask=None):
            with nvtx.range("attention"):
                with nvtx.range("attention/QK_matmul"):
                    scores = einsum(Q, K, "... query d_k, ... key d_k -> ... query key")
                with nvtx.range("attention/scale"):
                    scores = scores / math.sqrt(K.shape[-1])
                if mask is not None:
                    with nvtx.range("attention/mask"):
                        scores = torch.where(mask, scores, float("-inf"))
                with nvtx.range("attention/softmax"):
                    weights = staff.softmax(scores, dim=-1)
                with nvtx.range("attention/PV_matmul"):
                    return einsum(weights, V, "... query key, ... key d_v ->  ... query d_v")

        original_sdpa = staff.scaled_dot_product_attention
        def annotate_module(cls):
            old = cls.forward
            @functools.wraps(old)
            def wrapped(self, *a, **kw):
                with nvtx.range(cls.__name__):
                    return old(self, *a, **kw)
            cls.forward = wrapped
            return cls, old

        originals = []
        try:
            for name in ("Linear", "Embedding", "RMSNorm", "RotaryEmbedding",
                         "TransformerBlock", "SwiGLU", "CausalMultiHeadSelfAttention"):
                originals.append(annotate_module(getattr(staff, name)))
            staff.scaled_dot_product_attention = annotated_sdpa
            sync()
            torch.cuda.profiler.start()
            try:
                captured = step(tag=True)
                sync()
            finally:
                torch.cuda.profiler.stop()
            result.update(status="OK", captured=captured)
            if captured["peak_reserved_bytes"] > budget:
                result["warning"] = "Captured peak exceeded VRAM guard; inspect memory pressure."
        finally:
            staff.scaled_dot_product_attention = original_sdpa
            for cls, old in originals:
                cls.forward = old
    except torch.OutOfMemoryError as exc:
        result.update(status="OOM", detail=str(exc))
    except Exception as exc:
        result.update(status="ERROR", detail=f"{type(exc).__name__}: {exc}")
        write_json(out / "result.json", result)
        raise
    write_json(out / "result.json", result)
    return 0


def run_logged(cmd, log):
    with log.open("w") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    return p.returncode


def launch(args, out):
    nsys = shutil.which(args.nsys)
    if not nsys:
        raise SystemExit("nsys not on PATH; install Nsight Systems CLI or pass --nsys /path/to/nsys")
    (out / "nsys_version.txt").write_text(subprocess.check_output([nsys, "--version"], text=True))
    index = []
    for model in args.models:
        for length in args.lengths:
            for mode in args.modes:
                case = out / f"{model}_T{length}_{mode}"
                case.mkdir()
                prefix = case / "trace"
                print(f"=== {case.name} ===", flush=True)
                cmd = [nsys, "profile", "--trace=cuda,nvtx,cublas", "--sample=none",
                       "--cpuctxsw=none", "--capture-range=cudaProfilerApi",
                       "--capture-range-end=stop", "-o", str(prefix),
                       sys.executable, "-m", "cs336_systems.profile_nsys",
                       "--worker", "--out", str(case), "--model", model,
                       "--length", str(length), "--mode", mode,
                       "--device", args.device, "--batch-size", str(args.batch_size),
                       "--vocab-size", str(args.vocab_size), "--seed", str(args.seed),
                       "--warmup", str(args.warmup), "--baseline-steps", str(args.baseline_steps),
                       "--headroom-gib", str(args.headroom_gib)]
                write_json(case / "command.json", cmd)
                rc = run_logged(cmd, case / "profile.log")
                result_path = case / "result.json"
                result = json.loads(result_path.read_text()) if result_path.exists() else {}
                status = result.get("status", "ERROR")
                report = prefix.with_suffix(".nsys-rep")
                if not report.exists():
                    report = prefix.with_suffix(".qdrep")
                row = dict(model=model, length=length, mode=mode, status=status,
                           profile_rc=rc, case=case.name, detail=result.get("detail", ""))
                if status == "OK":
                    if rc or not report.exists():
                        row.update(status="ERROR", detail="Profile command failed or report missing")
                    else:
                        row["report"] = report.name
                        for report_name in REPORTS:
                            # Save CSV stdout separately from stderr diagnostics.
                            with (case / (report_name + ".csv")).open("w") as f, \
                                 (case / (report_name + ".stderr.log")).open("w") as err:
                                p = subprocess.run([nsys, "stats", "--report", report_name,
                                                    "--format", "csv", str(report)],
                                                   stdout=f, stderr=err)
                            row[report_name + "_rc"] = p.returncode
                        for k, v in result.get("baseline_mean", {}).items():
                            row["baseline_" + k] = v
                        for k, v in result.get("captured", {}).items():
                            row["captured_" + k] = v
                index.append(row)
                write_csv(out / "index.csv", index)
                print(f"{row['status']}: {case}", flush=True)
                if row["status"] == "ERROR":
                    print(f"Inspect {case / 'profile.log'} before continuing.", flush=True)
                    return 1
    print(f"Results: {out / 'index.csv'}", flush=True)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=MODELS, default=["small"])
    p.add_argument("--lengths", nargs="+", type=int, default=[256, 512, 1024])
    p.add_argument("--modes", nargs="+", choices=["forward", "full"], default=["forward", "full"])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--vocab-size", type=int, default=10000)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--baseline-steps", type=int, default=3)
    p.add_argument("--headroom-gib", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--nsys", default="nsys")
    p.add_argument("--out", type=Path)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--model", choices=MODELS, default="small", help=argparse.SUPPRESS)
    p.add_argument("--length", type=int, default=256, help=argparse.SUPPRESS)
    p.add_argument("--mode", choices=["forward", "full"], default="full", help=argparse.SUPPRESS)
    args = p.parse_args()
    if min(args.batch_size, args.vocab_size, args.baseline_steps, args.warmup) <= 0:
        p.error("batch, vocabulary, baseline steps and warmup must be positive")
    if args.headroom_gib < 0 or any(t <= 128 or t & (t-1) for t in args.lengths + [args.length]):
        p.error("lengths must be powers of two >128; headroom must be nonnegative")
    out = (args.out or Path("data/profiles") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not args.worker and any(out.iterdir()):
        p.error("output directory must be empty")
    return worker(args, out) if args.worker else launch(args, out)


if __name__ == "__main__":
    raise SystemExit(main())
