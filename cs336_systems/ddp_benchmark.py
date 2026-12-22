"""CS336 A2 §5.2 and §6: single-node DDP training benchmark.

Run with the existing CUDA environment; use the same model, dtype, and batch
configuration for subsequent DDP variants. Results are JSON lines on stdout.
"""
import argparse
import json
import os
import statistics
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cs336_systems.benchmark import MODELS
from cs336_systems.ddp import FlatDDP, NaiveDDP, OverlapDDP


def emit(obj):
    print(json.dumps(obj, allow_nan=False), flush=True)


def worker(rank, args):
    from cs336_basics.model import BasicsTransformerLM
    from cs336_basics.nn_utils import cross_entropy
    from cs336_basics.optimizer import AdamW

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(args.master_port)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    dist.init_process_group("nccl", rank=rank, world_size=args.world_size)
    try:
        torch.manual_seed(args.seed)
        torch.set_default_dtype(torch.float32)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
        d, f, layers, heads = MODELS[args.model]
        local_bs = args.global_batch_size // args.world_size
        config = dict(vocab_size=args.vocab_size, context_length=args.context_length,
                      d_model=d, d_ff=f, num_layers=layers, num_heads=heads)
        parameter_estimate = 2 * args.vocab_size * d + layers * (4*d*d + 3*d*f + 2*d) + d
        state_lower_bound = parameter_estimate * 4 * torch.empty((), dtype=dtype).element_size()
        free, total = torch.cuda.mem_get_info(device)
        if state_lower_bound > free:
            raise RuntimeError(f"Rank {rank}: minimum model/gradient/optimizer state "
                               f"{state_lower_bound} exceeds free memory {free}")

        # Initialize in FP32 on CPU, then store the complete training state in
        # the requested dtype on each GPU. This is not autocast or master-weight AMP.
        model = BasicsTransformerLM(**config).to(device=device, dtype=dtype)
        ddp = {"naive": NaiveDDP, "flat": FlatDDP, "overlap": OverlapDDP}[args.strategy](model)
        ddp.train()
        if args.sharded:
            from cs336_systems.sharded_optimizer import ShardedOptimizer
            optimizer = ShardedOptimizer(ddp.parameters(), AdamW, lr=args.lr)
        else:
            optimizer = AdamW(ddp.parameters(), lr=args.lr)

        def memory():
            return dict(allocated=torch.cuda.memory_allocated(device),
                        peak=torch.cuda.max_memory_allocated(device))

        initial = memory()
        params = sum(p.numel() for p in ddp.parameters())
        if params != parameter_estimate:
            raise RuntimeError(f"Parameter count mismatch: {params} vs {parameter_estimate}")

        # Each rank deterministically creates the same global random batch and
        # retains only its own disjoint slice. The data setup is not timed.
        generator = torch.Generator().manual_seed(args.seed + 1)
        shape = (args.global_batch_size, args.context_length)
        all_x = torch.randint(args.vocab_size, shape, generator=generator)
        all_y = torch.randint(args.vocab_size, shape, generator=generator)
        start_row = rank * local_bs
        x = all_x[start_row:start_row + local_bs].to(device)
        y = all_y[start_row:start_row + local_bs].to(device)
        del all_x, all_y
        meta = dict(rank=rank, gpu=torch.cuda.get_device_name(device),
                    free_before_bytes=free, total_bytes=total,
                    torch=str(torch.__version__), cuda=torch.version.cuda,
                    nccl=list(torch.cuda.nccl.version()),
                    parameters=params, parameter_dtype=str(next(model.parameters()).dtype),
                    unsharded_estimated_state_bytes=state_lower_bound,
                    model_source=__import__("inspect").getfile(BasicsTransformerLM))
        if rank == 0:
            emit(dict(event="config", strategy=args.strategy, args=vars(args),
                      model_config=config, local_batch_size=local_bs,
                      timing="wall time with CUDA synchronization at phase boundaries except "
                             "backward uses current compute stream synchronization; "
                             "barrier before step excluded; forward includes FP32 loss; "
                             "comm_ms measures final synchronization and averaging (exposed tail); "
                             "overlap communication can execute during backward",
                      precision="full parameter/gradient/AdamW-state dtype; no master weights",
                      nccl_ib_disable=os.environ.get("NCCL_IB_DISABLE")))
        emit(dict(event="rank_ready", **meta))

        def sync():
            torch.cuda.synchronize(device)

        def one_step(i):
            dist.barrier()
            sync()
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            sync()
            t1 = time.perf_counter()
            with torch.cuda.nvtx.range("forward_and_loss"):
                logits = ddp(x)
                loss = cross_entropy(logits.float(), y)
                sync()
            t2 = time.perf_counter()
            with torch.cuda.nvtx.range("backward"):
                loss.backward()
                # Wait only for backward compute, not NCCL's communication stream.
                torch.cuda.current_stream(device).synchronize()
            t3 = time.perf_counter()
            with torch.cuda.nvtx.range("gradient_synchronization"):
                ddp.finish_gradient_synchronization()
                sync()
            before = memory()
            t4 = time.perf_counter()
            with torch.cuda.nvtx.range("optimizer"):
                optimizer.step()
                sync()
            t5 = time.perf_counter()
            after = memory()
            local = optimizer.local_optimizer if args.sharded else optimizer
            state_bytes = sum(v.numel() * v.element_size()
                              for state in local.state.values() for v in state.values()
                              if torch.is_tensor(v) and v.is_cuda)
            loss_value = float(loss.detach().item())
            if not __import__("math").isfinite(loss_value):
                raise RuntimeError(f"Non-finite loss on rank {rank}, step {i}")
            grad_bytes = sum(p.grad.numel() * p.grad.element_size()
                             for p in ddp.parameters() if p.grad is not None)
            return dict(rank=rank, step=i, sharded=args.sharded,
                        init=initial, pre_step=before, post_step=after,
                        optimizer_state_bytes=state_bytes, zero_grad_ms=(t1-t0)*1000,
                        forward_ms=(t2-t1)*1000, backward_ms=(t3-t2)*1000,
                        comm_ms=(t4-t3)*1000, optimizer_ms=(t5-t4)*1000,
                        step_ms=(t5-t0)*1000, loss=loss_value,
                        gradient_bytes=grad_bytes,
                        gradient_tensors=sum(p.grad is not None for p in ddp.parameters()),
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(device))

        for i in range(args.warmup):
            row = one_step(i)
            if rank == 0 or i == 0:
                emit(dict(event="warmup", **row))
        samples = []
        for i in range(args.steps):
            with torch.cuda.nvtx.range("measured_step"):
                row = one_step(i)
            samples.append(row)
            emit(dict(event="sample", **row))

        # Collect raw results outside the timed steps; report the slowest rank
        # for each step. Communication fraction uses comm and total from that rank.
        gathered = [None] * args.world_size
        dist.all_gather_object(gathered, samples)
        if rank == 0:
            critical = [max((rows[i] for rows in gathered), key=lambda r: r["step_ms"])
                        for i in range(args.steps)]
            step_ms = statistics.mean(r["step_ms"] for r in critical)
            comm_ms = statistics.mean(r["comm_ms"] for r in critical)
            emit(dict(event="summary", strategy=args.strategy, world_size=args.world_size,
                      step_ms_mean=step_ms, comm_ms_mean=comm_ms,
                      comm_fraction=comm_ms / step_ms,
                      backward_plus_comm_ms_mean=statistics.mean(
                          r["backward_ms"] + r["comm_ms"] for r in critical),
                      step_ms_std=statistics.stdev(r["step_ms"] for r in critical)
                                  if len(critical) > 1 else None,
                      global_tokens_per_s=args.global_batch_size * args.context_length * 1000 / step_ms,
                      gradient_bytes=critical[0]["gradient_bytes"],
                      gradient_tensors=critical[0]["gradient_tensors"],
                      peak_allocated_bytes=max(r["peak_allocated_bytes"] for rows in gathered for r in rows),
                      peak_reserved_bytes=max(r["peak_reserved_bytes"] for rows in gathered for r in rows)))
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sharded", action="store_true", help="Shard AdamW state across ranks")
    parser.add_argument("--strategy", choices=("naive", "flat", "overlap"), default="naive")
    parser.add_argument("--model", choices=MODELS, default="xl")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--global-batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--master-port", type=int, default=29500)
    args = parser.parse_args()
    if args.world_size < 2 or args.world_size > torch.cuda.device_count():
        parser.error("world-size must be at least 2 and <= available CUDA devices")
    if args.global_batch_size < args.world_size or args.global_batch_size % args.world_size:
        parser.error("global-batch-size must be divisible by world-size")
    if args.steps < 1 or args.warmup < 0:
        parser.error("require steps >= 1 and warmup >= 0")
    mp.spawn(worker, args=(args,), nprocs=args.world_size, join=True)


if __name__ == "__main__":
    main()
