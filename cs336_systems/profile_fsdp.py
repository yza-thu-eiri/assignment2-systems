"""Chapter 7(b): time the exposed All-Gather wait on the compute stream."""
import csv
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

from cs336_basics.model import BasicsTransformerLM
from cs336_systems.fsdp import FSDP


class TimedGather:
    def __init__(self, work, events):
        self.work = work
        self.start, self.end = events

    def wait(self):
        # 两个事件都在计算流上。这里测的是暴露等待，不是整个 NCCL kernel。
        self.start.record()
        self.work.wait()
        self.end.record()


class ProfileFSDP(FSDP):
    def _start_gather(self, layer):
        name = self.names[layer]
        with torch.cuda.nvtx.range(f"AG launch {name}"):
            weight, work = super()._start_gather(layer)
        return weight, TimedGather(work, self.events[layer])


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    torch.manual_seed(42)
    model = BasicsTransformerLM(vocab_size=10000, context_length=512, d_model=2560,
                                d_ff=10240, num_layers=32, num_heads=32)
    model = model.cuda()
    fsdp = ProfileFSDP(model, compute_dtype=torch.bfloat16)
    fsdp.names = {layer: name for name, layer in model.named_modules()}
    fsdp.events = {}
    for layer, name in fsdp.names.items():
        if getattr(layer, "weight", None) in fsdp.sharded_weights:
            fsdp.events[layer] = (torch.cuda.Event(enable_timing=True),
                                  torch.cuda.Event(enable_timing=True))

    torch.manual_seed(43 + rank)
    tokens = torch.randint(10000, (2, 512), device="cuda")
    rows = []
    # 第一轮记录调用顺序，第二轮预热预取。只测训练模式的前向。
    for step in range(5):
        dist.barrier()
        torch.cuda.synchronize()
        with torch.cuda.nvtx.range(f"rank {rank} forward {step}"):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = fsdp(tokens)
            torch.cuda.synchronize()
        del logits
        if step < 2:
            continue

        waits = []
        for index, layer in enumerate(fsdp.layer_order):
            start, end = fsdp.events[layer]
            wait_ms = start.elapsed_time(end)
            source = "on_demand" if index == 0 else "prefetch"
            rows.append([rank, step, index, fsdp.names[layer], source, wait_ms])
            waits.append(wait_ms)
        print(f"rank={rank} step={step} first_ms={waits[0]:.3f} "
              f"prefetch_wait_sum_ms={sum(waits[1:]):.3f}", flush=True)

    path = Path(sys.argv[1]) / f"rank{rank}.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["rank", "step", "index", "layer", "source", "wait_ms"])
        writer.writerows(rows)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
