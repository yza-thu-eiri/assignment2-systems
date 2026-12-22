import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import time

def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def distributed_demo(rank, world_size, warmup, cnt):
    setup(rank, world_size)
    data = torch.rand(262144*1000, dtype=torch.float32, device=f"cuda:{rank}")
    for _ in range(warmup):
        dist.all_reduce(data, async_op=False)

    elapsed_ms = []
    for _ in range(cnt):
        dist.barrier()
        torch.cuda.synchronize()

        start = time.perf_counter()
        dist.all_reduce(data, async_op=False)
        torch.cuda.synchronize()
        end = time.perf_counter()

        elapsed_ms.append((end - start) * 1000)

    timing_res = [None] * world_size
    dist.all_gather_object(timing_res, elapsed_ms)
    if rank == 0:
        print(timing_res)

    dist.destroy_process_group()

if __name__ == "__main__":
    world_size = 2
    warmup = 5
    cnt = 10
    mp.spawn(fn=distributed_demo, args=(world_size, warmup, cnt), nprocs=world_size, join=True)
    
