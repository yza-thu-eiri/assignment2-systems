"""Chapter 5: distributed data parallel training variants."""

import torch
import torch.distributed as dist
import torch.nn as nn


class NaiveDDP(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size()

        with torch.no_grad():
            for p in self.module.parameters():
                dist.broadcast(p, src=0)

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        with torch.no_grad():
            for p in self.module.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.div_(self.world_size)


class FlatDDP(NaiveDDP):
    """Average all dense gradients with a single collective."""

    def finish_gradient_synchronization(self):
        with torch.no_grad():
            grads = [p.grad for p in self.module.parameters() if p.grad is not None]
            if not grads:
                return
            flat = torch._utils._flatten_dense_tensors(grads)
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat.div_(self.world_size)
            for original, reduced in zip(
                grads, torch._utils._unflatten_dense_tensors(flat, grads)
            ):
                original.copy_(reduced)
