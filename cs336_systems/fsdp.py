"""Chapter 7: row-sharded weights, one-layer prefetch and gradient reduction."""

import torch
import torch.distributed as dist
from torch import nn

from cs336_basics.model import Embedding, Linear


class FSDP(nn.Module):
    def __init__(self, module: nn.Module, compute_dtype: torch.dtype | None = None):
        super().__init__()
        self.module = module.float()
        self.compute_dtype = compute_dtype or torch.float32
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.shards = set()
        self.pending_grads = []
        self.order = []
        self.prefetch = None

        # Optimizer sees only FP32 master shards and replicated parameters.
        for layer in self.module.modules():
            if not isinstance(layer, (Linear, Embedding)):
                continue
            weight = layer.weight
            if weight.shape[0] % self.world_size:
                raise ValueError("The number of weight rows must divide evenly across ranks")
            rows = weight.detach().chunk(self.world_size, dim=0)[self.rank]
            layer.weight = nn.Parameter(rows.clone(), requires_grad=weight.requires_grad)
            self.shards.add(layer.weight)
            layer.register_forward_pre_hook(self._before_forward)
            layer.register_forward_hook(self._after_forward)

        for param in self.module.parameters():
            if param.requires_grad and param not in self.shards:
                param.register_post_accumulate_grad_hook(self._reduce_replicated)

    def forward(self, *args, **kwargs):
        # Learn actual execution order: e.g. SwiGLU calls w1, w3, w2.
        self.current_order = []
        result = self.module(*args, **kwargs)
        if self.prefetch is not None:
            self.prefetch[2].wait()
            self.prefetch = None
        self.order = self.current_order
        return result

    @torch.no_grad()
    def _start_gather(self, layer):
        shard = layer.weight.to(self.compute_dtype)
        rows, cols = shard.shape
        full = shard.new_empty((self.world_size * rows, cols))
        work = dist.all_gather_into_tensor(full, shard, async_op=True)
        return layer, full, work

    def _before_forward(self, layer, inputs):
        # Consume the previous layer's prefetch, or gather on demand.
        if self.prefetch is not None and self.prefetch[0] is not layer:
            self.prefetch[2].wait()
            self.prefetch = None
        _, full, work = self.prefetch or self._start_gather(layer)
        work.wait()
        self.prefetch = None

        self.current_order.append(layer)
        next_index = len(self.current_order)
        if next_index < len(self.order):
            self.prefetch = self._start_gather(self.order[next_index])

        # Keep the optimizer's Parameter intact. Only the temporary full
        # Parameter receives the full gradient from this forward.
        master = layer.weight
        layer._master_shard = master
        layer.weight = nn.Parameter(full, requires_grad=master.requires_grad)
        if master.requires_grad and torch.is_grad_enabled():
            def on_grad(param):
                self._reduce_shard(master, param)

            layer.weight.register_post_accumulate_grad_hook(on_grad)

    def _after_forward(self, layer, inputs, output):
        full = layer.weight.detach()
        master = layer._master_shard
        layer.weight = master
        del layer._master_shard

        # Linear backward reads a saved view of W to compute dX. Free its
        # storage now and refill that SAME storage before backward reads it.
        if isinstance(layer, Linear) and inputs[0].requires_grad and output.requires_grad:
            nbytes = full.untyped_storage().nbytes()
            full.untyped_storage().resize_(0)

            @torch.no_grad()
            def before_backward(grad_output):
                full.untyped_storage().resize_(nbytes)
                shard = master.to(self.compute_dtype)
                dist.all_gather_into_tensor(full.data, shard)
                return grad_output

            output.register_hook(before_backward)
        else:
            # Embedding backward needs token IDs, not weight values.
            full.untyped_storage().resize_(0)

    @torch.no_grad()
    def _reduce_shard(self, master, param):
        grad = param.grad.contiguous()
        param.grad = None
        param.untyped_storage().resize_(0)
        reduced = torch.empty_like(master, dtype=grad.dtype)
        work = dist.reduce_scatter_tensor(reduced, grad, async_op=True)
        self.pending_grads.append((work, master, reduced))

    @torch.no_grad()
    def _reduce_replicated(self, param):
        # RMSNorm remains replicated, so every rank needs its whole gradient.
        grad = param.grad
        param.grad = None
        work = dist.all_reduce(grad, async_op=True)
        self.pending_grads.append((work, param, grad))

    @torch.no_grad()
    def finish_gradient_synchronization(self):
        for work, param, reduced in self.pending_grads:
            work.wait()
            param.grad = reduced.float().div_(self.world_size)
        self.pending_grads.clear()

    @torch.no_grad()
    def gather_full_params(self):
        """Reconstruct named FP32 parameters only for the correctness test."""
        result = {}
        for name, param in self.module.named_parameters():
            if param in self.shards:
                rows, cols = param.shape
                full = param.new_empty((rows * self.world_size, cols))
                dist.all_gather_into_tensor(full, param)
                result[name] = full
            else:
                result[name] = param.detach()
        return result
