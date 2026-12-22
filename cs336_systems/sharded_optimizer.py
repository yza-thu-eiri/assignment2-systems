"""Chapter 6: optimizer state sharding for replicated model parameters."""

import torch
import torch.distributed as dist


class ShardedOptimizer(torch.optim.Optimizer):
    """Shard whole parameters by element count; broadcast updates to all ranks.

    Assumes identical parameter groups and ordering on all ranks, and
    gradients already synchronized before step(). Optimizer state is local.
    """

    def __init__(self, params, optimizer_cls, **kwargs):
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.loads = [0] * self.world_size
        self.owners = {}
        self.local_optimizer = None

        # The base constructor calls our add_param_group().
        super().__init__(params, defaults=dict(kwargs))

        local_groups = [self._local_group(group) for group in self.param_groups]
        self.local_optimizer = optimizer_cls(local_groups, **kwargs)

        # Make optimizer defaults visible through the outer parameter groups.
        self.defaults = dict(self.local_optimizer.defaults)
        for group, local_group in zip(self.param_groups, self.local_optimizer.param_groups):
            for key, value in local_group.items():
                if key not in ("params", "param_names"):
                    group.setdefault(key, value)

    def _local_group(self, group):
        indices = [i for i, p in enumerate(group["params"]) if self.owners[p] == self.rank]
        local = dict(group)
        local["params"] = [group["params"][i] for i in indices]
        if "param_names" in group:
            local["param_names"] = [group["param_names"][i] for i in indices]
        return local

    def add_param_group(self, param_group):
        # Let PyTorch normalize the group and check parameter validity.
        super().add_param_group(param_group)
        group = self.param_groups[-1]

        # Largest tensors first; put each on the least loaded rank.
        # Stable sorting and rank tie-breaking give identical ownership
        # on every rank without communicating the assignment.
        for p in sorted(group["params"], key=lambda p: p.numel(), reverse=True):
            if p not in self.owners:
                owner = min(range(self.world_size), key=self.loads.__getitem__)
                self.owners[p] = owner
                self.loads[owner] += p.numel()

        # During construction we collect groups before making the local optimizer.
        # Later calls append to the existing optimizer, preserving its state.
        if self.local_optimizer is not None:
            self.local_optimizer.add_param_group(self._local_group(group))

    def step(self, closure=None, **kwargs):
        # Keep hyperparameter changes on the outer groups visible locally.
        for group, local_group in zip(self.param_groups, self.local_optimizer.param_groups):
            for key, value in group.items():
                if key not in ("params", "param_names"):
                    local_group[key] = value

        result = self.local_optimizer.step(closure=closure, **kwargs)

        # Broadcast in the original global parameter order on every rank.
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    dist.broadcast(p, src=self.owners[p])

        return result
