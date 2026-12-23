import torch
import torch.distributed as dist


class ShardedOptimizer(torch.optim.Optimizer):
    def __init__(self, params, optimizer_cls, **kwargs):
        self.rank = dist.get_rank()
        self.loads = [0] * dist.get_world_size()
        self.owners = {}
        self.local_optimizer = None

        # The parent calls add_param_group once per input group.
        self.local_groups = []
        super().__init__(params, defaults=kwargs)
        self.local_optimizer = optimizer_cls(self.local_groups, **kwargs)

    def add_param_group(self, param_group):
        super().add_param_group(param_group)
        group = self.param_groups[-1]

        for p in sorted(group["params"], key=lambda p: p.numel(), reverse=True):
            owner = self.loads.index(min(self.loads))
            self.owners[p] = owner
            self.loads[owner] += p.numel()

        local_group = group.copy()
        local_group["params"] = [
            p for p in group["params"] if self.owners[p] == self.rank
        ]

        if self.local_optimizer is None:
            self.local_groups.append(local_group)
        else:
            self.local_optimizer.add_param_group(local_group)

    def step(self, closure=None, **kwargs):
        # 调度器修改的是外层参数组。同步超参数，保留本地的参数列表。
        local_groups = self.local_optimizer.param_groups
        for group, local_group in zip(self.param_groups, local_groups):
            for name, value in group.items():
                if name != "params":
                    local_group[name] = value

        result = self.local_optimizer.step(closure=closure, **kwargs)

        with torch.no_grad():
            for p, owner in self.owners.items():
                dist.broadcast(p, src=owner)

        return result
