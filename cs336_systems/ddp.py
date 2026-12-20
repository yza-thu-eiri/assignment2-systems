"""Chapter 5.2: student implementation scaffold for naive DDP."""

import torch
import torch.distributed as dist
import torch.nn as nn


class NaiveDDP(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        # TODO: Synchronize the initial model parameters across ranks.
        raise NotImplementedError

    def forward(self, *inputs, **kwargs):
        # TODO: Delegate the forward pass to the wrapped model.
        raise NotImplementedError

    def finish_gradient_synchronization(self):
        # TODO: Synchronize and average gradients after backward.
        raise NotImplementedError
