"""Chapter 3: activation checkpointing by groups of Transformer blocks."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def run_group(x, layers):
    for layer in layers:
        x = layer(x)
    return x


class CheckpointModel(nn.Module):
    def __init__(self, model, group_size):
        super().__init__()
        self.model = model
        self.group_size = group_size

    def forward(self, x):
        if not torch.is_grad_enabled():
            return self.model(x)

        x = self.model.token_embeddings(x)
        layers = self.model.layers
        for start in range(0, len(layers), self.group_size):
            end = start + self.group_size
            group = tuple(layers[start:end])
            x = checkpoint(run_group, x, group, use_reentrant=False)

        return self.model.lm_head(self.model.ln_final(x))


if __name__ == "__main__":
    from cs336_systems.benchmark import main

    raise SystemExit(main())
