"""Checkpoint experiment wrapper; leaves the original benchmark/model unchanged."""
import sys
from cs336_systems import benchmark

def main():
    import argparse
    import torch
    from torch.utils.checkpoint import checkpoint
    from cs336_basics.model import BasicsTransformerLM

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--checkpoint-size", type=int, required=True)
    args, remaining = parser.parse_known_args()
    k = args.checkpoint_size
    if k < 0 or "--sweep" in remaining:
        parser.error("Use nonnegative checkpoint size and single-case benchmark arguments")
    original = BasicsTransformerLM.forward

    def group(x, layers):
        for layer in layers:
            x = layer(x)
        return x

    def forward(self, x):
        if not k or not torch.is_grad_enabled():
            return original(self, x)
        embedded_tokens = self.token_embeddings(x)
        x = embedded_tokens
        for i in range(0, len(self.layers), k):
            x = checkpoint(group, x, tuple(self.layers[i:i+k]), use_reentrant=False)
        return self.lm_head(self.ln_final(x))

    BasicsTransformerLM.forward = forward
    original_write = benchmark.write_json
    def write_json(path, obj):
        original_write(path, dict(obj, checkpoint_size=k))
    benchmark.write_json = write_json
    sys.argv = [sys.argv[0], *remaining]
    try:
        return benchmark.main()
    finally:
        BasicsTransformerLM.forward = original
        benchmark.write_json = original_write

if __name__ == "__main__":
    raise SystemExit(main())
