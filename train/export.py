"""Export a training checkpoint (.pt) to a release weight file (.safetensors).

    python -m train.export --checkpoint runs/cosmos/step-040000.pt --out weights/tracker_cosmos.safetensors
    python -m train.export --checkpoint runs/refiner_cosmos/step-020000.pt --out weights/refiner_cosmos.safetensors

Video-DiT matrices are stored in bf16 (they run in bf16 at inference); everything else in fp32.
"""

import argparse

import torch
from safetensors.torch import save_file

BF16 = ("attn.q.weight", "attn.k.weight", "attn.v.weight", "attn.o.weight", "mlp.0.weight", "mlp.2.weight")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu")["model"]
    state = {
        k: (v.bfloat16() if k.startswith("dit.blocks.") and k.endswith(BF16) else v.float()).contiguous()
        for k, v in state.items()
    }
    save_file(state, args.out)
    print(f"wrote {args.out} ({len(state)} tensors)")


if __name__ == "__main__":
    main()
