"""Convert the pretrained video models into the tracker's DiT layout (initialization for training).

    python -m train.convert_base_weights --backbone cosmos --out weights/base_cosmos.safetensors
    python -m train.convert_base_weights --backbone wan --out weights/base_wan.safetensors

Downloads (Hugging Face): Cosmos-Predict2.5-2B (nvidia/Cosmos-Predict2.5-2B, diffusers branch; accept the NVIDIA Open
Model License on the model page first), Wan2.1-T2V-1.3B (Wan-AI/Wan2.1-T2V-1.3B) and the Wan2.1 VAE, which both
trackers use. The tracker runs the video models at the pure-noise timestep with an empty prompt; this script evaluates
that constant conditioning once and stores it per block (see vimo/dit.py). Only the DiT trunk and the VAE encoder are
kept; the text encoders are never needed.
"""

import argparse
import math

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

COSMOS = (
    "nvidia/Cosmos-Predict2.5-2B",
    "transformer/diffusion_pytorch_model.safetensors",
    "diffusers/base/pre-trained",
)
WAN = ("Wan-AI/Wan2.1-T2V-1.3B", "diffusion_pytorch_model.safetensors", None)
WAN_VAE = ("Wan-AI/Wan2.1-T2V-1.3B", "Wan2.1_VAE.pth", None)


def download(repo, filename, revision):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename, revision=revision)


def linear(x, s, name, bias=True):
    return F.linear(x, s[f"{name}.weight"], s.get(f"{name}.bias") if bias else None)


@torch.no_grad()
def convert_cosmos(s):
    dim = 2048
    # Timestep embedding at t = 1 (sigma = 1): sinusoidal (cos, sin), MLP, RMSNorm.
    half = dim // 2
    angles = torch.exp(-math.log(10000) * torch.arange(half) / half)
    t_proj = torch.cat([angles.cos(), angles.sin()])[None]
    temb = linear(F.silu(linear(t_proj, s, "time_embed.t_embedder.linear_1")), s, "time_embed.t_embedder.linear_2")
    emb = t_proj * torch.rsqrt(t_proj.pow(2).mean(-1, keepdim=True) + 1e-6) * s["time_embed.norm.weight"]
    text = F.gelu(s["crossattn_proj.0.bias"])[None]  # projection of the all-zero (empty) prompt embedding
    out = {"dit.patch_embed.weight": s["patch_embed.proj.weight"][:, :64]}  # drop the two all-zero mask channels
    for i in range(28):
        b = f"transformer_blocks.{i}."

        def ada(norm):
            return (linear(linear(F.silu(emb), s, b + f"{norm}.linear_1"), s, b + f"{norm}.linear_2") + temb).chunk(
                3, -1
            )

        shift1, scale1, gate1 = ada("norm1")
        _, _, gate_cross = ada("norm2")
        shift2, scale2, gate2 = ada("norm3")
        p = f"dit.blocks.{i}."
        out[p + "modulation"] = torch.cat([shift1, scale1, gate1, shift2, scale2, gate2])
        out[p + "cross"] = (gate_cross * linear(linear(text, s, b + "attn2.to_v"), s, b + "attn2.to_out.0"))[0]
        for new, old in (("q", "to_q"), ("k", "to_k"), ("v", "to_v"), ("o", "to_out.0")):
            out[p + f"attn.{new}.weight"] = s[b + f"attn1.{old}.weight"]
        out[p + "attn.norm_q.weight"] = s[b + "attn1.norm_q.weight"]
        out[p + "attn.norm_k.weight"] = s[b + "attn1.norm_k.weight"]
        out[p + "mlp.0.weight"] = s[b + "ff.net.0.proj.weight"]
        out[p + "mlp.2.weight"] = s[b + "ff.net.2.weight"]
    return out


@torch.no_grad()
def convert_wan(s):
    dim, heads, freq_dim = 1536, 12, 256
    head_dim = dim // heads
    half = freq_dim // 2
    angles = 1000.0 * torch.pow(10000, -torch.arange(half, dtype=torch.float64) / half)  # t = 1000 (sigma = 1)
    t_proj = torch.cat([angles.cos(), angles.sin()]).float()[None]
    e = linear(F.silu(linear(t_proj, s, "time_embedding.0")), s, "time_embedding.2")
    e0 = linear(F.silu(e), s, "time_projection.1").view(6, dim)
    context = linear(F.gelu(s["text_embedding.0.bias"], approximate="tanh")[None], s, "text_embedding.2")
    # Interleaved complex RoPE pairs (2j, 2j + 1) -> rotate-half pairs (j, j + 64): permute the q/k channels.
    perm = torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)])
    perm = (torch.arange(heads)[:, None] * head_dim + perm).reshape(-1)
    out = {
        "dit.patch_embed.weight": s["patch_embedding.weight"].reshape(dim, -1),
        "dit.patch_embed.bias": s["patch_embedding.bias"],
    }
    for i in range(30):
        b, p = f"blocks.{i}.", f"dit.blocks.{i}."
        out[p + "modulation"] = s[b + "modulation"][0] + e0
        out[p + "cross"] = linear(linear(context, s, b + "cross_attn.v"), s, b + "cross_attn.o")[0]
        for name in ("q", "k"):
            out[p + f"attn.{name}.weight"] = s[b + f"self_attn.{name}.weight"][perm]
            out[p + f"attn.{name}.bias"] = s[b + f"self_attn.{name}.bias"][perm]
            out[p + f"attn.norm_{name}.weight"] = s[b + f"self_attn.norm_{name}.weight"][perm]
        for name in ("v", "o"):
            out[p + f"attn.{name}.weight"] = s[b + f"self_attn.{name}.weight"]
            out[p + f"attn.{name}.bias"] = s[b + f"self_attn.{name}.bias"]
        for j in (0, 2):
            out[p + f"mlp.{j}.weight"] = s[b + f"ffn.{j}.weight"]
            out[p + f"mlp.{j}.bias"] = s[b + f"ffn.{j}.bias"]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=["cosmos", "wan"], required=True)
    parser.add_argument("--transformer", help="local transformer safetensors (default: download)")
    parser.add_argument("--vae", help="local Wan2.1_VAE.pth (default: download)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    source = COSMOS if args.backbone == "cosmos" else WAN
    state = {k: v.float() for k, v in load_file(args.transformer or download(*source)).items()}
    out = convert_cosmos(state) if args.backbone == "cosmos" else convert_wan(state)
    vae = torch.load(args.vae or download(*WAN_VAE), map_location="cpu")
    out.update({f"vae.{k}": v.float() for k, v in vae.items() if k.startswith(("encoder.", "conv1."))})
    save_file({k: v.contiguous() for k, v in out.items()}, args.out)
    print(f"wrote {args.out} ({len(out)} tensors)")


if __name__ == "__main__":
    main()
