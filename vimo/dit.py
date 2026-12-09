"""A minimal video diffusion transformer (DiT) backbone, shared by Cosmos-Predict2.5-2B and Wan2.1-T2V-1.3B.

Both pretrained models are text-to-video DiTs conditioned on a diffusion timestep and a text prompt. The tracker always
runs them at the same timestep with an empty prompt, so all of that conditioning is
constant. Every block's adaptive-LayerNorm modulation (shift, scale, gate) therefore collapses to a learned vector, and
its cross-attention to the (constant) prompt collapses to a learned vector added to the residual stream. What remains
is a plain pre-norm transformer over video tokens and the tracker's extra tokens. `scripts/convert_base_weights.py`
folds the pretrained conditioning into these vectors.

The two backbones differ only in a few details (handled by the flags below): biases, the GELU flavour, whether
query/key RMSNorm acts per head or on the full width, and the RoPE frequencies.
"""

import torch
from torch import nn
from torch.nn import functional as F

# Architecture of the two pretrained backbones.
CONFIGS = {
    # Cosmos-Predict2.5-2B: rope_scale (1, 3, 3) -> NTK-scaled spatial RoPE base.
    "cosmos": dict(
        dim=2048,
        depth=28,
        heads=16,
        mlp_dim=8192,
        bias=False,
        gelu="none",
        qk_norm="head",
        rope_theta=(10000.0, 10000.0 * 3.0 ** (42 / 40), 10000.0 * 3.0 ** (42 / 40)),
    ),
    # Wan2.1-T2V-1.3B.
    "wan": dict(
        dim=1536,
        depth=30,
        heads=12,
        mlp_dim=8960,
        bias=True,
        gelu="tanh",
        qk_norm="full",
        rope_theta=(10000.0, 10000.0, 10000.0),
    ),
}

LATENT_CHANNELS = 16
PATCH = 2  # spatial patch size on the VAE latent (temporal patch size 1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Rope3D(nn.Module):
    """3D rotary position embedding over (time, row, column), in "rotate-half" layout.

    The 128 channels of a head are split into 44 time and 2 x 42 spatial channels. Positions may be fractional, which
    the tracker uses for its track tokens (they live between latent frames and at sub-token query positions).
    """

    def __init__(self, head_dim: int, theta: tuple[float, float, float]):
        super().__init__()
        spatial = head_dim // 6 * 2
        dims = (head_dim - 2 * spatial, spatial, spatial)
        inv_freq = [1.0 / base ** (torch.arange(0, d, 2, dtype=torch.float64) / d) for d, base in zip(dims, theta)]
        self.register_buffer("inv_freq", torch.cat(inv_freq).float(), persistent=False)
        self.sizes = [d // 2 for d in dims]

    def forward(self, pos):
        """pos [B, N, 3] (t, row, col) -> cos, sin [B, N, head_dim]."""
        axes = self.inv_freq.split(self.sizes)
        angles = torch.cat([pos[..., i, None].float() * axes[i] for i in range(3)], dim=-1)
        angles = torch.cat([angles, angles], dim=-1)
        return angles.cos(), angles.sin()


def video_positions(frames: int, rows: int, cols: int, device) -> torch.Tensor:
    """Integer (t, row, col) positions of the video tokens in raster order."""
    grid = torch.meshgrid(
        *(torch.arange(n, device=device, dtype=torch.float32) for n in (frames, rows, cols)), indexing="ij"
    )
    return torch.stack(grid, dim=-1).reshape(-1, 3)


def apply_rope(x, cos, sin):
    """x [B, H, N, D]; cos/sin [B, N, D]."""
    cos, sin = cos[:, None], sin[:, None]
    a, b = x.float().chunk(2, dim=-1)
    return (x.float() * cos + torch.cat([-b, a], dim=-1) * sin).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, bias: bool, qk_norm: str):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim, bias=bias) for _ in range(4))
        norm_dim = dim // heads if qk_norm == "head" else dim
        self.per_head_norm = qk_norm == "head"
        self.norm_q, self.norm_k = RMSNorm(norm_dim), RMSNorm(norm_dim)

    def forward(self, x, rope):
        def heads(t):
            return t.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q, k, v = self.q(x), self.k(x), self.v(x)
        if self.per_head_norm:
            q, k = self.norm_q(heads(q)), self.norm_k(heads(k))
        else:
            q, k = heads(self.norm_q(q)), heads(self.norm_k(k))
        q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        out = F.scaled_dot_product_attention(q, k, heads(v))
        return self.o(out.transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_dim: int, bias: bool, gelu: str, qk_norm: str):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, heads, bias, qk_norm)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim, bias=bias), nn.GELU(approximate=gelu), nn.Linear(mlp_dim, dim, bias=bias)
        )
        # Constant conditioning: (shift, scale, gate) for attention and MLP, and the prompt cross-attention output.
        self.modulation = nn.Parameter(torch.zeros(6, dim))
        self.cross = nn.Parameter(torch.zeros(dim))

    def forward(self, x, rope):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation
        x = x + gate1 * self.attn(self.norm(x.float()) * (1 + scale1) + shift1, rope)
        x = x + self.cross
        x = x + gate2 * self.mlp(self.norm(x.float()) * (1 + scale2) + shift2)
        return x


class DiT(nn.Module):
    """Video DiT over VAE latents plus arbitrary extra tokens with their own (fractional) RoPE positions.

    Only the transformer trunk is kept: the tracker reads the extra tokens' final hidden states, so the pretrained
    video output head is not needed.
    """

    def __init__(self, dim, depth, heads, mlp_dim, bias, gelu, qk_norm, rope_theta):
        super().__init__()
        self.dim = dim
        self.patch_embed = nn.Linear(LATENT_CHANNELS * PATCH * PATCH, dim, bias=bias)
        self.rope = Rope3D(dim // heads, rope_theta)
        self.blocks = nn.ModuleList(Block(dim, heads, mlp_dim, bias, gelu, qk_norm) for _ in range(depth))
        self.gradient_checkpointing = False

    def embed(self, latents):
        """Latents [B, C, F, H, W] -> video tokens [B, F * H/2 * W/2, dim] in (t, row, col) raster order."""
        b, c, f, h, w = latents.shape
        patches = latents.reshape(b, c, f, h // PATCH, PATCH, w // PATCH, PATCH)
        patches = patches.permute(0, 2, 3, 5, 1, 4, 6).flatten(4)  # [B, F, h, w, C * 2 * 2]
        return self.patch_embed(patches).flatten(1, 3)

    def forward(self, latents, extra_tokens, extra_pos):
        """Returns the final hidden states of ``extra_tokens``.

        latents [B, 16, F, H, W]; extra_tokens [B, N, dim]; extra_pos [B, N, 3] in token units (t, row, col).
        """
        b, _, f, h, w = latents.shape
        video = self.embed(latents)
        x = torch.cat([video, extra_tokens], dim=1)
        pos = torch.cat([video_positions(f, h // PATCH, w // PATCH, x.device).expand(b, -1, -1), extra_pos], dim=1)
        rope = self.rope(pos)
        for block in self.blocks:
            if self.gradient_checkpointing and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(block, x, rope, use_reentrant=False)
            else:
                x = block(x, rope)
        return x[:, video.shape[1] :]


def build_dit(backbone: str) -> DiT:
    return DiT(**CONFIGS[backbone])
