"""Encoder of the Wan2.1 video VAE (shared by Wan2.1 and Cosmos-Predict2.5), ported from the official Wan code
(https://github.com/Wan-Video/Wan2.1, Apache License 2.0).

The VAE is causal in time: frame 0 becomes latent frame 0 and every following group of four frames one more latent
frame (61 frames -> 16 latents). The video is encoded chunk by chunk (1, 4, 4, ... frames); every causal convolution
keeps the last frames of its input as a cache for the next chunk, which bounds memory and gives exactly the result of
encoding the whole clip at once. Parameter names follow the official checkpoint (`Wan2.1_VAE.pth`).
"""

import torch
from torch import nn
from torch.nn import functional as F

# Per-channel latent statistics of the Wan2.1 VAE.
LATENT_MEAN = [
    -0.7571,
    -0.7089,
    -0.9113,
    0.1075,
    -0.1745,
    0.9653,
    -0.1517,
    1.5508,
    0.4134,
    -0.0715,
    0.5517,
    -0.3632,
    -0.1922,
    -0.9497,
    0.2503,
    -0.2921,
]
LATENT_STD = [
    2.8184,
    1.4541,
    2.3275,
    2.6558,
    1.2196,
    1.7708,
    2.6052,
    2.0743,
    3.2687,
    2.1526,
    2.8652,
    1.5579,
    1.6382,
    1.1253,
    2.8251,
    1.9160,
]


class CausalConv3d(nn.Conv3d):
    """3D convolution that pads only towards the past and caches the inputs it needs for the next chunk."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pad_t, pad_h, pad_w = self.padding
        self.spatial_padding = (pad_w, pad_w, pad_h, pad_h)
        self.history = 2 * pad_t
        self.padding = (0, 0, 0)
        self.cache = None

    def forward(self, x):
        if self.history:
            past = self.cache if self.cache is not None else x.new_zeros(*x.shape[:2], self.history, *x.shape[3:])
            x = torch.cat([past, x], dim=2)
            self.cache = x[:, :, -self.history :]
        return super().forward(F.pad(x, self.spatial_padding))


class RMS_norm(nn.Module):
    def __init__(self, dim: int, images: bool = True):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(dim, *((1, 1) if images else (1, 1, 1))))

    def forward(self, x):
        return F.normalize(x, dim=1) * self.scale * self.gamma


class Resample(nn.Module):
    """Spatial 2x downsampling, optionally followed by a causal 2x temporal downsampling ("downsample3d")."""

    def __init__(self, dim: int, temporal: bool):
        super().__init__()
        self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1)) if temporal else None
        self.cache = None

    def forward(self, x):
        t = x.shape[2]
        x = self.resample(x.transpose(1, 2).flatten(0, 1)).unflatten(0, (-1, t)).transpose(1, 2)
        if self.time_conv is not None:
            # The first chunk (a single frame) passes through; later chunks are reduced 2x in time, using the last
            # frame of the previous chunk as left context.
            last = x[:, :, -1:]
            if self.cache is not None:
                x = self.time_conv(torch.cat([self.cache, x], dim=2))
            self.cache = last
        return x


class ResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.residual = nn.Sequential(
            RMS_norm(in_dim, images=False),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(0.0),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
        return self.shortcut(x) + self.residual(x)


class AttentionBlock(nn.Module):
    """Single-head self-attention within each frame."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = RMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        b, c, t, h, w = x.shape
        frames = x.transpose(1, 2).flatten(0, 1)
        q, k, v = self.to_qkv(self.norm(frames)).reshape(b * t, 1, c * 3, h * w).transpose(-1, -2).chunk(3, dim=-1)
        out = F.scaled_dot_product_attention(q, k, v).squeeze(1).transpose(1, 2).reshape(b * t, c, h, w)
        return x + self.proj(out).unflatten(0, (b, t)).transpose(1, 2)


class Encoder3d(nn.Module):
    def __init__(self, dim=96, z_dim=32, dim_mult=(1, 2, 4, 4), num_res_blocks=2, temporal=(False, True, True)):
        super().__init__()
        dims = [dim * u for u in (1, *dim_mult)]
        self.conv1 = CausalConv3d(3, dims[0], 3, padding=1)
        layers = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            for _ in range(num_res_blocks):
                layers.append(ResidualBlock(in_dim, out_dim))
                in_dim = out_dim
            if i != len(dim_mult) - 1:
                layers.append(Resample(out_dim, temporal=temporal[i]))
        self.downsamples = nn.Sequential(*layers)
        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim), AttentionBlock(out_dim), ResidualBlock(out_dim, out_dim)
        )
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False), nn.SiLU(), CausalConv3d(out_dim, z_dim, 3, padding=1)
        )

    def forward(self, x):
        return self.head(self.middle(self.downsamples(self.conv1(x))))


class VideoEncoder(nn.Module):
    """Wan2.1 VAE encoder: video [B, 3, T, H, W] in [-1, 1] -> normalized latents [B, 16, 1 + (T - 1) // 4, H/8, W/8].

    ``autocast``: run under bf16 autocast (Wan tracker) instead of in the weights' own dtype (Cosmos tracker keeps
    bf16 weights). Both match how the respective trackers were trained.
    """

    def __init__(self, autocast: bool = False):
        super().__init__()
        self.encoder = Encoder3d()
        self.conv1 = CausalConv3d(32, 32, 1)
        self.autocast = autocast
        self.register_buffer("mean", torch.tensor(LATENT_MEAN).view(1, -1, 1, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(LATENT_STD).view(1, -1, 1, 1, 1), persistent=False)

    @torch.no_grad()
    def forward(self, video):
        for module in self.modules():
            if hasattr(module, "cache"):
                module.cache = None
        dtype = self.conv1.weight.dtype
        with torch.autocast(video.device.type, torch.bfloat16, enabled=self.autocast):
            if not self.autocast:
                video = video.to(dtype)
            chunks = [video[:, :, :1]] + [video[:, :, 1 + 4 * i : 5 + 4 * i] for i in range((video.shape[2] - 1) // 4)]
            out = torch.cat([self.encoder(chunk) for chunk in chunks], dim=2)
            mu = self.conv1(out)[:, :16]
            if self.autocast:  # the official Wan wrapper normalizes in bf16
                mean, inv_std = self.mean.to(torch.bfloat16), 1.0 / self.std.to(torch.bfloat16)
                return ((mu - mean) * inv_std).float()
        return (mu.float() - self.mean) / self.std
