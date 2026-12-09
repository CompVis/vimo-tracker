"""The local track refiner: makes the video model's coarse tracks pixel-precise.

The refiner is built from conventional tracking components and is trained from scratch:

1. A small CNN encodes every frame (at 256 x 444) into a two-level feature pyramid (full and half resolution).
2. A query token is formed from the features of a 7x7 patch around the query point in its frame.
3. For every frame, a 17x17 patch of features is sampled around the current track position, and its cosine
   similarities with the query patch (a 4D cost volume) are projected to one token per frame.
4. A transformer with rotary time embeddings attends over the query token and the frame tokens of one track and
   predicts a position update for every frame. Steps 3-4 run twice.

Tracks are refined independently of each other; visibility is taken from the coarse tracker.
"""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def conv_block(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
        nn.GroupNorm(8, out_channels),
        nn.GELU(),
    )


class FeaturePyramid(nn.Module):
    """Six 3x3 conv layers (the second with stride 2) and a top-down fusion of the first and the last layer."""

    def __init__(self, channels: int = 64):
        super().__init__()
        self.layers = nn.ModuleList(
            [conv_block(3, channels), conv_block(channels, channels, stride=2)]
            + [conv_block(channels, channels) for _ in range(4)]
        )
        self.lateral = nn.Conv2d(channels, channels, 1)
        self.fine_output = conv_block(channels, channels)

    def forward(self, frames):
        """frames [N, 3, H, W] in [-1, 1] -> fine [N, C, H, W] and coarse [N, C, H/2, W/2] features."""
        first = x = self.layers[0](frames)
        for layer in self.layers[1:]:
            x = layer(x)
        up = F.interpolate(x, size=first.shape[-2:], mode="bilinear", align_corners=False)
        return self.fine_output(self.lateral(first) + up), x


class RopeTransformer(nn.Module):
    """Pre-norm transformer with rotary embeddings of a scalar (time) position on queries and keys."""

    def __init__(
        self,
        dim: int = 512,
        heads: int = 8,
        ff_dim: int = 1024,
        depth: int = 6,
        theta: float = 10000.0,
    ):
        super().__init__()
        self.heads = heads
        head_dim = dim // heads
        self.register_buffer(
            "inv_freq",
            theta ** -(torch.arange(0, head_dim, 2).float() / head_dim),
            persistent=False,
        )
        self.layers = nn.ModuleList(
            nn.ModuleDict(
                dict(
                    norm1=nn.LayerNorm(dim),
                    qkv=nn.Linear(dim, 3 * dim),
                    out=nn.Linear(dim, dim),
                    norm2=nn.LayerNorm(dim),
                    ff=nn.Sequential(nn.Linear(dim, ff_dim), nn.GELU(), nn.Linear(ff_dim, dim)),
                )
            )
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(dim)

    @staticmethod
    def rotate(x, cos, sin):
        a, b = x.float().chunk(2, dim=-1)
        return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).to(x.dtype)

    def forward(self, x, positions):
        """x [B, S, D]; positions [B, S]."""
        angles = positions.float()[:, None, :, None] * self.inv_freq
        cos, sin = angles.cos(), angles.sin()
        for layer in self.layers:
            q, k, v = layer["qkv"](layer["norm1"](x)).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
            out = F.scaled_dot_product_attention(self.rotate(q, cos, sin), self.rotate(k, cos, sin), v)
            x = x + layer["out"](out.transpose(1, 2).flatten(2))
            x = x + layer["ff"](layer["norm2"](x))
        return self.norm(x)


def offset_grid(radius: float, size: int):
    y, x = torch.meshgrid(*[torch.linspace(-radius, radius, size)] * 2, indexing="ij")
    return torch.stack((x, y), dim=-1).flatten(0, 1)


class TrackRefiner(nn.Module):
    """Refines tracks given the video at 256 x 444 (uint8) and the queries; all coordinates in refiner pixels."""

    height, width = 256, 444

    def __init__(
        self,
        channels: int = 64,
        dim: int = 512,
        query_size: int = 7,
        query_radii=(3.0, 8.0),
        target_size: int = 17,
        target_radii=(8.0, 16.0),
        updates: int = 2,
        frame_chunk: int = 16,
    ):
        super().__init__()
        self.updates, self.frame_chunk = updates, frame_chunk
        self.encoder = FeaturePyramid(channels)
        self.register_buffer(
            "query_offsets",
            torch.stack([offset_grid(r, query_size) for r in query_radii]),
            persistent=False,
        )
        self.register_buffer(
            "target_offsets",
            torch.stack([offset_grid(r, target_size) for r in target_radii]),
            persistent=False,
        )
        levels, points = len(query_radii), query_size**2
        self.query_projection = nn.Sequential(nn.Linear(levels * channels * points, dim), nn.LayerNorm(dim))
        self.cost_projection = nn.Sequential(nn.Linear(levels * points * target_size**2, dim), nn.LayerNorm(dim))
        self.token_type = nn.Embedding(2, dim)  # 0: query token, 1: frame token
        self.transformer = RopeTransformer(dim)
        self.delta_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2))

    def encode(self, video):
        """video [B, T, H, W, 3] uint8 -> [fine, coarse] features, each [B, T, C, h, w]."""
        frames = video.flatten(0, 1).permute(0, 3, 1, 2).float() / 127.5 - 1
        encoder = self.encoder
        if self.training and torch.is_grad_enabled():  # recompute the features in the backward pass
            encoder = partial(checkpoint, self.encoder, use_reentrant=False)
        levels = zip(*(encoder(chunk) for chunk in frames.split(self.frame_chunk)))
        return [torch.cat(level).unflatten(0, video.shape[:2]) for level in levels]

    def sample(self, level, centers, offsets):
        """Bilinear patches: level [B, T, C, h, w], centers [B, N, T, 2] (x, y) in pixels -> [B, N, T, C, P]."""
        b, t = level.shape[:2]
        xy = centers[..., None, :] + offsets.to(centers)
        grid = 2 * (xy + 0.5) / xy.new_tensor([self.width, self.height]) - 1
        patches = F.grid_sample(
            level.flatten(0, 1),
            grid.transpose(1, 2).flatten(0, 1),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        return patches.unflatten(0, (b, t)).permute(0, 3, 1, 2, 4)  # [B, N, T, C, P]

    @staticmethod
    def pin_queries(tracks, queries):
        """Set each track to its query position at its query frame (if that frame is among the track frames)."""
        frame = torch.arange(tracks.shape[2], device=tracks.device) == queries[..., :1].round().long()
        return torch.where(frame[..., None], queries[..., None, 1:3].to(tracks.dtype), tracks)

    def query_patches(self, features, queries, query_frame):
        """Patches around each query in its own frame (``query_frame`` [B, N] indexes the frames of ``features``).
        Samples all queries on every distinct query frame and keeps each query's own. -> per level [B, N, C, P]."""
        frames, inverse = torch.unique(query_frame, return_inverse=True)
        patches = []
        for level, offsets in zip(features, self.query_offsets):
            sampled = self.sample(
                level[:, frames],
                queries[..., None, 1:3].expand(-1, -1, len(frames), -1),
                offsets,
            )
            index = inverse[..., None, None, None].expand(-1, -1, 1, *sampled.shape[-2:])
            patches.append(sampled.gather(2, index).squeeze(2))
        return patches

    def frame_tokens(self, features, query_patches, tracks):
        """One token per track frame from the cosine similarities of the query patch with the 17x17 patch around the
        current position. features: levels [B, T, C, h, w], tracks [B, N, T, 2] -> [B, N, T, D]."""
        costs = []
        for level, offsets, query in zip(features, self.target_offsets, query_patches):
            target = self.sample(level, tracks, offsets)  # [B, N, T, C, 17 * 17]
            costs.append(
                torch.einsum(
                    "bncp,bntcq->bntpq",
                    F.normalize(query, dim=2),
                    F.normalize(target, dim=3),
                )
            )
        return self.cost_projection(torch.cat(costs, dim=-2).flatten(-2))

    def delta(self, query_patches, frame_tokens, queries):
        """Transformer over the query token and the frame tokens of each track -> position updates [B, N, T, 2]."""
        b, n, t = frame_tokens.shape[:3]
        query_token = self.query_projection(torch.cat([p.flatten(-2) for p in query_patches], dim=-1))[:, :, None]
        types = self.token_type((torch.arange(t + 1, device=frame_tokens.device) > 0).long())
        tokens = (torch.cat([query_token, frame_tokens], dim=2) + types).flatten(0, 1)
        # Time positions for RoPE: query token at 0, frame tokens at their offset from the query frame.
        query_t = queries[..., 0].round().long()
        frame_offsets = torch.arange(t, device=queries.device) - query_t[..., None]
        positions = torch.cat([torch.zeros_like(query_t[..., None]), frame_offsets], dim=2).flatten(0, 1)
        return self.delta_head(self.transformer(tokens, positions)[:, 1:]).unflatten(0, (b, n))

    def forward(self, features, queries, tracks, query_frame=None, updates=None):
        """Refine ``tracks`` [B, N, T, 2] (x, y) on the first T frames of ``features``. Returns the tracks after every
        update.

        queries [B, N, 3] (t, x, y), t relative to the first track frame. During training the query frame may lie
        outside the track frames; ``query_frame`` [B, N] then indexes the encoded frame that holds the query.
        """
        t = tracks.shape[2]
        if query_frame is None:
            query_frame = queries[..., 0].round().long().clamp(0, t - 1)
        query_patches = self.query_patches(features, queries, query_frame)
        tracks = self.pin_queries(tracks, queries)
        outputs = []
        for update in range(updates or self.updates):
            if update:
                tracks = tracks.detach()
            frame_tokens = self.frame_tokens([level[:, :t] for level in features], query_patches, tracks)
            tracks = self.pin_queries(tracks + self.delta(query_patches, frame_tokens, queries), queries)
            outputs.append(tracks)
        return outputs

    @torch.no_grad()
    def refine(self, video, queries, tracks, chunk: int = 32, block: int = 64):
        """video [1, T, 256, 444, 3] uint8; queries [1, N, 3] (t, x, y); tracks [1, N, T, 2] -> refined tracks.

        Same computation as ``forward``, but the frames are encoded in blocks of ``block`` frames that are sampled and
        dropped (the features of all frames take ~36 MB per frame), so memory does not grow with the video length; the video may live on the CPU.
        Tracks are processed in chunks of ``chunk``.
        """
        assert block % self.frame_chunk == 0, "blocks must start at encoder chunk boundaries"
        t = video.shape[1]
        blocks = [slice(s, s + block) for s in range(0, t, block)]
        chunks = [slice(s, s + chunk) for s in range(0, queries.shape[1], chunk)]
        with torch.autocast(queries.device.type, torch.bfloat16):
            query_frame = queries[..., 0].round().long().clamp(0, t - 1)
            query_patches = None
            for frames in blocks:  # query patches from the blocks that hold query frames
                selected = ((query_frame >= frames.start) & (query_frame < frames.stop))[0]
                if not selected.any():
                    continue
                features = self.encode(video[:, frames].to(queries.device))
                patches = self.query_patches(
                    features,
                    queries[:, selected],
                    query_frame[:, selected] - frames.start,
                )
                if query_patches is None:
                    query_patches = [p.new_zeros(*queries.shape[:2], *p.shape[2:]) for p in patches]
                for out, p in zip(query_patches, patches):
                    out[:, selected] = p

            tracks = self.pin_queries(tracks, queries)
            for _ in range(self.updates):
                frame_tokens = [[] for _ in chunks]
                for frames in blocks:
                    features = self.encode(video[:, frames].to(queries.device))
                    for tokens, c in zip(frame_tokens, chunks):
                        tokens.append(
                            self.frame_tokens(
                                features,
                                [p[:, c] for p in query_patches],
                                tracks[:, c, frames],
                            )
                        )
                delta = torch.cat(
                    [
                        self.delta(
                            [p[:, c] for p in query_patches],
                            torch.cat(tokens, dim=2),
                            queries[:, c],
                        )
                        for tokens, c in zip(frame_tokens, chunks)
                    ],
                    dim=1,
                )
                tracks = self.pin_queries(tracks + delta, queries)
        return tracks.float()
