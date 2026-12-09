"""The tracker: a pretrained video DiT that predicts point tracks directly.

For every query point the DiT receives, next to the video tokens of a 61-frame window,

* 61 **track tokens**, one per frame, holding the current estimate of the point's position in that frame (an
  offset from the query position; zero, i.e. "the point stays where it is", unless a previous window provides it),
* an **appearance anchor**: a descriptor token sampled from the VAE latent of the query frame around the query point,
  and 4x4 **crop tokens**, the query frame's own video tokens around the query point.

All tokens attend to each other (full attention). Linear heads read the final track-token states and predict the
correction of the position estimate and a visibility logit. Long videos are tracked in windows of 61 frames that
overlap by 21 frames: the predictions of the overlap frames are handed to the next window as track-token inputs
(the "history"), while the appearance anchor always comes from the original query frame.

Conventions inside this module: queries are (t, x, y) in pixels of the model resolution (480 x 832); positions on the
DiT token grid are (t, row, col); track states are "query-relative normalized" coordinates, i.e. the offset from the
query position in units of half the image width / height.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .dit import LATENT_CHANNELS, PATCH, build_dit
from .vae import VideoEncoder

TEMPORAL_COMPRESSION = 4  # frames per latent frame of the Wan2.1 VAE (after the first)
SPATIAL_COMPRESSION = 8


class SwiGLUBlock(nn.Module):
    """Pre-norm residual MLP block (RMSNorm -> SwiGLU -> linear)."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.up = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)
        nn.init.zeros_(self.down.weight)

    def forward(self, x):
        h, gate = self.up(self.norm(x.float())).chunk(2, dim=-1)
        return x + self.down(h * F.silu(gate))


class FourierMLP(nn.Module):
    """Embeds low-dimensional coordinates with random Fourier features followed by two SwiGLU blocks."""

    def __init__(self, in_features: int, dim: int, sigma: float = 40 * math.pi / 1.96):
        super().__init__()
        self.register_buffer("freqs", torch.randn(dim // (2 * in_features)) * sigma)
        self.pad = dim % (2 * in_features)
        self.mlp = nn.Sequential(SwiGLUBlock(dim, 3 * dim), SwiGLUBlock(dim, 3 * dim))

    def forward(self, x):
        angles = x.float()[..., None] * self.freqs  # [..., in, n]
        features = torch.stack([angles.sin(), angles.cos()], dim=-2).flatten(-3)  # [..., in * 2 * n]
        return self.mlp(F.pad(features, (0, self.pad)))


def sample_descriptors(latents, xy, image_hw, size: int = 3):
    """Bilinearly sample a size x size grid of latent vectors (spacing: one latent pixel) around each point.

    latents [N, C, h, w]; xy [N, 2] in image pixels -> [N, C * size * size].
    """
    height, width = image_hw
    offsets = torch.arange(size, device=latents.device, dtype=torch.float32) - size // 2
    dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
    offsets = torch.stack((dx / latents.shape[-1], dy / latents.shape[-2]), dim=-1) * 2
    centers = 2 * (xy.float() + 0.5) / xy.new_tensor((width, height)) - 1
    grid = centers[:, None, None] + offsets[None]
    return F.grid_sample(latents.float(), grid, align_corners=False, padding_mode="border").flatten(1)


def crop_latents(latents, xy, image_hw, tokens: int):
    """Crop tokens x tokens DiT tokens (patch-aligned, no resampling) of the latent around each point.

    latents [N, C, h, w]; xy [N, 2] in image pixels -> crops [N, C, 2 * tokens, 2 * tokens] and the crop's top-left
    token (row, col) [N, 2]. The point lies between the two middle tokens (clamped at the image border).
    """
    count, _, height, width = latents.shape
    grid = torch.tensor((height // PATCH, width // PATCH), device=latents.device)
    pixels_per_token = torch.tensor(image_hw, device=latents.device, dtype=torch.float32) / grid
    center = (xy.float().flip(-1) + 0.5) / pixels_per_token - 0.5
    origin = torch.minimum(torch.round(center - (tokens - 1) / 2).clamp_min(0), grid - tokens).long()
    offsets = torch.arange(PATCH * tokens, device=latents.device)
    rows, cols = PATCH * origin[:, :1] + offsets, PATCH * origin[:, 1:] + offsets
    crops = latents[torch.arange(count, device=latents.device)[:, None, None], :, rows[:, :, None], cols[:, None, :]]
    return crops.permute(0, 3, 1, 2), origin


class VideoTracker(nn.Module):
    """Video DiT point tracker (Cosmos-Predict2.5-2B or Wan2.1-T2V-1.3B backbone)."""

    def __init__(
        self,
        backbone: str = "cosmos",
        height: int = 480,
        width: int = 832,
        window: int = 61,
        overlap: int = 21,
        crop_tokens: int = 4,
        coordinate_limit: float = 1.25,
    ):
        super().__init__()
        self.backbone, self.height, self.width = backbone, height, width
        self.window, self.overlap, self.crop_tokens = window, overlap, crop_tokens
        self.coordinate_limit = coordinate_limit
        self.vae = VideoEncoder(autocast=backbone == "wan").requires_grad_(False)
        self.dit = build_dit(backbone)
        dim = self.dit.dim
        self.track_embed = FourierMLP(2, dim)  # current position estimate of a track token
        self.query_embed = FourierMLP(3, dim)  # (t, row, col) of the query, added to all of the query's tokens
        descriptor_dim = LATENT_CHANNELS * 3 * 3
        self.appearance = nn.Sequential(
            nn.Linear(descriptor_dim, 512), nn.GELU(), nn.Linear(512, dim), nn.LayerNorm(dim)
        )
        self.appearance_scale = nn.Parameter(torch.tensor([0.01]))
        self.appearance_type = nn.Parameter(torch.zeros(dim))
        self.crop_type = nn.Parameter(torch.zeros(dim))
        self.history_type = nn.Parameter(torch.zeros(dim))
        self.history_visibility = nn.Linear(1, dim, bias=False)
        self.track_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 2))
        self.visibility_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))
        nn.init.zeros_(self.history_visibility.weight)

    @property
    def prefix(self) -> int:
        """Anchor tokens per query before its track tokens: crop tokens + one descriptor token."""
        return self.crop_tokens**2 + 1

    # ----------------------------------------------------------------------------------------------------------------
    # Coordinates

    def normalize(self, xy):
        """Pixels -> [-1, 1] (corner convention: 0 -> -1, W -> 1)."""
        return xy / xy.new_tensor((self.width / 2, self.height / 2)) - 1

    def to_pixels(self, xy_norm):
        return (xy_norm + 1) * xy_norm.new_tensor((self.width / 2, self.height / 2))

    def pin_query_frame(self, state, queries):
        """Set the track state of a query's own frame to the query position (offset zero), if it is in the window."""
        frames = state.shape[2]
        t = queries[..., 0]
        frame = torch.arange(frames, device=state.device) == t.round().long().clamp(0, frames - 1)[..., None]
        pinned = frame & ((t >= 0) & (t < frames))[..., None]
        return state.masked_fill(pinned[..., None], 0.0)

    def finalize(self, state, queries):
        """Pin the query frame and clip positions to the coordinate limit (query-relative in and out)."""
        query = self.normalize(queries[..., 1:3])[:, :, None]
        state = self.pin_query_frame(state, queries)
        return (state + query).clamp(-self.coordinate_limit, self.coordinate_limit) - query

    # ----------------------------------------------------------------------------------------------------------------
    # Inputs

    def encode(self, video):
        """Video [B, T, H, W, 3] in [-1, 1] -> latents [B, 16, F, H/8, W/8]."""
        return self.vae(video.permute(0, 4, 1, 2, 3))

    @torch.no_grad()
    def query_anchors(self, video, queries, chunk: int = 32):
        """Appearance anchors of the queries from their own frames of the full video.

        Returns [B, Q, 144 + 16 * 8 * 8 + 2]: a 3x3 latent descriptor, the 4x4-token latent crop and the crop's
        token origin (row, col). Every distinct query frame is VAE-encoded on its own.
        """
        side = PATCH * self.crop_tokens
        anchors = []
        for b in range(video.shape[0]):
            times, inverse = torch.unique(queries[b, :, 0].long(), sorted=True, return_inverse=True)
            latents = torch.cat([self.encode(video[b : b + 1, t : t + 1].to(queries.device))[:, :, 0] for t in times])
            out = []
            for s in range(0, queries.shape[1], chunk):
                frame_latents, xy = latents[inverse[s : s + chunk]], queries[b, s : s + chunk, 1:3]
                crops, origin = crop_latents(frame_latents, xy, (self.height, self.width), self.crop_tokens)
                descriptor = sample_descriptors(frame_latents, xy, (self.height, self.width))
                out.append(torch.cat([descriptor, crops.flatten(1), origin.float()], dim=1))
            anchors.append(torch.cat(out))
        assert anchors[0].shape[-1] == LATENT_CHANNELS * (9 + side * side) + 2
        return torch.stack(anchors)

    def query_positions(self, queries, frames: int, grid):
        """(t, row, col) of each query on the DiT token grid; t = -1 if the query frame precedes the window."""
        f, h, w = grid
        t, x, y = queries.unbind(-1)
        token_t = t.clamp(0, frames - 1) * ((f - 1) / (frames - 1))
        token_t = torch.where(t < 0, -1.0, token_t)
        row = y.clamp(0, self.height - 1) / (self.height - 1) * (h - 1)
        col = x.clamp(0, self.width - 1) / (self.width - 1) * (w - 1)
        return torch.stack([token_t, row, col], dim=-1)

    def anchor_tokens(self, anchors, query_pos, query_tok):
        """Crop tokens (+ RoPE positions on the query frame's token grid) and the descriptor token per query."""
        b, q = anchors.shape[:2]
        side, descriptor_dim = self.crop_tokens, LATENT_CHANNELS * 9
        crops = anchors[..., descriptor_dim:-2].reshape(b * q, LATENT_CHANNELS, 1, PATCH * side, PATCH * side)
        crop_tok = self.dit.embed(crops).reshape(b, q, side * side, -1)
        crop_tok = crop_tok + (self.crop_type + query_tok[:, :, None]).to(crop_tok.dtype)
        origin = anchors[..., -2:]
        offsets = torch.arange(side, device=anchors.device, dtype=torch.float32)
        rows = (origin[..., 0, None, None] + offsets[:, None]).expand(-1, -1, side, side)
        cols = (origin[..., 1, None, None] + offsets[None, :]).expand(-1, -1, side, side)
        crop_pos = torch.stack([query_pos[..., 0, None, None].expand(-1, -1, side, side), rows, cols], dim=-1)
        descriptor_tok = self.appearance(anchors[..., :descriptor_dim]) * self.appearance_scale + self.appearance_type
        tokens = torch.cat([crop_tok.float(), descriptor_tok[:, :, None].float()], dim=2)
        positions = torch.cat([crop_pos.flatten(2, 3), query_pos[:, :, None]], dim=2)
        return tokens, positions

    # ----------------------------------------------------------------------------------------------------------------
    # One window

    def forward(self, latents, queries, anchors, history=None):
        """Predict the tracks of one window.

        latents [B, 16, F, h, w] of the window's frames; queries [B, Q, 3] (t, x, y) with t relative to the window
        start (-1 if the query frame precedes the window); anchors [B, Q, A] from ``query_anchors``;
        history: optional (positions [B, Q, O, 2] (query-relative), visibility probabilities [B, Q, O],
        available [B, Q, O]) for the first O frames of the window.

        Returns the raw position estimates [B, Q, T, 2] (query-relative; see ``finalize``) and visibility logits
        [B, Q, T].
        """
        b, q = queries.shape[:2]
        f = latents.shape[2]
        frames = (f - 1) * TEMPORAL_COMPRESSION + 1
        grid = (f, latents.shape[3] // PATCH, latents.shape[4] // PATCH)

        # Track state and history flags of every frame.
        state = latents.new_zeros(b, q, frames, 2)
        has_history = latents.new_zeros(b, q, frames, 1)
        history_visibility = latents.new_zeros(b, q, frames, 1)
        if history is not None:
            positions, probabilities, available = history
            overlap = positions.shape[2]
            state[:, :, :overlap] = torch.where(available[..., None], positions.float(), 0.0)
            has_history[:, :, :overlap, 0] = available.float()
            history_visibility[:, :, :overlap, 0] = (2 * probabilities - 1).float()
        state = self.pin_query_frame(state, queries)

        # Tokens: per query [crop tokens | descriptor | track tokens of frames 0..T-1].
        query_pos = self.query_positions(queries, frames, grid)
        query_tok = self.query_embed(query_pos)
        track_tok = self.track_embed(state) + query_tok[:, :, None]
        track_tok = track_tok + has_history * (self.history_type + self.history_visibility(history_visibility))
        frame_t = torch.linspace(0, f - 1, frames, device=latents.device)
        track_pos = torch.cat(
            [frame_t[None, None, :, None].expand(b, q, -1, 1), query_pos[:, :, None, 1:].expand(-1, -1, frames, -1)],
            dim=-1,
        )
        anchor_tok, anchor_pos = self.anchor_tokens(anchors, query_pos, query_tok)
        tokens = torch.cat([anchor_tok, track_tok.float()], dim=2).flatten(1, 2)
        positions = torch.cat([anchor_pos, track_pos], dim=2).flatten(1, 2)

        features = self.dit(latents, tokens, positions).unflatten(1, (q, -1))[:, :, self.prefix :].float()
        return state - self.track_head(features), self.visibility_head(features)[..., 0]

    # ----------------------------------------------------------------------------------------------------------------
    # Full videos

    @torch.no_grad()
    def predict(self, video, queries, chunk: int = 32):
        """Track the queries through a video of any length with overlapping windows.

        video [B, T, H, W, 3] in [-1, 1] at the model resolution; queries [B, N, 3] (t, x, y) in pixels.
        Returns tracks [B, N, T, 2] (x, y) in pixels and visibility logits [B, N, T]. Frames before a query's frame
        are not meaningful (see ``Tracker`` for backward tracking). Queries are processed in chunks of ``chunk``
        (all tokens attend to each other, so the chunking slightly affects the result; the paper uses 32).
        """
        total, count = video.shape[1], queries.shape[1]
        stride = self.window - self.overlap
        anchors = self.query_anchors(video, queries)
        tracks, logits, previous = [], [], None
        for start in range(0, max(total - self.overlap, 1), stride):
            frames = video[:, start : start + self.window].to(queries.device)  # the video may live on the CPU
            valid = frames.shape[1]
            frames = torch.cat([frames, frames[:, -1:].expand(-1, self.window - valid, -1, -1, -1)], dim=1)
            latents = self.encode(frames)
            states, window_logits = [], []
            for s in range(0, count, chunk):
                window_queries = queries[:, s : s + chunk].clone()
                window_queries[..., 0] -= start
                window_queries[..., 0] = torch.where(window_queries[..., 0] < 0, -1.0, window_queries[..., 0])
                history = None
                if previous is not None:
                    available = torch.arange(self.overlap, device=queries.device) >= window_queries[..., :1]
                    history = (
                        previous[0][:, s : s + chunk, stride:],
                        previous[1][:, s : s + chunk, stride:].sigmoid(),
                        available,
                    )
                state, logit = self(latents, window_queries, anchors[:, s : s + chunk], history)
                states.append(self.finalize(state, window_queries))
                window_logits.append(logit)
            previous = torch.cat(states, dim=1), torch.cat(window_logits, dim=1)
            first = 0 if start == 0 else self.overlap
            absolute = previous[0] + self.normalize(queries[..., 1:3])[:, :, None]
            tracks.append(self.to_pixels(absolute)[:, :, first:valid])
            logits.append(previous[1][:, :, first:valid])
        return torch.cat(tracks, dim=2), torch.cat(logits, dim=2)
