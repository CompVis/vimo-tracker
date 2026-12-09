"""Corruption of the window-to-window history during training.

At inference, a window receives the previous window's predictions of the overlap frames, which contain errors. During
training, the history therefore comes from the model's own prediction on the previous window, and is additionally
perturbed (after a warm-up): offsets, drifts, spikes, switches to a nearby track, wrong visibility, "lost" tracks
(a frozen, confidently occluded history), and "blank" tracks (no history at all; only the appearance anchor identifies
the point).
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


def smooth(points, kernel_size: int = 5):
    """Moving average over time with replicate padding: points [B, Q, T, 2]."""
    b, q, t, d = points.shape
    x = points.permute(0, 1, 3, 2).reshape(b * q * d, 1, t)
    x = F.conv1d(
        F.pad(x, (kernel_size // 2, kernel_size // 2), mode="replicate"), x.new_ones(1, 1, kernel_size) / kernel_size
    )
    return x.reshape(b, q, d, t).permute(0, 1, 3, 2)


@dataclass
class HistoryCorruption:
    update_probability: float = 0.25  # per sample: corrupt this update's history at all
    track_probability: float = 0.5  # per track
    visibility_probability: float = 0.25  # per corrupted track: also corrupt visibility
    offset_std_px: float = 4.0  # all magnitudes in pixels of a 256 x 256 raster
    drift_std_px: float = 8.0
    spike_std_px: float = 8.0
    switch_distance_px: float = 32.0
    mode_weights: tuple = (0.35, 0.4, 0.2, 0.05)  # offset, drift, spike, switch to the nearest track
    start_step: int = 1000
    ramp_steps: int = 1000
    seed: int = 7351
    lost_probability: float = 0.1
    lost_offset_std_px: float = 16.0
    blank_probability: float = 0.1

    def ramp(self, step: int) -> float:
        return min(1.0, max(0.0, (step - self.start_step) / max(1, self.ramp_steps)))

    @torch.no_grad()
    def __call__(self, positions, visibility, step: int, rank: int = 0):
        """positions [B, Q, T, 2] (x, y) on the 256 raster; visibility probabilities [B, Q, T].

        Returns corrupted positions, visibility probabilities and the blank mask [B, Q]."""
        batch, queries, frames, _ = positions.shape
        device = positions.device
        generator = torch.Generator(device=device).manual_seed(self.seed + step * 100003 + rank)

        def uniform(*shape):
            return torch.rand(shape, device=device, generator=generator)

        def normal(*shape):
            return torch.randn(shape, device=device, generator=generator)

        ramp = self.ramp(step)
        selected = (uniform(batch, 1) < self.update_probability * ramp) & (
            uniform(batch, queries) < self.track_probability
        )
        modes = torch.multinomial(
            positions.new_tensor(self.mode_weights), batch * queries, replacement=True, generator=generator
        ).reshape(batch, queries)
        offset = normal(batch, queries, 1, 2) * self.offset_std_px
        time = torch.linspace(0, 1, frames, device=device).view(1, 1, frames, 1)
        drift = smooth(offset + time * normal(batch, queries, 1, 2) * self.drift_std_px)
        center = uniform(batch, queries, 1, 1) * (frames - 1)
        frame = torch.arange(frames, device=device).view(1, 1, frames, 1)
        spike = (1 - (frame - center).abs() / 2).clamp_min(0) * normal(batch, queries, 1, 2) * self.spike_std_px
        candidate = positions + torch.where((modes == 0)[..., None, None], offset, drift)
        candidate = torch.where((modes == 2)[..., None, None], positions + spike, candidate)
        if queries > 1:  # switch to the nearest other track (falls back to drift if none is close)
            distances = torch.cdist(positions[:, :, 0].float(), positions[:, :, 0].float())
            distances.diagonal(dim1=-2, dim2=-1).fill_(float("inf"))
            nearest_distance, nearest = distances.min(-1)
            other = positions.gather(1, nearest[..., None, None].expand(batch, queries, frames, 2))
            switched = positions.lerp(other, (time * 2).clamp(max=1))
            switch = (modes == 3) & (nearest_distance < self.switch_distance_px)
            candidate = torch.where(switch[..., None, None], switched, candidate)
        result = torch.where(selected[..., None, None], candidate, positions).to(positions.dtype)

        wrong = selected & (uniform(batch, queries) < self.visibility_probability)
        start = (uniform(batch, queries, 1) * max(1, frames // 2)).long()
        wrong = wrong[..., None] & (frame.reshape(1, 1, frames) >= start)
        wrong_probability = torch.where(uniform(batch, queries, 1) < 0.5, 0.1, 0.9)
        probabilities = torch.where(wrong, wrong_probability, visibility).to(visibility.dtype)

        lost = uniform(batch, queries) < self.lost_probability * ramp
        frozen = positions[:, :, :1] + normal(batch, queries, 1, 2) * self.lost_offset_std_px
        result = torch.where(lost[..., None, None], frozen.expand_as(positions).to(result.dtype), result)
        probabilities = torch.where(lost[..., None], torch.zeros_like(probabilities), probabilities)

        blank_generator = torch.Generator(device=device).manual_seed(self.seed + 1_000_003 + step * 100003 + rank)
        blank = torch.rand((batch, queries), device=device, generator=blank_generator) < self.blank_probability * ramp
        return result, probabilities, blank
