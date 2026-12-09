"""User-facing tracker: any video resolution and length, queries in video pixels, optional refinement."""

import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import VideoTracker
from .refiner import TrackRefiner
from .utils import read_video


def resize(video, size):
    """video [T, H, W, 3] float -> [T, h, w, 3], bilinear with antialiasing."""
    if tuple(video.shape[1:3]) == tuple(size):
        return video
    frames = F.interpolate(video.permute(0, 3, 1, 2), size=size, mode="bilinear", align_corners=False, antialias=True)
    return frames.permute(0, 2, 3, 1)


def resize_frames(video, size, device, convert=None, block: int = 64):
    """Resize video [T, H, W, 3] to ``size`` block by block on ``device`` (bilinear with antialiasing, after
    ``convert`` if given). The result stays on the device of ``video``, so a CPU video never occupies the GPU as a
    whole and GPU memory does not grow with the video's length or resolution."""
    out = []
    for start in range(0, len(video), block):
        frames = resize(video[start : start + block].to(device).float(), size)
        out.append((convert(frames) if convert else frames).to(video.device))
    return torch.cat(out)


def grid_queries(grid_size: int, height: int, width: int, frame: int = 0):
    """grid_size x grid_size queries (t, x, y) at the centers of a regular grid over the frame."""
    y, x = torch.meshgrid(
        (torch.arange(grid_size) + 0.5) * height / grid_size,
        (torch.arange(grid_size) + 0.5) * width / grid_size,
        indexing="ij",
    )
    return torch.stack([torch.full_like(x, frame), x, y], dim=-1).reshape(-1, 3)


class PointTracker(nn.Module):
    """Shared front end: input conversion, query grids and optional backward tracking. Subclasses implement
    ``_track``."""

    @property
    def device(self):
        return next(self.parameters()).device

    @torch.no_grad()
    def forward(
        self,
        video,
        queries=None,
        grid_size: int | None = None,
        grid_query_frame: int = 0,
        backward: bool = False,
        **kwargs,
    ):
        """Track points through a video.

        video: path of a video file, or frames [T, H, W, 3] RGB, uint8 or float in [0, 255] (numpy array or tensor),
            any resolution and length.
        queries: [N, 3] rows (t, x, y): the frame index and pixel position of each point to track. Alternatively,
            ``grid_size`` tracks a grid_size x grid_size grid of points from frame ``grid_query_frame``.
        backward: also track queries with t > 0 backwards in time (a second pass on the reversed video). By default
            a point is only tracked forward from its query frame: before it, its position is undefined and it is
            not visible.

        Returns tracks [T, N, 2] (x, y) in pixels of ``video`` and visibility [T, N] (bool).
        """
        if isinstance(video, (str, os.PathLike)):
            video = read_video(video)
        video = video if torch.is_tensor(video) else torch.from_numpy(np.asarray(video))  # stays where it is (CPU)
        frames, height, width = video.shape[:3]
        if queries is None:
            assert grid_size, "Pass queries or grid_size."
            queries = grid_queries(grid_size, height, width, grid_query_frame)
        queries = torch.as_tensor(queries, dtype=torch.float32, device=self.device).reshape(-1, 3)
        assert ((queries[:, 0] >= 0) & (queries[:, 0] < frames)).all(), "Query frames must lie in the video."
        tracks, logits = self._track(video, queries, **kwargs)
        later = queries[:, 0] > 0
        if backward and later.any():
            reversed_queries = queries[later].clone()
            reversed_queries[:, 0] = frames - 1 - reversed_queries[:, 0]
            back_tracks, back_logits = self._track(video.flip(0), reversed_queries, **kwargs)
            before = torch.arange(frames, device=self.device)[:, None] < queries[later, 0]
            tracks[:, later] = torch.where(before[..., None], back_tracks.flip(0), tracks[:, later])
            logits[:, later] = torch.where(before, back_logits.flip(0), logits[:, later])
        visible = logits > 0
        if not backward:  # a point appears at its query frame
            visible &= torch.arange(frames, device=self.device)[:, None] >= queries[:, 0]
        return tracks, visible

    def _track(self, video, queries, **kwargs):
        """video [T, H, W, 3] in [0, 255] (any device; frames are moved to the GPU as needed); queries [N, 3]
        (t, x, y) -> tracks [T, N, 2], visibility logits [T, N]; positions before a query's frame may be arbitrary."""
        raise NotImplementedError


class Tracker(PointTracker):
    """Video DiT tracker followed by the local refiner.

    >>> tracker = vimo.load("cosmos")
    >>> tracks, visibility = tracker(video, queries)   # video [T, H, W, 3] uint8, queries [N, 3] (t, x, y)

    Extra keyword arguments: ``refine`` (apply the refiner, default True) and ``chunk`` (queries per DiT pass; the
    queries of a chunk attend to each other, the paper uses 32).
    """

    def __init__(self, model: VideoTracker, refiner: TrackRefiner | None = None):
        super().__init__()
        self.model, self.refiner = model, refiner

    def _track(self, video, queries, refine: bool = True, chunk: int = 32):
        height, width = video.shape[1:3]
        model, device = self.model, self.device
        model_queries = queries * queries.new_tensor([1.0, model.width / width, model.height / height])
        # resized on the GPU block by block, kept where the video is; the model moves one window at a time
        model_video = resize_frames(video, (model.height, model.width), device, lambda f: f / 127.5 - 1)
        with torch.autocast(device.type, torch.bfloat16, cache_enabled=False):
            tracks, logits = model.predict(model_video[None], model_queries[None], chunk=chunk)
        if refine and self.refiner is not None:
            refiner = self.refiner
            frames = resize_frames(
                model_video,
                (refiner.height, refiner.width),
                device,
                lambda f: ((f + 1) * 127.5).round().clamp(0, 255).byte(),
            )
            to_refiner = tracks.new_tensor([refiner.width / model.width, refiner.height / model.height])
            refiner_queries = model_queries * torch.cat([to_refiner.new_ones(1), to_refiner])
            tracks = refiner.refine(frames[None], refiner_queries[None], tracks * to_refiner, chunk=chunk) / to_refiner
        tracks = tracks[0] * tracks.new_tensor([width / model.width, height / model.height])
        return tracks.transpose(0, 1), logits[0].float().transpose(0, 1)
