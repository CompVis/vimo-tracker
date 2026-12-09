"""Training data of the student: pseudo-labelled real windows and Kubric, mixed 50:50 in every update.

* ``RealWindows``: the windows written by train/student/pseudo_labels.py, drawn video-uniformly (a video, then one of
  its windows), so long videos do not dominate. Fresh label-consistent geometric augmentation and Track-On-R's
  photometric augmentation per draw.
* ``KubricClips``: CoTracker3's Kubric MOVi-F data (120 frames at 512 x 512; layout as in train/data.py), 61-frame
  clips with occluder / colour / zoom-crop augmentation to 384 x 512 and 256 tracks (see ``kubric_queries``).
* ``MixedData`` + ``BalancedSampler``: each update has exactly global_batch / 2 real and global_batch / 2 Kubric
  samples; every ``long_every``-th update draws its real samples from the long (480-frame) windows instead. A sample
  is a pure function of (update, slot, seed), so a resumed run sees the same data as an uninterrupted one.

Every sample: video float32 [T, 3, 384, 512] in [0, 255], queries [N, 3] (t, x, y), tracks [T, N, 2] (x, y),
visible bool [T, N], synthetic bool; positions are in pixels of the 384 x 512 frames.
"""

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .augment import GeometricConfig, augment_geometry, kubric_photometric, kubric_spatial, photometric_real

SIZE = (384, 512)  # (H, W)
QUERIES = 256


class RealWindows(Dataset):
    """Pseudo-labelled windows of the given lengths; an item is a video, its window is drawn at random.

    The regular pool reads lengths (240, 61): the 61-frame windows exist only for videos too short for 240 frames,
    so each video contributes windows of one length. The long pool reads (480,)."""

    def __init__(self, root, lengths, geometry: GeometricConfig | None = GeometricConfig()):
        self.root, self.geometry = Path(root), geometry
        plan = json.loads((self.root / "windows.json").read_text())["windows"]
        videos = {}
        for row in plan:
            if row["frames"] in lengths:
                videos.setdefault(row["identity"], []).append(self.root / f"{row['frames']}f" / f"{row['key']}.npz")
        self.videos = [videos[key] for key in sorted(videos)]
        missing = [p for paths in self.videos for p in paths if not p.exists()]
        assert self.videos and not missing, f"{len(missing)} windows are not labelled yet, e.g. {missing[:3]}"

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, index):
        windows = self.videos[index]
        with np.load(windows[np.random.randint(len(windows))]) as data:
            rgb, queries = data["frames"].astype(np.float32), data["queries"]
            tracks, visible = data["tracks"], data["visible"]
        if self.geometry is not None:
            rng = np.random.default_rng(np.random.randint(2**32))
            rgb, queries, tracks, visible = augment_geometry(rng, self.geometry, rgb, queries, tracks, visible)
        video = photometric_real(rgb)
        return dict(
            video=torch.from_numpy(np.ascontiguousarray(video.transpose(0, 3, 1, 2))),
            queries=torch.from_numpy(queries).float(),
            tracks=torch.from_numpy(tracks).float(),
            visible=torch.from_numpy(visible).bool(),
            synthetic=torch.tensor(False),
        )


def kubric_queries(tracks: torch.Tensor, visible: torch.Tensor, random_fraction: float = 0.25) -> torch.Tensor:
    """Query frame per track: a uniformly random visible frame for a random ``random_fraction`` of the tracks, the
    first visible frame for the others. tracks [T, N, 2], visible [T, N] -> queries [N, 3] (t, x, y)."""
    frames, count = visible.shape
    seen = visible.bool()
    first = torch.where(seen, torch.arange(frames)[:, None], frames).min(0).values.clamp(max=frames - 1)
    # a random visible frame per track: the argmax of uniform noise over the visible frames
    random = torch.where(seen, torch.rand(frames, count), -1.0).argmax(0)
    pick = torch.rand(count) < random_fraction
    times = torch.where(pick & seen.any(0), random, first)
    return torch.cat([times[:, None].float(), tracks[times, torch.arange(count)]], 1)


class KubricClips(Dataset):
    """CoTracker3 Kubric scenes (``<root>/<scene>/frames/*.png``, ``<root>/<scene>/<scene>.npy``)."""

    def __init__(self, root, frames: int = 61, queries: int = QUERIES):
        self.scenes = sorted(p for p in Path(root).iterdir() if (p / f"{p.name}.npy").exists())
        assert self.scenes, f"No Kubric scenes in {root}"
        self.frames, self.queries = frames, queries

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, index):
        scene = self.scenes[index]
        data = np.load(scene / f"{scene.name}.npy", allow_pickle=True).item()
        length = data["coords"].shape[1]
        # Stride 2 only if the scene has 2 x 61 frames, so CoTracker3's 120-frame scenes give 61 consecutive frames.
        stride = 2 if length >= 2 * self.frames else 1
        start = int(np.random.randint(0, length - self.frames * stride + 1))
        times = np.arange(start, start + self.frames * stride, stride)
        coords = data["coords"][:, times].astype(np.float32)
        finite = np.isfinite(coords).all(-1)
        # As the paper's Kubric copy: positions clipped to 1.25x the frame around its centre (512 px: [-64, 576]).
        tracks = np.clip(np.nan_to_num(coords), -64, 576).transpose(1, 0, 2).copy()
        visible = (~data["visibility"][:, times] & finite).T.copy()
        paths = sorted((scene / "frames").glob("*.png"))
        rgbs = np.stack([cv2.cvtColor(cv2.imread(str(paths[t])), cv2.COLOR_BGR2RGB) for t in times])

        rgbs, tracks, visible = kubric_photometric(rgbs, tracks, visible)
        rgbs, tracks = kubric_spatial(rgbs, tracks, visible, SIZE)
        x, y = tracks[..., 0], tracks[..., 1]
        visible &= (x >= 0) & (x < SIZE[1]) & (y >= 0) & (y < SIZE[0])
        # tracks seen in the first or middle frame; if too few, every track seen in at least two frames
        eligible = visible[0] | visible[self.frames // 2]
        if eligible.sum() < self.queries:
            eligible = visible.sum(0) >= 2
        candidates = np.flatnonzero(eligible)
        if len(candidates) < self.queries:  # does not happen for MOVi-F scenes with 61 frames
            raise ValueError(f"{scene}: only {len(candidates)} visible tracks after augmentation")
        selected = candidates[torch.randperm(len(candidates))[: self.queries].numpy()]
        tracks = torch.from_numpy(tracks[:, selected].copy()).float()
        visible = torch.from_numpy(visible[:, selected].copy())
        return dict(
            video=torch.from_numpy(np.ascontiguousarray(rgbs.transpose(0, 3, 1, 2))).float(),
            queries=kubric_queries(tracks, visible),
            tracks=tracks,
            visible=visible,
            synthetic=torch.tensor(True),
        )


class MixedData(Dataset):
    """Indexed by (synthetic, position, draw seed) from ``BalancedSampler``.

    Every pool is read in per-epoch permutations, epoch e of pool p seeded by seed + e + 100000 p. With ``long`` and
    ``long_every``, update u with u % long_every == long_every - 1 draws all its real samples from the long pool."""

    def __init__(
        self,
        real: Dataset,
        kubric: Dataset,
        long: Dataset | None = None,
        long_every: int = 0,
        half_batch: int = 16,
        seed: int = 1234,
    ):
        assert long is None or long_every >= 2
        self.pools = {0: real, 1: kubric, 2: long}
        self.long_every, self.half, self.seed = long_every, half_batch, seed
        self.orders = {}

    def __len__(self):
        return sum(len(pool) for pool in self.pools.values() if pool is not None)

    def __getitem__(self, item):
        synthetic, position, draw_seed = item
        random.seed(draw_seed)
        np.random.seed(draw_seed)
        torch.manual_seed(draw_seed)
        cv2.setNumThreads(1)
        pool = 1 if synthetic else 0
        if not synthetic and self.pools[2] is not None:
            update = position // self.half
            if update % self.long_every == self.long_every - 1:  # the k-th long sample overall
                pool, position = 2, (update // self.long_every) * self.half + position % self.half
            else:  # regular samples stay a contiguous stream
                position -= (update // self.long_every) * self.half
        source = self.pools[pool]
        epoch, offset = divmod(position, len(source))
        if (pool, epoch) not in self.orders:
            rng = np.random.default_rng(self.seed + epoch + 100000 * pool)
            self.orders = {(pool, epoch): rng.permutation(len(source))}
        return source[int(self.orders[pool, epoch][offset])]


class BalancedSampler(Sampler):
    """Updates start..stop-1 for one rank: global_batch samples per update (half real, half Kubric), split over the
    ranks and ``global_batch / world`` micro-batches of one sample. Yields (synthetic, position, draw seed)."""

    def __init__(self, start: int, stop: int, rank: int, world: int, global_batch: int = 32, seed: int = 1234):
        assert global_batch % world == 0 and global_batch % 2 == 0, "global_batch must be even and divisible by world"
        self.start, self.stop, self.rank, self.world, self.seed = start, stop, rank, world, seed
        self.half, self.accumulation = global_batch // 2, global_batch // world

    def __iter__(self):
        for update in range(self.start, self.stop):
            for micro in range(self.accumulation):
                slot = micro * self.world + self.rank
                synthetic = bool((slot + update) % 2)
                position = update * self.half + slot // 2
                yield synthetic, position, (self.seed + 2 * position + int(synthetic)) % 2**32

    def __len__(self):
        return (self.stop - self.start) * self.accumulation
