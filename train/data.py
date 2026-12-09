"""Synthetic training data: PointOdyssey and CoTracker3's Kubric (MOVi-F, 120 frames, 512 x 512).

Expected layouts (see train/README.md for downloads and `prepare_pointodyssey.py`):

    pointodyssey_clips/<sequence>_<start>.npz   (160-frame clips; frames read from the PointOdyssey rgbs/ folders)
    kubric/<scene>/frames/000.png ...   and   kubric/<scene>/<scene>.npy

A clip is drawn with a random temporal offset and a random crop of the frame with the model's aspect ratio, resized to
the model resolution. Labels per track and frame:

* ``visible``: the point is visible and inside the crop,
* ``track_valid``: the position is a valid supervision target (ground truth exists, inside the frame and the crop),
* ``visibility_valid``: the visibility label is valid (ground truth exists).

Every clip is described by its provenance (source file, frame indices, crop box), from which ``frames`` and ``labels``
replay it exactly; the refiner training uses this to revisit clips the tracker was run on.
"""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset

COORDINATE_LIMIT = 1.25  # positions are clipped to 1.25x the image extent around its center


def mirrored_indices(length: int, clip_length: int) -> np.ndarray:
    """0, 1, ..., P-1, P-2, ...: ping-pong a short clip to ``clip_length`` frames (Kubric 120 -> 141)."""
    index = np.arange(clip_length)
    return np.where(index < length, index, 2 * (length - 1) - index)


def aspect_crop_box(height: int, width: int, target_height: int, target_width: int):
    """Largest random crop (left, top, width, height) of the frame with the target aspect ratio."""
    if width * target_height > height * target_width:
        crop_h, crop_w = height, max(1, min(width, round(height * target_width / target_height)))
    else:
        crop_h, crop_w = max(1, min(height, round(width * target_height / target_width))), width
    return random.randrange(width - crop_w + 1), random.randrange(height - crop_h + 1), crop_w, crop_h


def resize(frames, size):
    """uint8 [T, H, W, 3] (numpy or tensor) -> bilinear (antialiased) resize -> uint8 tensor [T, h, w, 3]."""
    video = torch.as_tensor(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)
    out = [
        F.interpolate(chunk.float(), size=size, mode="bilinear", align_corners=False, antialias=True)
        for chunk in video.split(8)
    ]
    return torch.cat(out).round().clamp(0, 255).byte().permute(0, 2, 3, 1)


def frame_paths(path):
    """Frame files of a source clip: a PointOdyssey clip (.npz from prepare_pointodyssey.py) or a Kubric scene dir."""
    path = Path(path)
    if path.suffix == ".npz":
        clip = np.load(path)
        return [Path(str(clip["frames_dir"])) / f"rgb_{i:05d}.jpg" for i in range(clip["start"], clip["end"])]
    return sorted((path / "frames").glob("*.png"))


def load_tracks(path):
    """All tracks of a source clip: tracks [N, T, 2] (x, y) in source pixels, visible [N, T], valid [N, T]."""
    path = Path(path)
    if path.suffix == ".npz":
        clip = np.load(path)
        return clip["tracks"].astype(np.float32), clip["visible"], clip["valid"]
    data = np.load(path / f"{path.name}.npy", allow_pickle=True).item()
    tracks = data["coords"].astype(np.float32)
    valid = np.isfinite(tracks).all(-1)
    return np.nan_to_num(tracks), ~data["visibility"].astype(bool) & valid, valid


def frames(provenance, indices, size):
    """The clip frames ``indices`` (clip-relative) at ``size``: uint8 tensor [len(indices), h, w, 3]."""
    paths = frame_paths(provenance["path"])
    left, top, w, h = provenance["box"]
    images = [
        np.asarray(Image.open(paths[provenance["time"][i]]).convert("RGB"))[top : top + h, left : left + w]
        for i in indices
    ]
    return resize(np.stack(images), size)


def labels(provenance, size, tracks_subset=None):
    """All tracks of the clip in pixels of ``size`` and their labels (see module docstring), [N, T, ...]."""
    tracks, visible, valid = load_tracks(provenance["path"])
    if tracks_subset and len(tracks) > tracks_subset:  # a random subset is enough for uniform query sampling
        rows = np.sort(np.random.choice(len(tracks), tracks_subset, replace=False))
        tracks, visible, valid = tracks[rows], visible[rows], valid[rows]
    time = provenance["time"]
    tracks, visible, valid = tracks[:, time], visible[:, time], valid[:, time]
    source_h, source_w = provenance["source_hw"]
    left, top, crop_w, crop_h = provenance["box"]
    x, y = tracks[..., 0], tracks[..., 1]
    in_frame = (x >= 0) & (x < source_w) & (y >= 0) & (y < source_h)
    in_crop = (x >= left) & (x < left + crop_w) & (y >= top) & (y < top + crop_h)
    crop_norm = np.clip((tracks - [left, top]) / [crop_w / 2, crop_h / 2] - 1, -COORDINATE_LIMIT, COORDINATE_LIMIT)
    track_valid = valid & in_frame & in_crop
    return dict(
        tracks=((crop_norm + 1) * [size[1] / 2, size[0] / 2]).astype(np.float32),
        visible=visible & track_valid,
        track_valid=track_valid,
        visibility_valid=valid,
    )


def save_video(path, frames, crf: int = 10):
    """Store uint8 frames [T, H, W, 3] as near-lossless H.264 (4:4:4 chroma)."""
    import av

    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width, stream.height, stream.pix_fmt = frames.shape[2], frames.shape[1], "yuv444p"
        stream.options = {"crf": str(crf), "preset": "medium"}
        for image in np.asarray(frames):
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def load_video(path) -> np.ndarray:
    import av

    with av.open(str(path)) as container:
        return np.stack([frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)])


def sample_queries(visible: np.ndarray, num_queries: int, t0_probability: float = 0.8):
    """Query frames and tracks: a fraction ``t0_probability`` at frame 0, the rest at random frames where some point is
    visible; each query picks a track visible at its frame. visible [N, T] -> (times [Q], track indices [Q])."""
    visible_times = np.flatnonzero(visible.any(0))
    if visible[:, 0].any():
        times = np.zeros(num_queries, dtype=np.int64)
        late = np.random.random(num_queries) >= t0_probability
        later_times = visible_times[visible_times > 0]
        if len(later_times):
            times[late] = np.random.choice(later_times, size=int(late.sum()))
    else:
        times = np.random.choice(visible_times, size=num_queries)
    tracks = np.empty(num_queries, dtype=np.int64)
    for t in np.unique(times):
        selected = times == t
        candidates = np.flatnonzero(visible[:, t])
        tracks[selected] = np.random.choice(
            candidates, size=int(selected.sum()), replace=len(candidates) < selected.sum()
        )
    return times, tracks


def sample_queries_uniform(visible: np.ndarray, num_queries: int):
    """Uniform queries: random tracks that are visible somewhere, each at a random frame where it is visible."""
    candidates = np.flatnonzero(visible.any(1))
    tracks = np.random.choice(candidates, size=num_queries, replace=len(candidates) < num_queries)
    times = np.array([np.random.choice(np.flatnonzero(visible[i])) for i in tracks])
    return times, tracks


def query_sample(clip_labels, times, chosen):
    """Queries (t, x, y) and per-query labels; a point counts as not visible before its query frame."""
    tracks = clip_labels["tracks"]
    frames = np.arange(tracks.shape[1])
    return dict(
        queries=torch.from_numpy(np.concatenate([times[:, None], tracks[chosen, times]], 1).astype(np.float32)),
        targets=torch.from_numpy(tracks[chosen]),
        visible=torch.from_numpy(clip_labels["visible"][chosen] & (frames >= times[:, None])),
        track_valid=torch.from_numpy(clip_labels["track_valid"][chosen]),
        visibility_valid=torch.from_numpy(clip_labels["visibility_valid"][chosen]),
    )


class TrackingClips(Dataset):
    """Clips of ``clip_length`` frames from PointOdyssey and Kubric (50/50), with ``num_queries`` query points.

    ``query_frame_limit``: queries are sampled from the first frames only (40 for the 141-frame rollout clips, so that
    every query lies in the first window).
    """

    def __init__(
        self,
        pointodyssey: str,
        kubric: str,
        clip_length: int,
        height: int,
        width: int,
        num_queries: int = 32,
        query_frame_limit: int | None = None,
        length: int = 10**9,
    ):
        self.sources = [
            sorted(map(str, Path(pointodyssey).glob("*.npz"))),
            sorted(str(p) for p in Path(kubric).iterdir() if (p / f"{p.name}.npy").exists()),
        ]
        assert all(self.sources), "No training data found."
        self.clip_length, self.size, self.num_queries = clip_length, (height, width), num_queries
        self.query_frame_limit = query_frame_limit or clip_length
        self.length = length

    def __len__(self):
        return self.length

    def provenance(self, path=None):
        """Draw a clip (of ``path``, or of a random source): source, frame indices (Kubric is mirrored to the clip
        length) and crop box."""
        path = path or random.choice(self.sources[random.random() >= 0.5])
        paths = frame_paths(path)
        length = len(paths)
        time = np.arange(length) if length >= self.clip_length else mirrored_indices(length, self.clip_length)
        offset = random.randrange(len(time) - self.clip_length + 1)
        source_hw = Image.open(paths[0]).size[::-1]
        return dict(
            path=path,
            time=time[offset : offset + self.clip_length],
            source_hw=source_hw,
            box=aspect_crop_box(*source_hw, *self.size),
        )

    def __getitem__(self, index):
        provenance = self.provenance()
        clip_labels = labels(provenance, self.size)
        times, chosen = sample_queries(clip_labels["visible"][:, : self.query_frame_limit], self.num_queries)
        return dict(
            video=frames(provenance, range(self.clip_length), self.size), **query_sample(clip_labels, times, chosen)
        )


class RolloutGroups(Dataset):
    """One training group: a 141-frame clip trained window by window (0-60, 40-100, 80-140) and a 61-frame clip."""

    def __init__(
        self,
        pointodyssey: str,
        kubric: str,
        height: int,
        width: int,
        window: int = 61,
        stride: int = 40,
        windows: int = 3,
        num_queries: int = 32,
    ):
        span = window + (windows - 1) * stride
        self.chained = TrackingClips(pointodyssey, kubric, span, height, width, num_queries, query_frame_limit=stride)
        self.standalone = TrackingClips(pointodyssey, kubric, window, height, width, num_queries)

    def __len__(self):
        return len(self.chained)

    def __getitem__(self, index):
        return self.chained[index], self.standalone[index]
