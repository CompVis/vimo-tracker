"""Pseudo-label real videos with the Cosmos tracker for student distillation.

The windowing, crop and query sampling follow Track-On-R (https://github.com/gorkaydemir/track_on, MIT License,
Copyright (c) 2025 Görkay Aydemir; see licenses/Track-On-MIT.txt).

Every video is tiled into non-overlapping windows of T frames: T = 240 for the regular training clips, T = 480 for the
long clips (every 4th update), and T = 61 for videos too short for a 240-frame window (at least 61 frames). Within a
video, windows use temporal stride 2 if the video has at least 2T frames, else stride 1 (Track-On-R's rule), and
the frames left over by the tiling shift all windows by a seeded offset.

Each window gets, from its own seed:
* Track-On-R's random crop, resized to the student's 384 x 512 view with cv2 INTER_LINEAR. Note the quirk of
  Track-On-R's crop, kept as in the paper: the scale is drawn from U(0.7, 1), but the crop width is then reset to the
  full frame width, so only the height is cropped (to at least 384 px) and the aspect ratio changes.
* 256 queries from Track-On-R's hybrid sampler on the 384 x 512 view: 85 at pixels with large frame differences,
  171 at SIFT keypoints, random points if fewer were found; query frames 0, 4, ..., <= T/3.
The teacher (``vimo.load("cosmos")``, tracker + refiner) sees the same crop, resized from the source frames to its
480 x 832 input (antialiased bilinear), and tracks the queries forward. Its positions (mapped to the 384 x 512 view)
and visibilities are the labels; nothing is filtered by confidence.

Output, under --out:
    windows.json            the plan: one row per window (video, start frame, stride, seed)
    <T>f/<key>.npz          frames uint8 [T, 384, 512, 3], queries float32 [N, 3] (t, x, y), tracks float32 [T, N, 2]
                            (x, y), visible bool [T, N], all in the 384 x 512 view; positions before a query's frame
                            are not supervised (~140 MB per 240-frame window)

Usage (input layout and downloads: train/student/README.md):

    python -m train.student.pseudo_labels plan --source tao=data/tao/frames --source ovis=data/ovis/train_images \
        --source vspw=data/vspw/VSPW_480p/data --out data/student_labels
    torchrun --nproc_per_node 8 -m train.student.pseudo_labels label --out data/student_labels   # resumable

Differences to the paper's labels: the paper's teacher used an earlier refiner checkpoint than the released one, and
decoded the teacher's frames with PIL instead of OpenCV (identical up to JPEG decoder rounding). Window seeds are
derived from the video's path relative to its --source root, so crops and queries are reproducible here but not
bit-identical to the paper's cache.
"""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

VIEW = (384, 512)  # (H, W) of the student's training view
QUERIES = 256
LENGTHS = (480, 240, 61)  # long clips, regular clips, short-video fallback
EXCLUDE = Path(__file__).with_name("exclude_benchmarks.json")


def seed_of(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def frame_files(directory) -> list[Path]:
    files = [p for p in Path(directory).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    return sorted(files, key=lambda p: int("".join(c for c in p.stem if c.isdigit()) or 0))


# --- plan ------------------------------------------------------------------------------------------------------------


def tile(length: int, frames: int, rng: np.random.Generator) -> tuple[int, list[int]]:
    """Non-overlapping windows of ``frames`` frames: (stride, start frames)."""
    stride = 2 if length >= 2 * frames else 1
    span, step = (frames - 1) * stride + 1, frames * stride
    count = (length - span) // step + 1
    offset = int(rng.integers(0, length - span - (count - 1) * step + 1))
    return stride, [offset + k * step for k in range(count)]


def find_videos(dataset: str, root: Path) -> list[dict]:
    """Every directory under ``root`` holding frame images is a video; its id is the directory name (for VSPW's
    <video>/origin/ layout, the parent's name)."""
    videos = []
    for directory, _, files in os.walk(root):
        directory = Path(directory)
        count = sum(Path(f).suffix.lower() in (".jpg", ".jpeg", ".png") for f in files)
        if count:
            video_id = directory.parent.name if directory.name == "origin" else directory.name
            identity = f"{dataset}/{directory.relative_to(root)}"
            videos.append(
                dict(dataset=dataset, video_id=video_id, identity=identity, directory=str(directory), length=count)
            )
    return sorted(videos, key=lambda v: v["identity"])


def plan(sources: list[str], out: Path, exclude: str | None, lengths=LENGTHS) -> list[dict]:
    excluded = set()
    if exclude:
        excluded = {(row["dataset"], row["video_id"]) for row in json.loads(Path(exclude).read_text())["exclude"]}
    long, regular, short = lengths
    rows, dropped = [], 0
    for source in sources:
        dataset, root = source.split("=", 1)
        for video in find_videos(dataset, Path(root)):
            if (video["dataset"], video["video_id"]) in excluded:
                dropped += 1
                continue
            length = video.pop("length")
            # T-frame windows for every T the video is long enough for; the short windows only for videos without
            # a regular window (the paper's "61fshort" cache).
            arms = [t for t in (long, regular) if length >= t] or ([short] if length >= short else [])
            fingerprint = hashlib.sha256(video["identity"].encode()).hexdigest()
            for frames in arms:
                stride, starts = tile(length, frames, np.random.default_rng(int(fingerprint[:8], 16) + frames))
                for k, start in enumerate(starts):
                    key = f"{video['dataset']}-{fingerprint[:20]}-{frames}f-w{k:03d}"
                    rows.append(dict(key=key, frames=frames, start=start, stride=stride, seed=seed_of(key), **video))
    out.mkdir(parents=True, exist_ok=True)
    (out / "windows.json").write_text(json.dumps(dict(view=VIEW, queries=QUERIES, lengths=lengths, windows=rows)))
    for frames in lengths:
        selected = [r for r in rows if r["frames"] == frames]
        print(f"{frames}-frame windows: {len(selected)} from {len({r['identity'] for r in selected})} videos")
    print(f"excluded {dropped} benchmark-overlapping videos")
    return rows


# --- Track-On-R crop and hybrid queries ------------------------------------------------------------------------------


def random_crop(height: int, width: int, view=VIEW) -> tuple[int, int, int, int]:
    """Track-On-R's _random_crop_params: (top, left, crop height, crop width). Quirk kept from the paper: the width is
    reset to the full frame width, so only the height is cropped (scale U(0.7, 1), at least the view height)."""
    scale = np.random.uniform(0.7, 1.0)
    crop_h, crop_w = max(int(height * scale), view[0]), max(int(width * scale), width)
    crop_h, crop_w = min(crop_h, height), min(crop_w, width)
    top = np.random.randint(0, max(1, height - crop_h + 1))
    left = np.random.randint(0, max(1, width - crop_w + 1))
    return top, left, crop_h, crop_w


def _query_frames(frames: int) -> list[int]:
    return list(range(0, frames // 3 + 1, 4))


def _subsample(points: np.ndarray, count: int) -> np.ndarray:
    if len(points) > count:
        return points[np.random.choice(len(points), count, replace=False)]
    return points


def motion_points(video: np.ndarray, count: int) -> np.ndarray:
    """Pixels above the 95th percentile of the blurred frame difference to the next frame, at the query frames."""
    points = []
    for t in _query_frames(len(video)):
        if t >= len(video) - 1:
            continue
        gray = [cv2.cvtColor(video[s].astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) for s in (t, t + 1)]
        diff = cv2.GaussianBlur(np.abs(gray[1] - gray[0]), (5, 5), 0)
        y, x = np.where(diff > np.percentile(diff, 95))
        points.append(np.stack([np.full(len(x), t), x, y], 1).astype(np.float32))
    return _subsample(np.concatenate(points) if points else np.zeros((0, 3), np.float32), count)


def sift_points(video: np.ndarray, count: int, sift) -> np.ndarray:
    points = [
        [t, *kp.pt]
        for t in _query_frames(len(video))
        for kp in sift.detect(cv2.cvtColor(video[t].astype(np.uint8), cv2.COLOR_RGB2GRAY), None)
    ]
    return _subsample(np.array(points, np.float32).reshape(-1, 3), count)


def hybrid_queries(video: np.ndarray, count: int = QUERIES) -> np.ndarray:
    """Track-On-R's _extract_hybrid_queries: count // 3 motion points + the rest SIFT keypoints (each subsampled
    without replacement), random points if too few, then subsampled to ``count``. -> [count, 3] (t, x, y)."""
    height, width = video.shape[1:3]
    sift = cv2.SIFT_create(contrastThreshold=0.04, edgeThreshold=10)
    queries = np.concatenate([motion_points(video, count // 3), sift_points(video, count - count // 3, sift)])
    if len(queries) < count:
        extra = np.array(
            [
                [
                    np.random.choice(_query_frames(len(video))),
                    np.random.uniform(10, width - 10),
                    np.random.uniform(10, height - 10),
                ]
                for _ in range(count - len(queries))
            ],
            np.float32,
        )
        queries = np.concatenate([queries, extra])
    elif len(queries) > count:
        queries = queries[np.random.choice(len(queries), count, replace=False)]
    return queries.astype(np.float32)


# --- labelling -------------------------------------------------------------------------------------------------------


def read_window(row: dict) -> tuple[list[np.ndarray], tuple]:
    """The window's source frames (RGB uint8) cropped with Track-On-R's crop drawn from the window seed."""
    files = frame_files(row["directory"])
    paths = [files[row["start"] + t * row["stride"]] for t in range(row["frames"])]
    frames = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in paths]
    top, left, height, width = crop = random_crop(*frames[0].shape[:2])
    return [f[top : top + height, left : left + width] for f in frames], crop


@torch.no_grad()
def label_window(row: dict, teacher) -> dict:
    """Crop, queries and teacher labels of one window (see the module docstring)."""
    np.random.seed(row["seed"])
    random.seed(row["seed"])
    torch.manual_seed(row["seed"])
    crops, crop = read_window(row)
    view = np.stack([cv2.resize(f, VIEW[::-1], interpolation=cv2.INTER_LINEAR) for f in crops])
    queries = hybrid_queries(view)
    # The teacher's input: the same crop resized to its resolution frame by frame (antialiased bilinear, as vimo does).
    device, size = teacher.device, (teacher.model.height, teacher.model.width)
    video = torch.empty((len(crops), *size, 3), device=device)
    for t, frame in enumerate(crops):
        frame = torch.from_numpy(np.ascontiguousarray(frame)).to(device).permute(2, 0, 1)[None].float()
        frame = F.interpolate(frame, size=size, mode="bilinear", align_corners=False, antialias=True)
        video[t] = frame[0].permute(1, 2, 0)
    to_teacher = np.array([size[1] / VIEW[1], size[0] / VIEW[0]], np.float32)  # view (x, y) -> teacher pixels
    teacher_queries = torch.from_numpy(np.concatenate([queries[:, :1], queries[:, 1:] * to_teacher], 1)).to(device)
    tracks, visible = teacher(video, teacher_queries, backward=False)
    tracks = tracks.float().cpu().numpy() / to_teacher
    assert np.isfinite(tracks).all()
    return dict(
        frames=view,
        queries=queries,
        tracks=tracks.astype(np.float32),
        visible=visible.cpu().numpy(),
        crop_tlhw=np.array(crop),
        source_start=row["start"],
        source_stride=row["stride"],
    )


def label(out: Path, teacher, rank: int = 0, world: int = 1):
    rows = json.loads((out / "windows.json").read_text())["windows"]
    for row in rows[rank::world]:
        path = out / f"{row['frames']}f" / f"{row['key']}.npz"
        if path.exists():
            continue
        started = time.time()
        sample = label_window(row, teacher)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.stem + ".tmp.npz")
        np.savez(temporary, **sample)
        temporary.replace(path)
        print(
            json.dumps(
                dict(
                    key=row["key"],
                    rank=rank,
                    seconds=round(time.time() - started, 1),
                    visible=float(sample["visible"].mean()),
                )
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["plan", "label"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source", action="append", default=[], help="dataset=frames_root (repeat per dataset)")
    parser.add_argument("--exclude", default=str(EXCLUDE), help="benchmark-overlap list ('' to keep every video)")
    parser.add_argument("--teacher", default="cosmos", help="vimo.load() name of the teacher")
    args = parser.parse_args()
    if args.command == "plan":
        assert args.source, "Pass --source dataset=frames_root for each dataset."
        plan(args.source, args.out, args.exclude or None)
        return
    import vimo

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    cv2.setNumThreads(4)
    label(args.out, vimo.load(args.teacher, device=device), rank, world)


if __name__ == "__main__":
    main()
