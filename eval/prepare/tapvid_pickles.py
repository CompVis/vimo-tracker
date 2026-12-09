"""Unpack TAP-Vid RoboTAP and RGB-Stacking into one .npz per clip plus index.json (the layout benchmarks.py reads).

    python -m eval.prepare.tapvid_pickles --data_root DIR --robotap robotap.zip --rgb_stacking tapvid_rgb_stacking.zip

Sources (tapnet/tapvid/README.md): https://storage.googleapis.com/dm-tapnet/robotap/robotap.zip and
https://storage.googleapis.com/dm-tapnet/tapvid_rgb_stacking.zip. The pickles are read with an unpickler that admits
numpy arrays only. Writes <data_root>/robotap/split<k>--<key>.npz (all 5 splits, 265 clips) and
<data_root>/rgb_stacking/rgbs<index>.npz (50 clips), each with video uint8 [T, H, W, 3], points float32 [N, T, 2]
(normalised x, y) and occluded bool [N, T].
"""

import argparse
import json
import zipfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from ..benchmarks import NumpyUnpickler


def robotap_clips(path: Path) -> Iterator[tuple[str, dict]]:
    with zipfile.ZipFile(path) as archive:
        for split in range(5):
            with archive.open(f"robotap/robotap_split{split}.pkl") as handle:
                data = NumpyUnpickler(handle).load()
            for key, clip in sorted(data.items()):
                yield f"split{split}--{key}", clip


def rgb_stacking_clips(path: Path) -> Iterator[tuple[str, dict]]:
    with zipfile.ZipFile(path) as archive, archive.open("tapvid_rgb_stacking/tapvid_rgb_stacking.pkl") as handle:
        data = NumpyUnpickler(handle).load()
    for index, clip in enumerate(data if isinstance(data, list) else [data[k] for k in sorted(data)]):
        yield f"rgbs{index:03d}", clip


def unpack(clips: Iterator[tuple[str, dict]], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for name, clip in clips:
        video = np.asarray(clip["video"], np.uint8)
        points, occluded = np.asarray(clip["points"], np.float32), np.asarray(clip["occluded"], bool)
        assert points.shape == (*occluded.shape, 2) and occluded.shape[1] == len(video), name
        np.savez(out / f"{name}.npz", video=video, points=points, occluded=occluded)
        index.append(dict(clip=name, frames=len(video), tracks=len(points)))
        print(name, video.shape, points.shape, flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--robotap", type=Path, help="robotap.zip")
    parser.add_argument("--rgb_stacking", type=Path, help="tapvid_rgb_stacking.zip")
    args = parser.parse_args()
    if args.robotap:
        unpack(robotap_clips(args.robotap), args.data_root / "robotap")
    if args.rgb_stacking:
        unpack(rgb_stacking_clips(args.rgb_stacking), args.data_root / "rgb_stacking")


if __name__ == "__main__":
    main()
