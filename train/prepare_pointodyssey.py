"""Split PointOdyssey's per-sequence annotations into 160-frame clips (the full annotation files are too large to load
per training sample).

    python -m train.prepare_pointodyssey --root data/pointodyssey/train --out data/pointodyssey_clips
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, required=True, help="PointOdyssey split dir with <sequence>/rgbs, anno.npz"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clip_length", type=int, default=160)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for sequence in sorted(p for p in args.root.iterdir() if (p / "anno.npz").exists()):
        anno = np.load(sequence / "anno.npz")
        trajs, visibs, valids = anno["trajs_2d"], anno["visibs"], anno["valids"]  # [T, N, ...]
        height, width = np.asarray(Image.open(sequence / "rgbs" / "rgb_00000.jpg")).shape[:2]
        finite = np.isfinite(trajs).all(-1)
        tracks = np.nan_to_num(trajs.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        in_frame = (
            finite
            & (tracks[..., 0] >= 0)
            & (tracks[..., 0] < width)
            & (tracks[..., 1] >= 0)
            & (tracks[..., 1] < height)
        )
        valid = valids.astype(bool) & finite
        visible = valid & visibs.astype(bool) & in_frame
        for start in range(0, len(trajs) - args.clip_length + 1, args.clip_length):
            frames = slice(start, start + args.clip_length)
            np.savez_compressed(
                args.out / f"{sequence.name}_{start:06d}.npz",
                frames_dir=str(sequence / "rgbs"),
                start=start,
                end=start + args.clip_length,
                tracks=tracks[frames].transpose(1, 0, 2),
                visible=visible[frames].T,
                valid=valid[frames].T,
            )
        print(sequence.name, len(trajs), "frames")


if __name__ == "__main__":
    main()
