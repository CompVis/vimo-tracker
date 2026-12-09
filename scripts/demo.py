"""Track points in a video and save a visualization.

python -m scripts.demo --video input.mp4                                     # 32 random points in frame 0
python -m scripts.demo --video input.mp4 --queries "0,320,180; 30,100,200"  # (t, x, y) per point
python -m scripts.demo --video input.mp4 --model fast                       # the distilled online tracker
"""

import argparse

import numpy as np
import torch

import vimo
from vimo.utils import draw_tracks, read_video, write_video


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", default="cosmos", choices=["cosmos", "wan", "fast"])
    parser.add_argument("--queries", help='"t,x,y; t,x,y; ..." in pixels of the input video')
    parser.add_argument("--num_queries", type=int, default=32, help="random queries if --queries is not given")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_frames", type=int)
    parser.add_argument("--out", default="tracks.mp4")
    parser.add_argument("--fps", type=float, default=24)
    args = parser.parse_args()

    video = read_video(args.video, args.max_frames)
    tracker = vimo.load(args.model)
    if args.queries:
        queries = np.array([[float(v) for v in point.split(",")] for point in args.queries.split(";")])
    else:  # random points in the first frame
        height, width = video.shape[1:3]
        rng = np.random.default_rng(args.seed)
        n = args.num_queries
        queries = np.stack([np.zeros(n), rng.random(n) * width, rng.random(n) * height], 1)
    tracks, visible = tracker(video, queries)
    print(f"tracked {len(queries)} points through {len(video)} frames")
    np.savez(
        args.out.rsplit(".", 1)[0] + ".npz", tracks=tracks.cpu().numpy(), visible=visible.cpu().numpy(), queries=queries
    )
    write_video(args.out, draw_tracks(video, tracks.cpu().numpy(), visible.cpu().numpy(), queries), args.fps)
    print("wrote", args.out)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
