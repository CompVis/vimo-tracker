"""Record the tracker's own errors on the training clips (refiner training data).

Every source clip (each PointOdyssey 160-frame clip and Kubric scene) is visited once: a random 141-frame slice and
crop at 480 x 832, 256 queries from its first 40 frames, tracked with windowed inference on the clean frames and on a
degraded version (one random degradation per clip, see train/degrade.py). Per clip, <name>.npz stores the
queries, their ground truth, both predictions and a 4096-track subset of all ground-truth tracks (for synthetic
training tracks); <name>.clean.mp4 and <name>.degraded.mp4 store the frames the tracker saw, at the refiner's
resolution (near-lossless H.264).

    torchrun --nproc_per_node 8 -m train.build_refiner_data --model cosmos --out data/refiner_cosmos
"""

import argparse
import hashlib
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from vimo.hub import MODELS, load_video_tracker, weight_file
from vimo.refiner import TrackRefiner
from train.data import TrackingClips, frames, labels, query_sample, resize, sample_queries, save_video
from train.degrade import degradation_spec, degrade

CLIP, QUERY_FRAMES, QUERIES, ALL_TRACKS = 141, 40, 256, 4096


def seed_of(*parts) -> int:
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


@torch.no_grad()
def track(model, video, queries):
    """video [T, H, W, 3] uint8 at the model resolution, queries [N, 3] (t, x, y) -> tracks [N, T, 2], logits [N, T]."""
    with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
        tracks, logits = model.predict((video.float() / 127.5 - 1)[None], queries[None])
    return tracks[0].float().cpu().numpy(), logits[0].float().cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS), default="cosmos")
    parser.add_argument("--weights", help="tracker weights (default: the released ones)")
    parser.add_argument("--pointodyssey", default="data/pointodyssey_clips")
    parser.add_argument("--kubric", default="data/kubric")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    backbone, tracker_file, _ = MODELS[args.model]
    model = load_video_tracker(backbone, args.weights or weight_file(tracker_file), "cuda")
    size = (model.height, model.width)
    clips = TrackingClips(args.pointodyssey, args.kubric, CLIP, *size, QUERIES, query_frame_limit=QUERY_FRAMES)
    sources = [path for source in clips.sources for path in source]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in sources[rank::world]:
        name = Path(path).stem if path.endswith(".npz") else f"kubric_{Path(path).name}"
        target = out / f"{name}.npz"
        if target.exists():
            continue
        random.seed(seed_of("clip", path))
        np.random.seed(seed_of("clip", path) % 2**32)
        provenance = clips.provenance(path)
        clip_labels = labels(provenance, size)
        times, chosen = sample_queries(clip_labels["visible"][:, :QUERY_FRAMES], QUERIES)
        sample = query_sample(clip_labels, times, chosen)
        video = frames(provenance, range(CLIP), size).cuda()
        queries = sample["queries"].cuda()
        spec = degradation_spec(seed_of("degradation", path))
        degraded_video = degrade(video, spec)
        clean, clean_logits = track(model, video, queries)
        degraded, degraded_logits = track(model, degraded_video, queries)
        refiner_size = (TrackRefiner.height, TrackRefiner.width)
        save_video(out / f"{name}.clean.mp4", resize(video.cpu(), refiner_size))
        save_video(out / f"{name}.degraded.mp4", resize(degraded_video.cpu(), refiner_size))
        all_tracks = labels(provenance, size, tracks_subset=ALL_TRACKS)
        np.savez_compressed(
            target,
            path=path,
            time=provenance["time"],
            box=np.array(provenance["box"]),
            degradation=repr(spec),
            **{k: v.numpy() for k, v in sample.items()},
            clean=clean,
            clean_logits=clean_logits.astype(np.float16),
            degraded=degraded,
            degraded_logits=degraded_logits.astype(np.float16),
            **{f"all_{k}": v for k, v in all_tracks.items()},
        )
        epe = np.linalg.norm(clean - sample["targets"].numpy(), axis=-1)[sample["visible"].numpy()].mean()
        print(f"[{rank}] {name}: {spec['mode']}, clean EPE {epe:.2f} px", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
