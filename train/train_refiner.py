"""Train the local refiner on the tracker's own errors (train/build_refiner_data.py) and synthetic errors (DDP).

    torchrun --nproc_per_node 8 -m train.train_refiner --data data/refiner_cosmos --accumulation 8 --out runs/refiner

Paper recipe: 20k steps, global batch 128 (GPUs x --batch_size x --accumulation), AdamW, LR 1e-4 with 300 warm-up
steps, Huber loss on both updates. A sample is a random window of a recorded 141-frame clip, of a length drawn per
step from {31, 61, 101, 141}, with 32 tracks. Half of the tracks are recorded queries with the tracker's predictions on
the clean or the degraded clip (whose frames the refiner then sees); their query frames may precede the window, in
which case these frames are appended to the window. The other half are uniform queries inside the window with small
synthetic errors (at most 8 px).
"""

import argparse
import json
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset

from vimo.refiner import TrackRefiner
from train.data import load_video, sample_queries_uniform
from train.history import smooth

RECORD_SIZE = (480, 832)  # resolution of the recorded clips (tracker input)
WINDOWS = (31, 61, 101, 141)
QUERIES, MAX_QUERY_FRAMES, MAX_OFFSET_PX = 32, 8, 8.0
# Corruption of the coarse tracks per slot: the tracker's own errors, or synthetic errors (on a 256 raster).
MODES = {
    "recorded": 0.5,
    "clean": 0.125,
    "gaussian": 0.0625,
    "stable_clean": 1 / 12,
    "stable_spikes": 0.0625,
    "mild_drift": 0.0625,
    "drifty": 1 / 24,
    "long_drift": 0.0625,
}


def synthetic_errors(points, visible, mode: str, magnitude: float = 0.5):
    """Perturb ground-truth tracks points [Q, T, 2] on a 256 raster (see the paper's appendix)."""
    q, t, _ = points.shape
    base = points + torch.randn_like(points)
    if mode == "clean":
        return points
    if mode == "gaussian":
        out = points + torch.randn_like(points) * 0.03 * 256
    elif mode == "stable_clean":
        out = smooth((base + torch.cumsum(torch.randn_like(points) * 2.0, 1))[None])[0]
    elif mode == "stable_spikes":
        out = base + torch.cumsum(torch.randn_like(points) * 4.0, 1)
        if t > 2:
            spikes = torch.randint(1, t - 1, (2,))
            out[:, spikes] += torch.randn(q, 2, 2) * 8.0
        out = smooth(out[None], kernel_size=3)[0]
    elif mode == "long_drift":
        direction = F.normalize(torch.randn(q, 1, 2), dim=-1)
        out = smooth((base + direction * torch.linspace(0, 1, t).view(1, t, 1) * 64.0)[None])[0]
    else:  # mild_drift / drifty: after an occlusion, fade over to a nearby visible track
        threshold, noise = (16.0, 8.0) if mode == "mild_drift" else (32.0, 16.0)
        out = base.clone()
        for i in range(q):
            occluded = (~visible[i]).nonzero().flatten()
            if not len(occluded):
                continue
            start = int(occluded[torch.randint(len(occluded), (1,))])
            others = visible[:, start].clone()
            others[i] = False
            close = others.nonzero().flatten()
            close = close[(points[close, start] - points[i, start]).norm(dim=-1) < threshold]
            if not len(close):
                continue
            other = int(close[torch.randint(len(close), (1,))])
            alpha = torch.linspace(0, 1, t - start).view(-1, 1)
            out[i, start:] = (1 - alpha) * points[i, start:] + alpha * points[other, start:]
            out[i, start + 1 :] += torch.randn(t - start - 1, 2) * noise
    return (points + magnitude * (out - points)).clamp(0, 255)


class RefinerWindows(Dataset):
    """Samples are indexed by (record index, window length); see the module docstring."""

    def __init__(self, root: str, size=(TrackRefiner.height, TrackRefiner.width)):
        self.records = sorted(Path(root).glob("*.npz"))  # with <name>.clean.mp4 / <name>.degraded.mp4 next to them
        self.size = size
        self.scale = np.array([size[1] / RECORD_SIZE[1], size[0] / RECORD_SIZE[0]], np.float32)  # x, y

    def __len__(self):
        return len(self.records)

    def __getitem__(self, item):
        index, window = item
        record = dict(np.load(self.records[index]))
        variant = random.choice(["clean", "degraded"])
        length = len(record["time"])
        start = random.randrange(length - window + 1)
        span = slice(start, start + window)
        scale = torch.from_numpy(self.scale)

        # Recorded slots: queries with at most MAX_QUERY_FRAMES distinct frames before the window, none after it.
        query_t = record["queries"][:, 0].round().astype(np.int64)
        candidates = np.flatnonzero(query_t < start + window)
        recorded = np.random.permutation(candidates)[:QUERIES]
        frames_before, counts = np.unique(query_t[recorded][query_t[recorded] < start], return_counts=True)
        if len(frames_before) > MAX_QUERY_FRAMES:  # keep the most frequent frames, refill from their queries
            allowed = frames_before[np.argsort(-counts, kind="stable")[:MAX_QUERY_FRAMES]]
            eligible = candidates[(query_t[candidates] >= start) | np.isin(query_t[candidates], allowed)]
            keep = recorded[(query_t[recorded] >= start) | np.isin(query_t[recorded], allowed)]
            refill = np.random.choice(np.setdiff1d(eligible, keep), QUERIES - len(keep), replace=False)
            recorded = np.concatenate([keep, refill])
        recorded_queries = torch.from_numpy(record["queries"][recorded])
        recorded_queries = torch.cat([recorded_queries[:, :1] - start, recorded_queries[:, 1:] * scale], 1)
        recorded_tracks = torch.from_numpy(record[variant][recorded, span]) * scale

        # Synthetic slots: uniform queries inside the window on (a subset of) all ground-truth tracks of the clip.
        visible = record["all_visible"][:, span]
        times, chosen = sample_queries_uniform(visible, QUERIES)
        tracks = record["all_tracks"][chosen, span] * self.scale
        synthetic = dict(
            queries=torch.from_numpy(np.concatenate([times[:, None], tracks[np.arange(QUERIES), times]], 1)),
            targets=torch.from_numpy(tracks),
            visible=torch.from_numpy(visible[chosen]),
            track_valid=torch.from_numpy(record["all_track_valid"][chosen, span]),
        )
        synthetic["visible"] &= torch.arange(window) >= synthetic["queries"][:, :1]
        modes = random.choices(list(MODES), weights=list(MODES.values()), k=QUERIES)
        raster = scale.new_tensor([256 / self.size[1], 256 / self.size[0]])
        synthetic_tracks = synthetic["targets"].clone()
        for mode in set(modes) - {"recorded"}:
            slots = torch.tensor([m == mode for m in modes])
            perturbed = synthetic_errors(synthetic["targets"] * raster, synthetic["visible"], mode) / raster
            synthetic_tracks[slots] = perturbed[slots]

        is_recorded = torch.tensor([mode == "recorded" for mode in modes])

        def pick(recorded_value, synthetic_value):
            return torch.where(is_recorded.view(-1, *[1] * (recorded_value.ndim - 1)), recorded_value, synthetic_value)

        queries = pick(recorded_queries, synthetic["queries"].float())
        sample = dict(
            queries=queries,
            tracks=pick(recorded_tracks, synthetic_tracks),
            recorded=is_recorded,
            targets=pick(torch.from_numpy(record["targets"][recorded, span]) * scale, synthetic["targets"]),
            visible=pick(torch.from_numpy(record["visible"][recorded, span]), synthetic["visible"]),
            track_valid=pick(torch.from_numpy(record["track_valid"][recorded, span]), synthetic["track_valid"]),
        )

        # Frames: the window, then the query frames before it (padded to a fixed count).
        relative_t = queries[:, 0].round().long()
        extra = sorted(set(relative_t[relative_t < 0].tolist()))
        query_frame = relative_t.clone()
        for slot, frame in enumerate(extra):
            query_frame[relative_t == frame] = window + slot
        indices = list(range(start, start + window)) + [start + f for f in extra]
        indices += [start] * (window + MAX_QUERY_FRAMES - len(indices))
        video = load_video(self.records[index].with_suffix(f".{variant}.mp4"))[indices]
        return dict(video=torch.from_numpy(video), query_frame=query_frame, **sample)


class WindowBatches:
    """Batches of (record, window length) with one length per step, identical on all ranks (step-seeded)."""

    def __init__(self, records: int, batch_size: int, seed: int, rank: int, start: int = 0):
        self.records, self.batch_size, self.seed, self.rank, self.start = records, batch_size, seed, rank, start

    def __iter__(self):
        step = self.start
        sampler = random.Random(f"{self.seed}/{self.rank}/{self.start}")
        while True:
            window = random.Random(f"{self.seed}/window/{step}").choice(WINDOWS)
            yield [(sampler.randrange(self.records), window) for _ in range(self.batch_size)]
            step += 1


def prepare_tracks(tracks, targets, queries, recorded):
    """Cap synthetic errors at MAX_OFFSET_PX (recorded predictions stay exact); missing values -> query position."""
    finite = torch.isfinite(targets).all(-1) & torch.isfinite(tracks).all(-1)
    offsets = torch.where(finite[..., None], tracks - targets, 0)
    cap = (MAX_OFFSET_PX / offsets.norm(dim=-1).amax(2, keepdim=True).clamp_min(1e-6)).clamp(max=1)
    capped = torch.where(recorded[..., None, None], tracks, targets + offsets * cap[..., None])
    return torch.where(finite[..., None], capped, queries[..., None, 1:3]), finite


class EncodeAndRefine(nn.Module):
    """The training forward (frame encoding included, so that DDP sees all parameters in its forward)."""

    def __init__(self, refiner: TrackRefiner):
        super().__init__()
        self.refiner = refiner

    def forward(self, video, queries, tracks, query_frame):
        return self.refiner(self.refiner.encode(video), queries, tracks, query_frame)


def refiner_loss(outputs, targets, queries, visible, track_valid, finite):
    frames = torch.arange(targets.shape[2], device=targets.device)
    mask = finite & (frames >= queries[..., :1].round()) & visible & track_valid
    targets = torch.where(finite[..., None], targets, 0)
    losses = [
        (F.smooth_l1_loss(out.float(), targets, reduction="none").mean(-1) * mask).sum((1, 2))
        / mask.sum((1, 2)).clamp_min(1)
        for out in outputs
    ]
    return sum(losses).mean() / len(losses), losses[-1].mean().detach()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="output of train.build_refiner_data")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--accumulation", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--checkpoint_every", type=int, default=1000)
    p.add_argument("--resume")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed + rank)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = TrackRefiner().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        step = checkpoint["step"]
    ddp = DistributedDataParallel(EncodeAndRefine(model), device_ids=[device.index])
    data = RefinerWindows(args.data)

    def seed_worker(worker):
        random.seed(args.seed + 1000 * rank + worker + step)
        np.random.seed((args.seed + 1000 * rank + worker + step) % 2**32)
        torch.manual_seed(args.seed + 1000 * rank + worker + step)

    batches = WindowBatches(len(data), args.batch_size, args.seed, rank, start=step * args.accumulation)
    loader = iter(
        DataLoader(
            data,
            batch_sampler=batches,
            num_workers=args.workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            persistent_workers=True,
        )
    )
    log = open(out / "log.jsonl", "a") if rank == 0 else None
    while step < args.steps:
        tic = time.time()
        for group in optimizer.param_groups:
            group["lr"] = args.lr * min(1.0, step / args.warmup) if args.warmup else args.lr
        total = torch.zeros(2, device=device)
        for micro in range(args.accumulation):
            batch = {k: v.to(device, non_blocking=True) for k, v in next(loader).items()}
            tracks, finite = prepare_tracks(batch["tracks"], batch["targets"], batch["queries"], batch["recorded"])
            sync = nullcontext() if micro == args.accumulation - 1 else ddp.no_sync()
            with sync, torch.autocast("cuda", torch.bfloat16):
                outputs = ddp(batch["video"], batch["queries"], tracks, batch["query_frame"])
                loss, final = refiner_loss(
                    outputs, batch["targets"], batch["queries"], batch["visible"], batch["track_valid"], finite
                )
                (loss / args.accumulation).backward()
            total += torch.stack([loss.detach(), final]) / args.accumulation
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        dist.all_reduce(total)
        if rank == 0 and step % 10 == 0:
            record = dict(
                step=step,
                loss=total[0].item() / world,
                final_huber=total[1].item() / world,
                grad_norm=grad_norm.item(),
                lr=optimizer.param_groups[0]["lr"],
                seconds=time.time() - tic,
            )
            print(json.dumps(record), flush=True)
            log.write(json.dumps(record) + "\n")
        if rank == 0 and (step % args.checkpoint_every == 0 or step == args.steps):
            torch.save(
                dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step), out / f"step-{step:06d}.pt"
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
