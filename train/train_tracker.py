"""Train the video DiT tracker on PointOdyssey + Kubric with windowed rollouts (DDP).

Paper recipe (global batch = GPUs x --batch_size x --accumulation):

    # stage 1: 256 x 448, 20k steps, LR 1e-5 (300 warm-up steps), global batch 64
    torchrun --nproc_per_node 8 -m train.train_tracker --backbone cosmos --init weights/base_cosmos.safetensors \
        --height 256 --width 448 --steps 20000 --lr 1e-5 --accumulation 8 --out runs/cosmos
    # stage 2: 480 x 832, 20k more steps, LR 5e-6 with cosine decay, global batch 128, optimizer state carried over
    torchrun --nproc_per_node 8 -m train.train_tracker --backbone cosmos --resume runs/cosmos/step-020000.pt \
        --height 480 --width 832 --steps 40000 --lr 5e-6 --schedule cosine --accumulation 16 \
        --gradient_checkpointing --out runs/cosmos

One training *group* is a 141-frame clip, trained window by window (frames 0-60, 40-100, 80-140; every window is a
separate optimizer step), followed by an independent 61-frame clip. Windows after the first receive the model's own
(detached, randomly corrupted) predictions of the overlap frames as history; their queries lie in the first window, so
they are identified by the appearance anchor only. Data and models live on every GPU (DDP, no sharding): the 2B Cosmos
model needs 80 GB GPUs.
"""

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from vimo.model import VideoTracker
from train.data import RolloutGroups
from train.history import HistoryCorruption

WINDOW, STRIDE, WINDOWS = 61, 40, 3
VISIBILITY_WEIGHT = 0.05


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", choices=["cosmos", "wan"], required=True)
    p.add_argument("--init", help="initial weights (.safetensors from train.convert_base_weights or a release model)")
    p.add_argument("--resume", help="training checkpoint (.pt): weights, optimizer state and step")
    p.add_argument("--pointodyssey", default="data/pointodyssey_clips")
    p.add_argument("--kubric", default="data/kubric")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--steps", type=int, required=True, help="final step (one step = one window update)")
    p.add_argument("--lr", type=float, required=True)
    p.add_argument(
        "--schedule",
        choices=["constant", "cosine"],
        default="constant",
        help="constant (with warm-up) or cosine decay from the start step to 0 at --steps",
    )
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=1, help="clips per GPU and micro-batch")
    p.add_argument("--accumulation", type=int, default=1, help="micro-batches per step")
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--checkpoint_every", type=int, default=1000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    return p.parse_args()


def learning_rate(args, step, start_step):
    if args.schedule == "cosine":
        progress = (step - start_step) / max(1, args.steps - start_step)
        return args.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return args.lr * min(1.0, step / args.warmup) if args.warmup else args.lr


def window_loss(est, logits, queries, targets, visible, track_valid, visibility_valid, model):
    """L1 on query-relative normalized positions + 0.05 x visibility BCE, on frames after the query frame (all frames
    for queries before the window), averaged per clip."""
    query = model.normalize(queries[..., 1:3])[:, :, None]
    target = model.normalize(targets).nan_to_num(0.0).clamp(-model.coordinate_limit, model.coordinate_limit) - query
    t = queries[..., 0]
    after = (torch.arange(est.shape[2], device=est.device) > t.round().clamp_min(0)[..., None]) | (t < 0)[..., None]
    mask = after & track_valid
    l1 = ((est - target).abs().mean(-1) * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)
    mask = after & visibility_valid
    bce = F.binary_cross_entropy_with_logits(logits.float(), visible.float(), reduction="none")
    bce = (bce * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)
    return l1.mean() + VISIBILITY_WEIGHT * bce.mean(), l1.mean().detach(), bce.mean().detach()


def corrupt_history(model, corruption, positions, probabilities, queries, step, rank):
    """Corrupt the history on the 256 raster (as in the paper); unchanged positions stay bit-identical."""
    query = model.normalize(queries[..., 1:3])[:, :, None]
    canonical = (positions + query + 1) * 128
    corrupted, probabilities, blank = corruption(canonical, probabilities, step, rank)
    changed = (corrupted != canonical).any(-1, keepdim=True)
    positions = torch.where(changed, corrupted / 128 - 1 - query, positions)
    return positions, probabilities, blank


def main():
    args = parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed + rank)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with torch.device(device):
        model = VideoTracker(args.backbone, height=args.height, width=args.width)
    if args.backbone == "cosmos":  # the Cosmos tracker's VAE runs in bf16
        for p in model.vae.parameters():
            p.data = p.data.bfloat16()
    model.dit.gradient_checkpointing = args.gradient_checkpointing
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    step = 0
    if args.init:
        missing, unexpected = model.load_state_dict(load_file(args.init, device=str(device)), strict=False)
        assert not unexpected, unexpected
        if rank == 0:
            print(f"initialized from {args.init}; newly initialized: {sorted({k.split('.')[0] for k in missing})}")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        step = checkpoint["step"]
        assert step % (WINDOWS + 1) == 0, "Resume at the end of a training group."
    start_step = step
    ddp = DistributedDataParallel(model, device_ids=[device.index])
    corruption = HistoryCorruption()

    def seed_worker(worker):
        seed = args.seed + 1000 * rank + worker + step
        random.seed(seed)
        np.random.seed(seed % 2**32)

    data = RolloutGroups(args.pointodyssey, args.kubric, args.height, args.width)
    loader = iter(
        DataLoader(
            data,
            batch_size=args.batch_size,
            num_workers=args.workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            persistent_workers=True,
        )
    )
    log = open(out / "log.jsonl", "a") if rank == 0 else None

    while step < args.steps:
        # One group: WINDOWS chained updates on 141-frame clips + one update on 61-frame clips; each update averages
        # `accumulation` micro-batches.
        groups = [next(loader) for _ in range(args.accumulation)]
        state = [None] * args.accumulation  # per micro-batch: (anchors, history)
        for phase in range(WINDOWS + 1):
            tic = time.time()
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(args, step, start_step)
            totals = torch.zeros(3, device=device)
            for m, (chained, standalone) in enumerate(groups):
                clip = chained if phase < WINDOWS else standalone
                start = phase * STRIDE if phase < WINDOWS else 0
                frames = slice(start, start + WINDOW)
                batch = {k: v.to(device, non_blocking=True) for k, v in clip.items()}
                video = batch["video"][:, frames].float() / 127.5 - 1
                queries = batch["queries"]
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    latents = model.encode(video)
                    if phase in (0, WINDOWS):  # anchors from the query frames (all queries lie in the first window)
                        state[m] = (model.query_anchors(video, queries), None)
                anchors, history = state[m]
                if phase in range(1, WINDOWS):
                    queries = queries.clone()
                    queries[..., 0] = -1  # the query frame precedes the window
                    positions, probabilities = history
                    positions, probabilities, blank = corrupt_history(
                        model, corruption, positions, probabilities, queries, step, rank
                    )
                    available = ~blank[..., None].expand(-1, -1, WINDOW - STRIDE)
                    history = (positions, probabilities, available)
                with torch.autocast("cuda", torch.bfloat16), ddp.no_sync() if m < len(groups) - 1 else nullcontext():
                    est, logits = ddp(latents, queries, anchors, history)
                    loss, l1, bce = window_loss(
                        est,
                        logits,
                        queries,
                        batch["targets"][:, :, frames],
                        batch["visible"][:, :, frames],
                        batch["track_valid"][:, :, frames],
                        batch["visibility_valid"][:, :, frames],
                        model,
                    )
                    (loss / len(groups)).backward()
                totals += torch.stack([loss.detach(), l1, bce]) / len(groups)
                if phase < WINDOWS - 1:  # predictions of the overlap frames become the next window's history
                    final = model.finalize(est.detach().float(), queries)
                    state[m] = (anchors, (final[:, :, STRIDE:], logits.detach()[:, :, STRIDE:].sigmoid()))
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            dist.all_reduce(totals)
            if rank == 0 and step % 10 == 0:
                record = dict(
                    step=step,
                    phase=phase,
                    loss=totals[0].item() / world,
                    track_l1=totals[1].item() / world,
                    visibility_bce=totals[2].item() / world,
                    grad_norm=grad_norm.item(),
                    lr=optimizer.param_groups[0]["lr"],
                    seconds=time.time() - tic,
                )
                print(json.dumps(record), flush=True)
                log.write(json.dumps(record) + "\n")
            if rank == 0 and (step % args.checkpoint_every == 0 or step == args.steps):
                torch.save(
                    dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step),
                    out / f"step-{step:06d}.pt",
                )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
