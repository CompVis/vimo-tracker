"""Fine-tune TAPNext++ on pseudo-labelled real videos mixed with Kubric (DDP): the distilled "fast" student.

    torchrun --nproc_per_node 8 -m train.student.finetune --labels data/student_labels --kubric data/kubric \
        --init weights/tapnextpp_ckpt.pt --out runs/student

Paper recipe (the defaults): all weights from the released TAPNext++ checkpoint, 14,800 updates, AdamW with LR 3e-5
decayed to 0 by a cosine schedule (no warm-up), weight decay 1e-5, gradient clipping at norm 1, global batch 32 =
16 pseudo-labelled real clips + 16 Kubric clips, 256 queries each, one clip per GPU and micro-batch (the paper used 32
GPUs; with fewer, gradients are accumulated). Real clips have 240 frames; every 4th update uses 480-frame clips,
trained with truncated backpropagation through time over two 240-frame chunks (the recurrent state is carried, but
detached). bf16 autocast and activation checkpointing; one 240-frame clip needs ~50 GB of GPU memory.

Loss per clip (TAPNext's own objective, on frames after the query frame): cross-entropy of the 256-bin x/y coordinate
classifiers + 0.1 x Huber loss of the soft-argmax position (both on visible points) + visibility BCE (all points).
Real and Kubric clips are weighted 1 + p and 1 - p, where p goes from 0 to 1 over training.

Writes <out>/log.jsonl, <out>/step-XXXXXX.pt (weights, optimizer, step; resume with --resume) and, at the end,
<out>/student_tapnextpp.safetensors, which ``VIMO_WEIGHTS=<out> vimo.load("fast")`` loads.
"""

import argparse
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from vimo.tapnext import TAPNext, tapnext_lru_modules

from .augment import GeometricConfig
from .data import BalancedSampler, KubricClips, MixedData, RealWindows

LOSS_NAMES = ("coordinate_ce", "coordinate_huber", "visibility_bce")
SIZE = 256  # TAPNext's input resolution and coordinate raster


# --- training scan ---------------------------------------------------------------------------------------------------
# In training mode TAPNext runs its linear recurrences h[t] = a[t] h[t-1] + x[t] with the parallel scan of
# vimo/tapnext/pscan.py, whose backward pass divides by the decays a (guarded at |a| < 1e-5), which makes gradients
# inexact when decays are close to zero. The scan below is division-free (Hillis-Steele) with the exact adjoint (the
# reverse recurrence). Inference (eval mode, frame by frame) is unchanged.


def _affine_scan(a, x):
    """Inclusive scan of h[t] = a[t] h[t-1] + x[t] along dim 1, with h[-1] = 0."""
    a, x = a.clone(), x.clone()
    stride = 1
    while stride < x.shape[1]:
        tail_x = x[:, stride:] + a[:, stride:] * x[:, :-stride]  # evaluate both before writing the overlapping slices
        tail_a = a[:, stride:] * a[:, :-stride]
        x[:, stride:], a[:, stride:] = tail_x, tail_a
        stride *= 2
    return x


class StableScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, x, h0):
        initial = x.clone()
        initial[:, 0] += a[:, 0] * h0
        y = _affine_scan(a, initial)
        ctx.save_for_backward(a, y, h0)
        return y

    @staticmethod
    def backward(ctx, dy):
        a, y, h0 = ctx.saved_tensors
        reverse_a = torch.cat([torch.zeros_like(a[:, :1]), a[:, 1:].flip(1)], 1)
        adjoint = _affine_scan(reverse_a, dy.flip(1)).flip(1)
        previous = torch.cat([h0[:, None], y[:, :-1]], 1)
        return adjoint * previous, adjoint, adjoint[:, 0] * a[:, 0]


def install_training_scan():
    """Replace TAPNext's multi-frame training scan by StableScan (accumulating in fp32, as the official scan)."""
    official = tapnext_lru_modules.rnn_scan
    if getattr(official, "stable_training_scan", False):
        return

    def scan(x, a, h0, acc_dtype=torch.float32, use_linear_scan=True):
        if use_linear_scan or x.shape[1] == 1:
            return official(x, a, h0, acc_dtype, use_linear_scan)
        h0 = torch.zeros_like(x[:, 0], dtype=acc_dtype) if h0 is None else h0.to(acc_dtype)
        y = StableScan.apply(a.to(acc_dtype), x.to(acc_dtype), h0)
        return y.to(x.dtype), y[:, -1]

    scan.stable_training_scan = True
    tapnext_lru_modules.rnn_scan = scan


# --- model and objective ---------------------------------------------------------------------------------------------


def load_student(init: str | None, checkpointing: bool = True) -> TAPNext:
    """TAPNext at 256 x 256 from the official TAPNext++ torch checkpoint (tapnextpp_ckpt.pt, a Lightning state dict
    whose keys carry a "model." / "tapnext." prefix) or from a .safetensors student."""
    model = TAPNext(image_size=(SIZE, SIZE), use_checkpointing=checkpointing)
    if init:
        if init.endswith(".safetensors"):
            state = load_file(init)
        else:
            state = torch.load(init, map_location="cpu", weights_only=False)
            state = state.get("state_dict", state)
        state = {k.removeprefix("tapnext.").removeprefix("model."): v for k, v in state.items() if torch.is_tensor(v)}
        model.load_state_dict(state, strict=True)
    return model


def preprocess(video, queries):
    """video [B, T, 3, H, W] in [0, 255], queries [B, N, 3] (t, x, y) -> TAPNext frames [B, T, 256, 256, 3] in [-1, 1]
    (antialiased bilinear, as vimo.student.FastTracker), queries (t, y, x) in model pixels, and the (x, y) scale."""
    b, t, _, height, width = video.shape
    rgb = F.interpolate(video.float().flatten(0, 1), (SIZE, SIZE), mode="bilinear", align_corners=False, antialias=True)
    rgb = rgb.reshape(b, t, 3, SIZE, SIZE).permute(0, 1, 3, 4, 2) / 127.5 - 1
    scale = queries.new_tensor([SIZE / width, SIZE / height])
    return rgb, torch.cat([queries[..., :1], (queries[..., 1:] * scale).flip(-1)], -1), scale


def _masked_mean(value, mask):
    mask = mask.to(value.dtype)
    dims = tuple(range(1, value.ndim))
    return (value * mask).sum(dims) / mask.sum(dims).clamp_min(1)


def tapnext_loss(
    pred_yx,
    logits_yx,
    visibility_logits,
    target_yx,
    visible,
    query_times,
    synthetic,
    progress,
    real_visibility_weight=1.0,
):
    """Per-clip loss on frames after the query frame, averaged over the batch. Positions are (y, x) in model pixels.
    Returns (loss, the three loss terms averaged over the batch)."""
    target = target_yx.float()
    post_query = torch.arange(target.shape[1], device=target.device)[None, :, None] > query_times[:, None]
    coordinate_mask = visible.bool() & post_query
    labels = (target - 0.5).clamp(0, SIZE - 1).round().long()  # the coordinate bins are centred at k + 0.5
    logits = logits_yx.float().reshape(*labels.shape, SIZE)
    ce = F.cross_entropy(logits.flatten(0, -2), labels.flatten(), reduction="none").reshape_as(labels).sum(-1)
    error = (pred_yx.float() - target.clamp(0, SIZE - 1)).clamp(-1e8, 1e8)
    square = error.square().sum(-1)
    distance = (square + 1e-12).sqrt()
    huber = torch.where(distance < 1.0, square / 2, distance - 0.5)
    bce = F.binary_cross_entropy_with_logits(visibility_logits.float().squeeze(-1), visible.float(), reduction="none")
    parts = torch.stack(
        [_masked_mean(ce, coordinate_mask), _masked_mean(huber, coordinate_mask), _masked_mean(bce, post_query)], -1
    )
    visibility_weight = torch.where(synthetic.bool(), 1.0, real_visibility_weight)
    per_clip = parts[:, 0] + 0.1 * parts[:, 1] + visibility_weight * parts[:, 2]
    domain_weight = torch.where(synthetic.bool(), 1.0 - progress, 1.0 + progress)
    return (per_clip * domain_weight).mean(), parts.detach().mean(0)


class Objective(nn.Module):
    """TAPNext + loss, the module wrapped by DDP. ``student`` holds the TAPNext weights."""

    def __init__(self, student: TAPNext, real_visibility_weight: float = 1.0):
        super().__init__()
        self.student, self.real_visibility_weight = student, real_visibility_weight

    def forward(self, video, queries, tracks, visible, synthetic, progress, state=None, offset=0, return_state=False):
        """Loss of a clip, or of the chunk [offset, offset + t) of a clip for truncated BPTT: video, tracks and visible
        hold the chunk's frames, queries keep clip times (TAPNext shifts them by state.step), ``state`` is the
        recurrent state after the previous chunk. With return_state, the state after this chunk comes back detached."""
        rgb, model_queries, scale = preprocess(video, queries)
        pred, logits, visibility_logits, new_state = self.student(
            rgb, model_queries if state is None else None, state=state
        )
        assert state is None or state.step == offset
        loss, parts = tapnext_loss(
            pred,
            logits,
            visibility_logits,
            (tracks * scale).flip(-1),
            visible,
            queries[..., 0] - offset,
            synthetic,
            progress,
            self.real_visibility_weight,
        )
        if not return_state:
            return loss, parts
        # Clone, not only detach: the caches are views of each layer's activations over the whole chunk, which would
        # otherwise stay alive during the next chunk.
        new_state.query_points = new_state.query_points.detach()
        new_state.hidden_state = [type(c)(*(x.detach().clone() for x in c)) for c in new_state.hidden_state]
        return loss, parts, new_state


def chunk_bounds(length: int, chunk: int) -> list[int]:
    """Chunk boundaries of a clip for truncated BPTT, e.g. 480 frames, chunk 240 -> [0, 240, 480]."""
    return list(range(0, length, chunk)) + [length] if chunk and length > chunk else [0, length]


# --- training --------------------------------------------------------------------------------------------------------


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--labels", required=True, help="pseudo-label cache of train/student/pseudo_labels.py")
    p.add_argument("--kubric", default="data/kubric")
    p.add_argument("--init", help="TAPNext++ weights (tapnextpp_ckpt.pt); not needed with --resume")
    p.add_argument("--resume", help="training checkpoint (.pt) to continue from")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=14800)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--clip_grad", type=float, default=1.0)
    p.add_argument("--global_batch", type=int, default=32, help="half real, half Kubric; one clip per micro-batch")
    p.add_argument("--long_every", type=int, default=4, help="every n-th update uses the long windows (0: never)")
    p.add_argument("--bptt_chunk", type=int, default=240, help="frames per truncated-BPTT chunk (0: whole clips)")
    p.add_argument("--real_visibility_weight", type=float, default=1.0)
    p.add_argument("--no_geometric_aug", action="store_true")
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--no_activation_checkpointing", action="store_true")
    p.add_argument("--checkpoint_every", type=int, default=500)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=1234)
    return p.parse_args(argv)


def build_data(args):
    geometry = None if args.no_geometric_aug else GeometricConfig()
    real = RealWindows(args.labels, lengths=(240, 61), geometry=geometry)
    long = RealWindows(args.labels, lengths=(480,), geometry=geometry) if args.long_every else None
    return MixedData(real, KubricClips(args.kubric), long, args.long_every, args.global_batch // 2, args.seed)


def main(argv=None, build_model=load_student, build_dataset=build_data):
    args = parse_args(argv)
    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    torch.manual_seed(args.seed + rank)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    assert args.global_batch % world == 0, "--global_batch must be divisible by the number of GPUs"
    assert args.init or args.resume, "Pass --init (TAPNext++ weights) or --resume."
    accumulation = args.global_batch // world

    install_training_scan()
    model = (
        Objective(
            build_model(None if args.resume else args.init, not args.no_activation_checkpointing),
            args.real_visibility_weight,
        )
        .to(device)
        .train()
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.student.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        step = checkpoint["step"]
    # Unused-parameter search as in the paper run; buffers (TAPNext's query position table) are constant.
    ddp = DistributedDataParallel(
        model, device_ids=[device.index] if cuda else None, find_unused_parameters=True, broadcast_buffers=False
    )
    # The sampler depends only on the update index, so a resumed run continues the same data stream.
    sampler = BalancedSampler(step, args.steps, rank, world, args.global_batch, args.seed)
    loader = iter(
        DataLoader(
            build_dataset(args),
            batch_size=1,
            sampler=sampler,
            num_workers=args.workers,
            pin_memory=cuda,
            persistent_workers=args.workers > 0,
            prefetch_factor=1 if args.workers else None,
        )
    )
    autocast = torch.autocast(device.type, torch.bfloat16, enabled=args.precision == "bf16")
    log = open(out / "log.jsonl", "a") if rank == 0 else None

    def save(step):
        if rank == 0:
            torch.save(
                dict(model=model.student.state_dict(), optimizer=optimizer.state_dict(), step=step),
                out / f"step-{step:06d}.pt",
            )

    while step < args.steps:
        tic = time.time()
        for group in optimizer.param_groups:  # cosine from args.lr at update 0 towards 0 at args.steps
            group["lr"] = args.lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        progress = step / max(args.steps - 1, 1)  # domain weights: real 1 + progress, Kubric 1 - progress
        totals = torch.zeros(1 + len(LOSS_NAMES), device=device)
        counts = torch.zeros(2, device=device)  # real, Kubric samples
        for micro in range(accumulation):
            batch = next(loader)
            keys = ("video", "queries", "tracks", "visible", "synthetic")
            video, queries, tracks, visible, synthetic = (batch[k].to(device, non_blocking=True) for k in keys)
            counts[synthetic.long()] += 1
            bounds = chunk_bounds(video.shape[1], args.bptt_chunk)
            pieces, state = len(bounds) - 1, None
            for piece, (begin, end) in enumerate(zip(bounds[:-1], bounds[1:])):
                last = micro == accumulation - 1 and piece == pieces - 1  # gradients are all-reduced once per update
                with ddp.no_sync() if not last else nullcontext():
                    with autocast:
                        if pieces == 1:
                            loss, parts = ddp(video, queries, tracks, visible, synthetic, progress)
                        else:  # each chunk's loss is backpropagated before the next chunk runs
                            loss, parts, state = ddp(
                                video[:, begin:end],
                                queries,
                                tracks[:, begin:end],
                                visible[:, begin:end],
                                synthetic,
                                progress,
                                state=state,
                                offset=begin,
                                return_state=True,
                            )
                    assert torch.isfinite(loss) and torch.isfinite(parts).all(), (rank, step, piece, parts)
                    (loss / (accumulation * pieces)).backward()
                totals += torch.cat([loss.detach()[None], parts]) / (accumulation * pieces)
            del batch, video, state
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
        assert torch.isfinite(grad_norm), f"non-finite gradients at update {step}"
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        dist.all_reduce(totals)
        dist.all_reduce(counts)
        assert counts[0] == counts[1] == args.global_batch // 2, counts
        if rank == 0 and (step % args.log_every == 0 or step == args.steps):
            record = dict(
                step=step,
                loss=totals[0].item() / world,
                grad_norm=grad_norm.item(),
                lr=optimizer.param_groups[0]["lr"],
                seconds=round(time.time() - tic, 2),
                **{name: value.item() / world for name, value in zip(LOSS_NAMES, totals[1:])},
            )
            print(json.dumps(record), flush=True)
            log.write(json.dumps(record) + "\n")
            log.flush()
        if step % args.checkpoint_every == 0 or step == args.steps:
            save(step)
    if rank == 0:
        state = {k: v.float().contiguous() for k, v in model.student.state_dict().items()}
        save_file(state, str(out / "student_tapnextpp.safetensors"), metadata=dict(step=str(step)))
        print(f"wrote {out / 'student_tapnextpp.safetensors'}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
