# Distilling the tracker into TAPNext++ (`vimo.load("fast")`)

The student is [TAPNext++](https://github.com/google-deepmind/tapnet) (195M parameters, online, 256 x 256), fine-tuned
on real videos with pseudo-labels of the Cosmos tracker (tracker + refiner), mixed 50:50 with Kubric. Recipe as in
the paper's appendix (*Distillation into Faster Trackers*):

| | |
|---|---|
| real data | TAO, OVIS, VSPW, tiled into non-overlapping 240-frame windows (61-frame windows for videos shorter than 240 frames); every 4th update uses 480-frame windows, trained with truncated BPTT over two 240-frame chunks |
| labels | the teacher's refined positions and visibilities for 256 queries per window (no confidence filtering) |
| synthetic data | CoTracker3's Kubric MOVi-F, 61-frame clips, ground-truth tracks, 256 queries |
| batch | 32 clips per update: 16 real + 16 Kubric |
| optimization | all weights from the released TAPNext++ checkpoint, 14.8k updates, AdamW, LR 3e-5 with cosine decay to 0 (no warm-up), weight decay 1e-5, gradient clipping at 1, bf16 autocast |
| loss | TAPNext's: coordinate cross-entropy + 0.1 Huber + visibility BCE; real/Kubric clips weighted 1 + p / 1 - p over training progress p |

## Data

**Real videos** (JPEG frames). Get the frames of
[TAO](https://taodataset.org) (all splits; the paper's copy had 2,921 videos with at least 61 frames),
[OVIS](https://songbai.site/ovis/) (train, 361 videos with at least 61 frames) and
[VSPW](https://www.vspwdataset.com) (`VSPW_480p`, 1,295 videos with at least 61 frames), as for
[Track-On-R](https://github.com/gorkaydemir/track_on). `pseudo_labels.py plan` treats every directory with images
under a `--source` root as one video, whose id is the directory name (for VSPW's `<video>/origin/` layout, the parent's name).

**Benchmark overlap.** [`exclude_benchmarks.json`](exclude_benchmarks.json) lists the 40 source videos that also appear
in the evaluation benchmarks (37 OVIS videos from which ITTO's MOSE clips are taken, and 3 TAO/VSPW videos showing the
same footage as Kinetics clips); `plan` skips them by default.

**Kubric**: CoTracker3's 120-frame MOVi-F scenes in the layout of `train/data.py`
(`kubric/<scene>/frames/*.png`, `kubric/<scene>/<scene>.npy`); the paper used the 5,576 scenes of its training split.

**TAPNext++ weights**: `wget https://storage.googleapis.com/dm-tapnet/tapnextpp/tapnextpp_ckpt.pt -P weights/`
(also on [Hugging Face](https://huggingface.co/google/tapnet)).

## Commands

```bash
# 1. Plan the windows (CPU): data/student_labels/windows.json
python -m train.student.pseudo_labels plan --out data/student_labels \
    --source tao=data/tao/frames --source ovis=data/ovis/train_images --source vspw=data/vspw/VSPW_480p/data

# 2. Pseudo-label every window with the Cosmos tracker (one window per GPU at a time, ~45 s per 240-frame window on a
#    GH200; resumable: finished windows are skipped). ~140 MB per 240-frame window on disk (the paper's 5,132
#    240-frame windows alone: ~0.7 TB).
torchrun --nproc_per_node 8 -m train.student.pseudo_labels label --out data/student_labels

# 3. Fine-tune TAPNext++ (paper: 32 GPUs, one clip each; with 8 GPUs, 4 clips are accumulated per update).
#    One 240-frame clip needs ~50 GB of GPU memory with activation checkpointing.
torchrun --nproc_per_node 8 -m train.student.finetune --labels data/student_labels --kubric data/kubric \
    --init weights/tapnextpp_ckpt.pt --out runs/student
#    continue an interrupted run (same data stream):  ... --resume runs/student/step-005000.pt

# 4. Use or evaluate the student
VIMO_WEIGHTS=runs/student python -m eval.evaluate --model fast --data_root data/eval
```

`finetune.py` writes `log.jsonl`, `step-XXXXXX.pt` every 500 updates and `student_tapnextpp.safetensors` at the end
(`vimo.load("fast")` reads it from `$VIMO_WEIGHTS`).

## Files

- `pseudo_labels.py`: window plan, Track-On-R crop and hybrid queries, teacher labels.
- `data.py`: pseudo-labelled windows, Kubric clips, the 16 + 16 mixing and the long updates.
- `augment.py`: Track-On-R photometric and label-consistent geometric augmentation of real clips; Track-On2's Kubric
  augmentations.
- `finetune.py`: loss, truncated BPTT, a numerically stable training scan for TAPNext's recurrence, the training loop.

## Differences to the paper's run

- **Teacher.** The paper's pseudo-labels came from the Cosmos tracker with an earlier refiner checkpoint; this script
  uses the released `vimo.load("cosmos")` (same tracker, released refiner).
- **Window seeds** derive from each video's path below its `--source` root, so windows, crops and queries are
  reproducible, but not bit-identical to the paper's cache. The teacher's frames are decoded with OpenCV instead of PIL.
- **Kubric** is read from the original PNG frames and float32 tracks; the paper's copy stored the frames as H.264
  (CRF 18) and the tracks in bfloat16. Kubric clips have 61 consecutive frames (stride 2 needs 122 frames).
- The paper ran 14,800 updates (reported as 15k); the paper run also validated periodically, which is left out here
  (use `eval/`).
