# Robust, Then Precise: Making Video Models Great Point Trackers

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://compvis.github.io/vimo-tracker)
[![arXiv](https://img.shields.io/badge/arXiv-2612.13468-b31b1b)](https://arxiv.org/abs/2612.13468)
[![Weights](https://img.shields.io/badge/HuggingFace-Weights-orange)](https://huggingface.co/CompVis/vimo-tracker)

<div align="center">
  <a href="https://koljabauer.com" target="_blank">Kolja Bauer</a><sup>1,2</sup> ·
  <a href="https://ommer-lab.com" target="_blank">Björn Ommer</a><sup>1,2</sup>
</div>
<p align="center">
  <b><sup>1</sup>CompVis @ LMU Munich, <sup>2</sup>MCML</b>
</p>

<p align="center">
  <img src="assets/teaser_dense.jpg" alt="VimoTracker teaser figure" width="90%">
</p>

VimoTracker (**Vi**deo-**Mo**del Tracker) turns pretrained video diffusion models into point trackers. Instead of using
the video model as a feature extractor, we let it predict point tracks directly, which exposes its motion understanding
and gives robust localization through occlusion, articulation and deformation. A lightweight local refiner then makes
the tracks pixel-precise.

## ✨ Highlights

- **+7.6 PCK** over the best prior tracker on six challenging real-world benchmarks (65.1 vs. 57.5 δavg) and
  **+2.1 PCK** on TAP-Vid (82.9 vs. 80.8), trained only on synthetic videos.
- **Largest gains on hard motion:** +17.0 PCK on Horse10 (legs through gait cycles), +12.9 on CroHD (crowded scenes)
  and +7.4 on TigDog.
- **Works across video models:** with either backbone, Cosmos-Predict2.5-2B or Wan2.1-1.3B, VimoTracker outperforms
  every prior tracker on both benchmark groups.
- **Fast, too:** VimoTracker-Fast, a 195M-parameter student with over 10x fewer parameters, runs at about 80 fps on a
  single RTX 4090 and still outperforms every prior tracker (59.6 / 81.8 δavg).

## 🚀 Usage

### 🔥 Torch Hub

The simplest way to use VimoTracker is via `torch.hub`. The weights are downloaded automatically from
[`CompVis/vimo-tracker`](https://huggingface.co/CompVis/vimo-tracker).

```python
import imageio.v3 as iio
import torch

video = torch.from_numpy(iio.imread("video.mp4", plugin="pyav"))  # [T, H, W, 3] uint8, any resolution and length
tracker = torch.hub.load("CompVis/vimo-tracker", "cosmos", trust_repo=True)  # "cosmos", "wan" or "fast"

H, W = video.shape[1:3]
N = 32
queries = torch.stack([torch.zeros(N), torch.rand(N) * W, torch.rand(N) * H], 1)  # [N, 3] rows (t, x, y), here t = 0

tracks, visible = tracker(video, queries)  # tracks [T, N, 2] (x, y) in pixels, visible [T, N] bool
```

Each query is a point (x, y) in pixels in frame t, tracked forward from there (queries at a later frame are not
visible before it; `backward=True` also tracks them backwards).
Besides PyTorch, this needs `pip install einops safetensors huggingface_hub imageio av`.

### 🛠️ Manual Setup

To run the demo, the evaluation or the training, clone the repository and install it:

```bash
git clone https://github.com/CompVis/vimo-tracker.git
cd vimo-tracker
pip install -e ".[demo]"
```

```python
import vimo

tracker = vimo.load("cosmos")  # the same tracker as with torch.hub
tracks, visible = tracker(video, queries)
```

### 🎬 Demo

Track 32 random points from the first frame and write a visualization with the tracks drawn on the video:

```bash
python -m scripts.demo --video input.mp4 --out tracks.mp4
```

## 📦 Models

| Name | Model | Challenging δavg | TAP-Vid δavg | Notes |
|---|---|---|---|---|
| `cosmos` | VimoTracker-Cosmos: Cosmos-Predict2.5-2B tracker + refiner | **65.1** | **82.9** | most accurate |
| `wan` | VimoTracker-Wan: Wan2.1-T2V-1.3B tracker + refiner | 63.7 | 81.5 | |
| `fast` | VimoTracker-Fast: TAPNext++ (195M) distilled from `cosmos` | 59.6 | 81.8 | online, ~80 fps on an RTX 4090 with `compile=True` |

Challenging = CroHD, DAVIS-C, Horse10, ITTO, Penn Action, TigDog; TAP-Vid = DAVIS, Kinetics, RGB-Stacking, RoboTAP
(see the paper for all numbers).

- `cosmos` and `wan` need a GPU with bf16 support and run on 24 GB cards: peak GPU memory is about 13 GB for `cosmos`
  and 15 GB for `wan` (64 queries) and almost independent of the video's length and resolution (+0.4 GB from 120 to
  960 frames at 1080p). The video stays in CPU memory; only the current window is moved to the GPU.
- They run at 480 x 832 (frames are resized, ignoring the aspect ratio) on overlapping windows of 61 frames (stride 40),
  so any video length works. Queries are processed in chunks of 32 (`chunk=`); the queries of one chunk attend to each
  other.
- Points are tracked forward from their query frame. `backward=True` also tracks queries after the first frame
  backwards, with a second pass on the reversed video. `refine=False` returns the tracks of the video model without
  the refiner.
- `fast` processes one frame at a time at 256 x 256, in float16. `compile=True` (in `torch.hub.load` or `vimo.load`)
  compiles its blocks with `torch.compile`, which about doubles its throughput; the first frames are slower while it
  compiles.

## 📊 Evaluation

[`eval/`](eval/) reproduces Table 1 of the paper. Data preparation instructions are in [`eval/README.md`](eval/README.md).

```bash
python -m eval.evaluate --model cosmos --benchmarks davis kinetics rgb_stacking robotap --data_root data/eval
```

## 🔧 Training

All models are trained on PointOdyssey and Kubric (CoTracker3's 120-frame MOVi-F); data preparation is described in
[`train/README.md`](train/README.md).

1. **Video-model tracker** ([`train/train_tracker.py`](train/train_tracker.py)): fine-tune all DiT weights of the
   pretrained video model ([`train/convert_base_weights.py`](train/convert_base_weights.py)), 20k steps at 256 x 448,
   then 20k steps at 480 x 832, with windowed rollouts.
2. **Refiner**: record the tracker's own errors on clean and degraded training clips
   ([`train/build_refiner_data.py`](train/build_refiner_data.py)), then train the refiner on them and on synthetic
   errors ([`train/train_refiner.py`](train/train_refiner.py)).
3. **Distilled student** ([`train/student/`](train/student/)): pseudo-label real videos with the tracker and fine-tune
   TAPNext++.

## 🗂️ Repository Layout

```text
vimo/
  dit.py          # minimal video DiT shared by Cosmos-Predict2.5 and Wan2.1
  vae.py          # Wan2.1 VAE encoder
  model.py        # the video-model tracker: track/anchor tokens, windowed inference
  refiner.py      # the local refiner
  tracker.py      # user-facing wrapper: resizing, query grids, refinement, optional backward tracking
  student.py      # VimoTracker-Fast (TAPNext code vendored in vimo/tapnext/)
  hub.py          # weight loading
  utils.py        # video I/O and visualization

scripts/demo.py   # command-line demo
eval/             # benchmark data loaders, metrics, evaluation script
train/            # training code for all models
hubconf.py        # Torch Hub entry points
```

## ⚖️ License

The code is released under the [Apache License 2.0](LICENSE).

The model weights on [Hugging Face](https://huggingface.co/CompVis/vimo-tracker) are released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). They derive from Cosmos-Predict2.5-2B (NVIDIA Open Model
License; Built on NVIDIA Cosmos), Wan2.1 (Apache 2.0) and TAPNext++ (Apache 2.0); see the NOTICE file there.

## 🎓 Citation

If you find this code or model useful, please cite:

```bibtex
@article{bauer2026robust,
  title   = {Robust, Then Precise: Making Video Models Great Point Trackers},
  author  = {Bauer, Kolja and Ommer, Bj{\"o}rn},
  journal = {arXiv preprint arXiv:2612.13468},
  year    = {2026}
}
```
