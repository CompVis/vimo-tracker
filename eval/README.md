# Evaluation

Reproduces the tracking benchmarks of Table 1 of the paper: the challenging group (CroHD, DAVIS-C, Horse10,
ITTO-MOSE, Penn Action, TigDog) and the TAP-Vid group (DAVIS, Kinetics, RGB-Stacking, RoboTAP).

```bash
python -m eval.evaluate --model cosmos --data_root /path/to/data                     # all ten benchmarks
python -m eval.evaluate --model wan --benchmarks davis itto --data_root /path/to/data --out results
```

Run from the repository root (next to `vimo/`). The tracker is loaded with `vimo.load(model)` and called once per clip
with the clip's frames and queries, forward only. Predictions are saved per clip to
`<out>/<model>/<benchmark>/<clip>.npz`; rerunning the command skips clips that have one, so it also resumes an
interrupted run or rescores saved predictions without a GPU. Scores go to `<out>/<model>/scores.json` and are printed
in the layout of the paper.

| File | Contents |
|---|---|
| `benchmarks.py` | one loader per benchmark (frames, queries, ground truth, metric space), `score` |
| `metrics.py` | TAP-Vid metrics (delta_avg, OA, AJ), ITTO's track-wise rule, aggregation |
| `evaluate.py` | the command above |
| `prepare/` | data preparation where a release needs it (below) |

## Metrics

All metrics are in percent and follow TAP-Vid's query-first protocol: each point is queried at its first visible
frame and scored on the later frames. **delta_avg** is the fraction of visible points within 1, 2, 4, 8 and 16 px,
averaged over the thresholds, on a raster of about 256x256 px (the "metric space" of `benchmarks.py`); it ignores the
predicted visibility. **OA** is the accuracy of the predicted visibility, **AJ** the average Jaccard of TAP-Vid.
A benchmark's score is the mean over its clips, except ITTO-MOSE, which averages over tracks and scores a track
without a visible target after its query as 0 (its official evaluator). Horse10 has no occlusion labels: only
delta_avg is reported, and group averages ("Avg", the mean over the group's datasets) of OA and AJ leave it out.

## Data

`--data_root` must contain the following (only the benchmarks you evaluate are needed):

| Benchmark | Path under `data_root` | Source | Preparation |
|---|---|---|---|
| DAVIS | `tapvid_davis/tapvid_davis.pkl` | [tapvid_davis.zip](https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip) | unzip |
| DAVIS-C | `davis_c/<corruption>/<clip>.npy` | generated from DAVIS | `python -m eval.prepare.davis_c --data_root DIR` |
| Kinetics | `tapvid_kinetics/*.pkl`, `index.json` | [tapvid_kinetics.zip](https://storage.googleapis.com/dm-tapnet/tapvid_kinetics.zip) + Kinetics-700-2020 val videos | tapnet's `generate_tapvid.py`, then `python -m eval.prepare.kinetics` (see its docstring) |
| RoboTAP | `robotap/` | [robotap.zip](https://storage.googleapis.com/dm-tapnet/robotap/robotap.zip) | `python -m eval.prepare.tapvid_pickles --robotap robotap.zip --data_root DIR` |
| RGB-Stacking | `rgb_stacking/` | [tapvid_rgb_stacking.zip](https://storage.googleapis.com/dm-tapnet/tapvid_rgb_stacking.zip) | `python -m eval.prepare.tapvid_pickles --rgb_stacking tapvid_rgb_stacking.zip --data_root DIR` |
| ITTO-MOSE | `itto/mose/{frames,annotations}` | [huggingface.co/datasets/demalenk/itto](https://huggingface.co/datasets/demalenk/itto) (MOSE part) | none |
| Penn Action | `Penn_Action/{frames,labels}` | [Penn_Action.tar.gz](https://www.cis.upenn.edu/~kostas/Penn_Action.tar.gz) | untar |
| TigDog | `tigdog/behaviorDiscovery2.0/` | `behaviorDiscovery2.0.tar.gz` from [calvin-vision.net/datasets/tigdog](http://calvin-vision.net/datasets/tigdog/) | untar |
| CroHD | `crohd/HT21/train/HT21-0{1,2,3,4}/` | [HT21.zip](https://motchallenge.net/data/HT21.zip) | unzip |
| Horse10 | `horse10/labeled-data/` | `horse10.tar.xz` from [huggingface.co/datasets/mwmathis/Horse-30](https://huggingface.co/datasets/mwmathis/Horse-30) | untar |

SHA-256 of the files we used: `tapvid_davis.pkl` 8d4ed1b2..., `robotap.zip` ac09f54e..., `tapvid_rgb_stacking.zip`
ba0cec64..., `Penn_Action.tar.gz` e3e41bd9..., `behaviorDiscovery2.0.tar.gz` 202d4af3..., `HT21.zip` 69e03d66...,
`horse10.tar.xz` 562c172a.... The preparation scripts need `scipy`, `opencv-python` and `Pillow` like the loaders;
`davis_c.py` also needs `imagenet_c` and `scikit-image`.

## Protocol

Each loader's docstring in `benchmarks.py` states its choices; in short:

| Benchmark | Clips | Frames given to the tracker | Queries | Metric space |
|---|---|---|---|---|
| DAVIS, Kinetics, RoboTAP, RGB-Stacking | 30, 1,144, 265, 50 | 256x256 (PIL Lanczos), full length | first visible frame | the 256x256 frames |
| DAVIS-C | 330 (11 corruptions x 30) | 256x256 DAVIS frames, ImageNet-C severity 2 per frame | as DAVIS | as DAVIS |
| ITTO-MOSE | 44 | resized to 384x512 (PIL Lanczos), full length | frame 0 | 255 / (size - 1) |
| Penn Action | 1,068 (official test split) | native, first min(T, 150) frames | first annotated visible frame | 256 / size |
| TigDog | 175 shots | native, cut before the first label jump | first visible frame | 256 / size |
| CroHD | 4 (HT21 train) | x0.75, then 384x512 (AllTracker), best 600-frame window | frame 0 | 255 / (size - 1) |
| Horse10 | 30 | 384x512 (AllTracker), from the best start frame | frame 0 | 255 / (size - 1) |

Our trackers resize these frames once more to their input resolution (bilinear with antialiasing; 480x832 for the
paper's models), inside `vimo`.

## Reproducing Table 1

`evaluate.py` with the released weights reproduces Table 1 of the paper: VimoTracker-Cosmos and VimoTracker-Fast
exactly, VimoTracker-Wan within 0.2 points per benchmark (identical averages). Scoring the paper's own saved
predictions with this package's loaders and metrics reproduces its unrounded delta_avg, OA and AJ within 2e-4
percentage points on all ten benchmarks.
