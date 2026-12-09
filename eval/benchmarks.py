"""Benchmark loaders of the paper's Table 1, each yielding exactly the clips, frames and queries our models were run on.

Every loader yields samples of one format:

    name            clip name (unique within the benchmark)
    frames          uint8 [T, H, W, 3]: the frames given to the tracker (it resizes them to its own resolution)
    queries         float32 [N, 3] rows (t, x, y): query frame and position in pixels of ``frames``
    target_tracks   float64 [N, T, 2] (x, y) ground truth in the benchmark's metric space
    target_visible  bool [N, T] ground-truth visibility
    annotated       bool [N, T] or None: frames with a label (Penn Action); None = every frame
    metric_scale    float64 [2] (sx, sy): metric coordinates = pixels of ``frames`` * metric_scale

The metric space is a raster of about 256 x 256 pixels in which the PCK thresholds 1, 2, 4, 8, 16 apply:
256 / size for the TAP-Vid datasets, Penn Action and TigDog; 255 / (size - 1) for ITTO-MOSE, CroHD and Horse10 (the
convention of their official evaluators). ``score`` maps predictions into it and computes the metrics.

All queries are each point's first visible frame (TAP-Vid "first" mode); only later frames are scored, so trackers are
run forward only. Paths below are relative to ``data_root``; README.md lists the sources and preparation steps.
"""

import csv
import io
import json
import pickle
import warnings
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.io import loadmat

from . import metrics

CHALLENGING = ["crohd", "davis_c", "horse10", "itto", "penn", "tigdog"]
TAPVID = ["davis", "kinetics", "rgb_stacking", "robotap"]
NAMES = {
    "crohd": "CroHD",
    "davis_c": "DAVIS-C",
    "horse10": "Horse10",
    "itto": "ITTO",
    "penn": "Penn",
    "tigdog": "TigDog",
    "davis": "DAVIS",
    "kinetics": "Kinetics",
    "rgb_stacking": "RGB-S",
    "robotap": "RoboTAP",
}
CLIPS = {
    "crohd": 4,
    "davis_c": 330,
    "horse10": 30,
    "itto": 44,
    "penn": 1068,
    "tigdog": 175,
    "davis": 30,
    "kinetics": 1144,
    "rgb_stacking": 50,
    "robotap": 265,
}
TRACK_MACRO = {"itto"}  # ITTO-MOSE averages over tracks (official); every other benchmark over videos
NO_OCCLUSION_LABELS = {"horse10"}  # only delta_avg is reported
# ImageNet-C corruptions of DAVIS-C, in the order that seeds them (prepare/davis_c.py).
CORRUPTIONS = [
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
]
WORKERS = 16  # threads for frame decoding and resizing (PIL and OpenCV release the GIL)


# ----------------------------------------------------------------------------- helpers


def parallel_frames(function, items) -> np.ndarray:
    """np.stack([function(item) for item in items]), computed in threads."""
    with ThreadPoolExecutor(WORKERS) as pool:
        return np.stack(list(pool.map(function, items)))


def read_rgb(path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def lanczos(frame: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """PIL Lanczos resize of a uint8 RGB frame (= mediapy.resize_image, which the TAP-Vid tooling uses)."""
    return np.asarray(Image.fromarray(frame).resize(hw[::-1], Image.LANCZOS))


class NumpyUnpickler(pickle.Unpickler):
    """Unpickler that only admits numpy arrays (and mediapy's ndarray subclass), so a downloaded pickle runs no code."""

    ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("mediapy", "_VideoArray"),
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refusing {module}.{name}")
        return np.ndarray if module == "mediapy" else super().find_class(module, name)


def load_pickle(path: Path):
    with open(path, "rb") as handle:
        return NumpyUnpickler(handle).load()


def _sample(name, frames, queries_txy, target_xy, visible, metric_scale, annotated=None) -> dict:
    """Assemble a sample; target_xy [N, T, 2] in pixels of ``frames``."""
    metric_scale = np.asarray(metric_scale, np.float64)
    return dict(
        name=name,
        frames=frames,
        queries=np.asarray(queries_txy, np.float32),
        target_tracks=np.asarray(target_xy, np.float64) * metric_scale,
        target_visible=np.asarray(visible, bool),
        annotated=annotated,
        metric_scale=metric_scale,
    )


def _first_visible_queries(xy: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """[N, 3] (t, x, y) at each point's first visible frame; xy [N, T, 2], visible [N, T]."""
    t = visible.argmax(1)
    return np.concatenate([t[:, None], xy[np.arange(len(t)), t]], 1)


# ----------------------------------------------------------------------------- TAP-Vid


def _tapvid_sample(name: str, frames: np.ndarray, points: np.ndarray, occluded: np.ndarray) -> dict:
    """TAP-Vid protocol (DAVIS, DAVIS-C, Kinetics, RoboTAP, RGB-Stacking): frames resized to 256x256 with PIL Lanczos
    (a no-op for frames that are 256x256 already), points never visible dropped, every point queried at its first
    visible frame. points [N, T, 2] normalised (x, y) in [0, 1]; occluded [N, T]. Metric space = the 256x256 frames."""
    frames = parallel_frames(lambda frame: lanczos(frame, (256, 256)), frames)
    visible = ~np.asarray(occluded, bool)
    keep = visible.any(1)
    xy, visible = np.asarray(points, np.float64)[keep] * 256, visible[keep]
    return _sample(name, frames, _first_visible_queries(xy, visible), xy, visible, [1.0, 1.0])


def davis(root: Path) -> Iterator[dict]:
    """TAP-Vid DAVIS (30 clips): ``tapvid_davis/tapvid_davis.pkl`` from tapvid_davis.zip."""
    for name, clip in load_pickle(root / "tapvid_davis/tapvid_davis.pkl").items():
        yield _tapvid_sample(name, clip["video"], clip["points"], clip["occluded"])


def davis_c(root: Path) -> Iterator[dict]:
    """DAVIS-C (330 clips): the 30 TAP-Vid DAVIS clips under 11 ImageNet-C corruptions at severity 2, applied per
    frame to the 256x256 frames (``davis_c/<corruption>/<clip index>.npy``, written by prepare/davis_c.py)."""
    data = load_pickle(root / "tapvid_davis/tapvid_davis.pkl")
    for corruption in CORRUPTIONS:
        for index, (name, clip) in enumerate(data.items()):
            frames = np.load(root / "davis_c" / corruption / f"{index:03d}.npy")
            yield _tapvid_sample(f"{corruption}--{name}", frames, clip["points"], clip["occluded"])


def kinetics(root: Path) -> Iterator[dict]:
    """TAP-Vid Kinetics (1,144 of the 1,147 clips; 3 videos are no longer available): the pickles written by tapnet's
    ``generate_tapvid.py`` in ``tapvid_kinetics/``, plus ``index.json`` (clip names, prepare/kinetics.py)."""
    index = json.loads((root / "tapvid_kinetics/index.json").read_text())
    for shard in sorted({entry["shard"] for entry in index}):
        data = load_pickle(root / "tapvid_kinetics" / shard)
        for entry in (e for e in index if e["shard"] == shard):
            clip = data[entry["shard_index"]]
            frames = parallel_frames(lambda jpeg: read_rgb(io.BytesIO(bytes(jpeg))), clip["video"])
            yield _tapvid_sample(entry["clip"], frames, clip["points"], clip["occluded"])


def _clips(folder: Path) -> Iterator[dict]:
    for entry in json.loads((folder / "index.json").read_text()):
        with np.load(folder / f"{entry['clip']}.npz") as clip:
            yield _tapvid_sample(entry["clip"], clip["video"], clip["points"], clip["occluded"])


def robotap(root: Path) -> Iterator[dict]:
    """TAP-Vid RoboTAP (265 clips, all 5 splits): ``robotap/`` as unpacked by prepare/tapvid_pickles.py."""
    yield from _clips(root / "robotap")


def rgb_stacking(root: Path) -> Iterator[dict]:
    """TAP-Vid RGB-Stacking (50 clips, already 256x256): ``rgb_stacking/`` as unpacked by prepare/tapvid_pickles.py."""
    yield from _clips(root / "rgb_stacking")


# ----------------------------------------------------------------------------- challenging benchmarks


def itto(root: Path, hw: tuple[int, int] = (384, 512)) -> Iterator[dict]:
    """ITTO-MOSE (44 clips; ``itto/mose/{frames,annotations}``). Frames (720p-1080p) are resized once to 384x512 with
    PIL Lanczos (the paper caps every input at 384x512) and the annotations mapped through the resize at pixel centres.
    Every track is queried at frame 0. Metric space: 255 / (size - 1) per axis, as ITTO's evaluator; scored per track
    with ITTO's zero rule and averaged over tracks (``score``)."""
    mose = root / "itto/mose"
    names = sorted(
        p.name for p in (mose / "annotations").iterdir() if p.is_dir() and (mose / "frames" / p.name).is_dir()
    )
    for name in names:
        parts = [mose / "annotations" / name / f"{name}_{kind}.npy" for kind in ("gradient", "random", "background")]
        labels = np.concatenate([np.load(p) for p in parts if p.exists()]).astype(np.float32)  # [N, T, 3] x, y, visible
        files = sorted(
            (mose / "frames" / name).glob("*.jpg"), key=lambda p: (int(p.stem) if p.stem.isdigit() else 0, p.name)
        )
        assert len(files) == labels.shape[1], name
        native = parallel_frames(read_rgb, files)
        frames = parallel_frames(lambda f: lanczos(f, hw), native)
        scale = np.asarray([hw[1] / native.shape[2], hw[0] / native.shape[1]])
        xy = (labels[..., :2] + 0.5) * scale - 0.5
        queries = np.concatenate([np.zeros((len(xy), 1)), xy[:, 0]], 1)
        yield _sample(name, frames, queries, xy, labels[..., 2] > 0.5, 255 / (np.asarray(hw[::-1]) - 1))


PENN_FRAMES = 150  # the first 150 frames of every clip (62 of the 1,068 test clips are longer)


def penn(root: Path) -> Iterator[dict]:
    """Penn Action (all 1,068 official test clips, ``Penn_Action/{frames,labels}``), first min(T, 150) native frames.
    13 joints; a joint is queried at its first annotated, visible frame inside the image and kept if it is visible
    again later. Labels are 1-based pixel centres. Only annotated frames are scored. Metric space: 256 / size."""
    for label in sorted((root / "Penn_Action/labels").glob("*.mat")):
        data = loadmat(label, squeeze_me=True)
        if int(data["train"]) != -1:
            continue
        files = sorted((root / "Penn_Action/frames" / label.stem).glob("*.jpg"))
        assert len(files) == int(data["nframes"]), label
        files = files[:PENN_FRAMES]
        xy = np.stack([data["x"], data["y"]], -1).transpose(1, 0, 2).astype(np.float64)[:, : len(files)] - 1
        annotated = np.isfinite(xy).all(-1)
        visible = np.asarray(data["visibility"], bool).T[:, : len(files)] & annotated
        frames = parallel_frames(read_rgb, files)
        h, w = frames.shape[1:3]
        inside = (xy[..., 0] >= 0) & (xy[..., 0] < w) & (xy[..., 1] >= 0) & (xy[..., 1] < h)
        seed = annotated & visible & inside
        ids = np.flatnonzero(seed.any(1))
        queries = _first_visible_queries(xy[ids], seed[ids])
        later = np.arange(len(files))[None] > queries[:, :1]
        keep = (visible[ids] & later).any(1)  # visible implies annotated
        ids, queries = ids[keep], queries[keep]
        yield _sample(
            f"{data['action']}--{label.stem}",
            frames,
            queries,
            np.nan_to_num(xy[ids]),
            visible[ids],
            256 / np.asarray([w, h]),
            annotated=annotated[ids],
        )


TIGDOG_JUMP = 25.0  # px on the 256 raster: a larger median landmark jump between two frames is a cut or label switch


def tigdog(root: Path) -> Iterator[dict]:
    """TigDog (175 shots: 96 tiger, 79 horse; ``tigdog/behaviorDiscovery2.0`` of Del Pero et al.). Every frame of a
    shot is labelled with 19 landmarks of one animal; ``present`` is the visibility. Each shot is truncated before its
    first label jump (scene cut or switch to another animal); native frames (mostly 400x225). Each landmark is queried
    at its first visible frame; landmarks never visible, or only on the last frame, are dropped. Metric space:
    256 / size."""
    base = root / "tigdog/behaviorDiscovery2.0"
    for cls in ("tiger", "horse"):
        ranges = {int(s): (int(a), int(b)) for s, a, b in loadmat(base / "ranges" / cls / "ranges.mat")["ranges"]}
        for shot in sorted(int(p.stem) for p in (base / "landmarks" / cls).glob("*.mat")):
            labels = loadmat(base / "landmarks" / cls / f"{shot}.mat")["landmarks"][:, 0]
            xy = np.stack([f[0, 0]["positions"] for f in labels], 1).astype(np.float64)  # [19, T, 2] frame pixels
            visible = np.stack([f[0, 0]["present"].ravel() > 0 for f in labels], 1)
            first, last = ranges[shot]
            files = [base / cls / f"{n:08d}.jpg" for n in range(first, last + 1)]
            assert len(files) == xy.shape[1], (cls, shot)
            with Image.open(files[0]) as image:
                w, h = image.size
            cut = _first_jump(xy * [256 / w, 256 / h], visible)
            length = len(files) if cut is None else cut + 1
            xy, visible = xy[:, :length], visible[:, :length]
            keep = visible.any(1) & (visible.argmax(1) < length - 1)
            if not keep.any():
                continue
            xy, visible = xy[keep], visible[keep]
            frames = parallel_frames(read_rgb, files[:length])
            yield _sample(
                f"{cls}_{shot}", frames, _first_visible_queries(xy, visible), xy, visible, 256 / np.asarray([w, h])
            )


def _first_jump(xy256: np.ndarray, visible: np.ndarray) -> int | None:
    """First t where the median jump (t -> t+1) of the landmarks visible in both frames exceeds TIGDOG_JUMP."""
    both = visible[:, 1:] & visible[:, :-1]
    step = np.where(both, np.linalg.norm(xy256[:, 1:] - xy256[:, :-1], axis=-1), np.nan)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN frame pairs
        big = np.flatnonzero(np.nan_to_num(np.nanmedian(step, 0)) > TIGDOG_JUMP)
    return int(big[0]) if len(big) else None


ALLTRACKER_HW = (384, 512)  # frame size of AllTracker's CroHD and Horse10 evaluation


def _best_start(visible: np.ndarray, span: int) -> int:
    """AllTracker ``standardize_test_data(only_first=True)``: the first start frame maximising the number of points
    visible there and visible again within ``span`` frames. visible [T, N] (float)."""
    total = len(visible)
    cumulative = np.concatenate([np.zeros((1, visible.shape[1])), np.cumsum(visible, 0)])
    best_count, best = 0, 0
    for start in range(0, total - 64):
        count = int(((visible[start] > 0) & (cumulative[min(start + span, total)] - cumulative[start] > 1)).sum())
        if count > best_count:
            best_count, best = count, start
    return best


def _alltracker_sample(name, frames, trajs, visibs) -> dict:
    """trajs [T, N, 2] in pixels of the 384x512 frames, visibs [T, N]; all points queried at frame 0."""
    xy = trajs.transpose(1, 0, 2)
    queries = np.concatenate([np.zeros((len(xy), 1)), xy[:, 0]], 1)
    return _sample(name, frames, queries, xy, (visibs >= 0.5).T, 255 / (np.asarray(ALLTRACKER_HW[::-1]) - 1))


CROHD_PRESCALE = 0.75


def _crohd_frame(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("RGB")
        size = (int(image.size[0] * CROHD_PRESCALE), int(image.size[1] * CROHD_PRESCALE))
        small = np.asarray(image.resize(size, Image.BILINEAR))
    return cv2.resize(small, ALLTRACKER_HW[::-1], interpolation=cv2.INTER_LINEAR)


def crohd(root: Path) -> Iterator[dict]:
    """CroHD (4 clips): head-box centres of the HT21 training sequences (``crohd/HT21/train``), AllTracker's protocol
    (``datasets/crohddataset.py``): frames prescaled x0.75 (PIL bilinear), the 600-frame window with the most heads
    visible in its first frame and visible again later, those heads queried at frame 0, frames cv2-resized
    (INTER_LINEAR) to 384x512. Metric space: 255 / (size - 1)."""
    prescale, span = CROHD_PRESCALE, 600
    for sequence in ["HT21-01", "HT21-02", "HT21-03", "HT21-04"]:
        folder = root / "crohd/HT21/train" / sequence
        labels = np.loadtxt(folder / "gt/gt.txt", delimiter=",")
        total, heads = int(labels[-1, 0]), int(labels[:, 1].max())
        frame, head = labels[:, 0].astype(int) - 1, labels[:, 1].astype(int) - 1
        trajs, visibs = np.zeros((total, heads, 2)), np.zeros((total, heads))
        trajs[frame, head] = (labels[:, 2:4] + (labels[:, 2:4] + labels[:, 4:6])) / 2 * prescale  # box centre
        visibs[frame, head] = labels[:, 8]
        ok = (visibs * visibs).sum(0) > 1
        trajs, visibs = trajs[:, ok], visibs[:, ok]
        start = _best_start(visibs * visibs, span)
        trajs, visibs = trajs[start : start + span], visibs[start : start + span]
        first = visibs[0] > 0
        trajs, visibs = trajs[:, first], visibs[:, first]
        again = (visibs * visibs).sum(0) > 1
        trajs, visibs = trajs[:, again], visibs[:, again]
        with Image.open(folder / "img1/000001.jpg") as image:
            width, height = int(image.size[0] * prescale), int(image.size[1] * prescale)
        frames = parallel_frames(
            _crohd_frame, [folder / f"img1/{n:06d}.jpg" for n in range(start + 1, start + len(trajs) + 1)]
        )
        trajs = trajs / [width / ALLTRACKER_HW[1], height / ALLTRACKER_HW[0]]
        yield _alltracker_sample(sequence, frames, trajs, visibs)


def horse10(root: Path) -> Iterator[dict]:
    """Horse10 (30 clips): the DeepLabCut Horse-10 release (``horse10/labeled-data``, 22 keypoints of one horse on
    consecutive frames), AllTracker's protocol (``datasets/horsedataset.py``) with the CroHD window rule: unlabelled
    keypoints and keypoints within 2 px of the border (label resolution) are not visible, the start frame with the
    most keypoints visible (and visible again later) begins the clip, which runs to the end of the sequence; its
    visible keypoints are queried at frame 0. Frames cv2-resized (INTER_LINEAR) to 384x512. Metric space:
    255 / (size - 1). Horse10 has no occlusion labels, so only delta_avg is reported."""
    folder = root / "horse10/labeled-data"
    with (folder / "CollectedData_Byron.csv").open() as handle:
        rows = list(csv.reader(handle))[3:]
    labels: dict[str, dict[int, np.ndarray]] = {}
    for row in rows:
        sequence, frame = row[0].split("/")[-2:]
        labels.setdefault(sequence, {})[int(frame.removesuffix(".png"))] = np.array(
            [float(v) if v else np.nan for v in row[1:]]
        ).reshape(-1, 2)
    for sequence in sorted(p.name for p in folder.iterdir() if p.is_dir()):
        numbers = sorted(labels[sequence])
        assert np.all(np.diff(numbers) == 1), sequence
        trajs = np.stack([labels[sequence][n] for n in numbers])  # [T, 22, 2] source-video pixels
        frames = parallel_frames(read_rgb, [folder / sequence / f"{n:04d}.png" for n in numbers])
        # The released PNGs are the labelled video frames downscaled by 0.3 (288x162 for 960x540).
        height, width = round(frames.shape[1] / 0.3), round(frames.shape[2] / 0.3)
        labelled = np.isfinite(trajs[..., 0])
        border = (
            (trajs[..., 0] < 2) | (trajs[..., 0] >= width - 2) | (trajs[..., 1] < 2) | (trajs[..., 1] >= height - 2)
        )
        visibs = (labelled & ~border).astype(np.float64)
        ok = visibs.sum(0) > 1
        trajs, visibs = trajs[:, ok], visibs[:, ok]
        for n in range(trajs.shape[1]):  # unlabelled positions: nearest labelled frame (never scored)
            good = np.flatnonzero(np.isfinite(trajs[:, n, 0]))
            trajs[:, n] = trajs[good[np.abs(np.arange(len(trajs))[:, None] - good[None]).argmin(1)], n]
        start = _best_start(visibs, len(trajs))
        trajs, visibs = trajs[start:], visibs[start:]
        first = visibs[0] > 0
        trajs, visibs = trajs[:, first], visibs[:, first]
        again = visibs.sum(0) > 1
        trajs, visibs = trajs[:, again], visibs[:, again]
        trajs = trajs / [width - 1, height - 1] * [ALLTRACKER_HW[1] - 1, ALLTRACKER_HW[0] - 1]
        frames = parallel_frames(
            lambda f: cv2.resize(f, ALLTRACKER_HW[::-1], interpolation=cv2.INTER_LINEAR), frames[start:]
        )
        yield _alltracker_sample(sequence, frames, trajs, visibs)


# ----------------------------------------------------------------------------- registry and scoring

LOADERS = {
    "crohd": crohd,
    "davis_c": davis_c,
    "horse10": horse10,
    "itto": itto,
    "penn": penn,
    "tigdog": tigdog,
    "davis": davis,
    "kinetics": kinetics,
    "rgb_stacking": rgb_stacking,
    "robotap": robotap,
}


def load(benchmark: str, data_root: str | Path) -> Iterator[dict]:
    """Samples of ``benchmark`` (a key of LOADERS) from ``data_root``."""
    return LOADERS[benchmark](Path(data_root))


def to_metric(sample: dict, tracks: np.ndarray) -> np.ndarray:
    """Predicted tracks [T, N, 2] (x, y) in pixels of ``sample["frames"]`` -> [N, T, 2] in the metric space."""
    return np.asarray(tracks, np.float64).transpose(1, 0, 2) * sample["metric_scale"]


def score(benchmark: str, sample: dict, tracks: np.ndarray, visible: np.ndarray) -> dict:
    """Metrics of one clip (fractions). tracks [T, N, 2] in pixels of the frames, visible [T, N] bool.
    Per-video floats, or per-track [N] arrays for ITTO (``metrics.aggregate`` then averages over tracks)."""
    args = (
        sample["target_tracks"],
        sample["target_visible"],
        to_metric(sample, tracks),
        np.asarray(visible, bool).T,
        sample["queries"][:, 0],
    )
    if benchmark in TRACK_MACRO:
        return metrics.itto_track_metrics(*args)
    return metrics.tapvid_metrics(*args, annotated=sample["annotated"])
