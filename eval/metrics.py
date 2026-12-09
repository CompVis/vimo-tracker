"""Point-tracking metrics of Table 1: average PCK (delta_avg), occlusion accuracy (OA) and average Jaccard (AJ).

``tapvid_metrics`` follows ``compute_tapvid_metrics`` of TAP-Vid (github.com/google-deepmind/tapnet,
``tapnet/evaluation_datasets.py``, Apache License 2.0), query mode "first": a point is scored on the frames after its
query frame. Thresholds are 1, 2, 4, 8 and 16 px in the benchmark's metric space (a 256-pixel raster, see
``benchmarks.py``). PCK ignores the predicted visibility; OA and AJ use it.

Two additions cover the non-TAP-Vid benchmarks:
- ``annotated`` restricts scoring to annotated frames (Penn Action labels some joints only in some frames).
- ``per_track`` returns one value per point instead of pooling all points and frames of a video (ITTO-MOSE).
"""

import numpy as np

THRESHOLDS = (1, 2, 4, 8, 16)
KEYS = ("delta_avg", "occlusion_accuracy", "average_jaccard")


def tapvid_metrics(
    gt_tracks: np.ndarray,
    gt_visible: np.ndarray,
    pred_tracks: np.ndarray,
    pred_visible: np.ndarray,
    query_t: np.ndarray,
    annotated: np.ndarray | None = None,
    per_track: bool = False,
) -> dict:
    """TAP-Vid metrics of one video, as fractions.

    gt_tracks, pred_tracks: [N, T, 2] (x, y) in the metric space. gt_visible, pred_visible: [N, T] bool.
    query_t: [N] query frame of each point; only later frames are scored. annotated: [N, T] bool or None (all).
    Returns {delta_avg, occlusion_accuracy, average_jaccard, pts_within_k, jaccard_k}: floats pooled over all points
    and scored frames of the video, or [N] arrays with ``per_track`` (NaN where a point has nothing to score).
    """
    axis = 1 if per_track else (0, 1)
    scored = np.arange(gt_tracks.shape[1])[None] > np.round(query_t).astype(int)[:, None]
    if annotated is not None:
        scored &= annotated
    visible = gt_visible & scored
    num_visible = visible.sum(axis)
    distance2 = np.square(pred_tracks - gt_tracks).sum(-1)
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        out["occlusion_accuracy"] = ((pred_visible == gt_visible) & scored).sum(axis) / scored.sum(axis)
        for threshold in THRESHOLDS:
            within = distance2 < threshold**2
            correct = within & visible
            true_positives = (correct & pred_visible).sum(axis)
            false_positives = (pred_visible & scored & ~(within & gt_visible)).sum(axis)
            out[f"pts_within_{threshold}"] = correct.sum(axis) / num_visible
            out[f"jaccard_{threshold}"] = true_positives / (num_visible + false_positives)
    out["delta_avg"] = np.mean([out[f"pts_within_{t}"] for t in THRESHOLDS], axis=0)
    out["average_jaccard"] = np.mean([out[f"jaccard_{t}"] for t in THRESHOLDS], axis=0)
    return out


def itto_track_metrics(gt_tracks, gt_visible, pred_tracks, pred_visible, query_t) -> dict:
    """ITTO's official per-track metrics: ``tapvid_metrics(per_track=True)``, except that a track without a visible
    target after its query frame scores 0 (not NaN) in delta_avg and AJ, as ITTO's released evaluator does."""
    out = tapvid_metrics(gt_tracks, gt_visible, pred_tracks, pred_visible, query_t, per_track=True)
    scored = np.arange(gt_tracks.shape[1])[None] > np.round(query_t).astype(int)[:, None]
    empty = (gt_visible & scored).sum(1) == 0
    for key in ("delta_avg", "average_jaccard"):
        out[key] = np.where(empty, 0.0, out[key])
    return out


def aggregate(results: list[dict]) -> dict[str, float]:
    """Benchmark score in percent: the NaN-ignoring mean over videos (video-macro) of per-video values, or over all
    tracks of all videos (track-macro) when the results hold per-track arrays (ITTO)."""
    return {k: 100 * float(np.nanmean(np.concatenate([np.atleast_1d(r[k]) for r in results]))) for k in KEYS}
