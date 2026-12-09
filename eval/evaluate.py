"""Evaluate a tracker on the benchmarks of Table 1.

    python -m eval.evaluate --model cosmos --data_root /path/to/data [--benchmarks davis itto ...] [--out results]

Each clip's predictions are saved to <out>/<model>/<benchmark>/<clip>.npz (tracks [T, N, 2] (x, y) in pixels of the
clip's frames, visible [T, N], queries [N, 3]); clips that already have one are not run again, so rerunning the
command resumes an interrupted evaluation or rescores the saved predictions. The scores are printed as a table and
written to <out>/<model>/scores.json.
"""

import argparse
import functools
import json
from pathlib import Path

import numpy as np

import vimo

from . import benchmarks, metrics


def predict(tracker, sample: dict) -> tuple[np.ndarray, np.ndarray]:
    """Forward tracking only: points are scored after their query frame."""
    tracks, visible = tracker(sample["frames"], sample["queries"], backward=False)
    return tracks.float().cpu().numpy(), visible.cpu().numpy()


def evaluate(get_tracker, benchmark: str, data_root: Path, out: Path, max_clips: int | None = None) -> dict[str, float]:
    """Scores (percent) of one benchmark; ``get_tracker()`` returns the tracker and is only called for unsaved clips."""
    results = []
    for sample in benchmarks.load(benchmark, data_root):
        path = out / benchmark / f"{sample['name']}.npz"
        if path.exists():
            with np.load(path) as saved:
                assert np.array_equal(saved["queries"], sample["queries"]), f"{path} was made for other queries"
                tracks, visible = saved["tracks"], saved["visible"]
        else:
            tracks, visible = predict(get_tracker(), sample)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, tracks=tracks.astype(np.float32), visible=visible, queries=sample["queries"])
        results.append(benchmarks.score(benchmark, sample, tracks, visible))
        value = np.nanmean(results[-1]["delta_avg"])
        print(
            f"{benchmark} {len(results)}/{benchmarks.CLIPS[benchmark]} {sample['name']} delta_avg={100 * value:.1f}",
            flush=True,
        )
        if len(results) == max_clips:
            break
    return metrics.aggregate(results)


def table(scores: dict[str, dict[str, float]]) -> str:
    """The paper's layout: one row per metric, the challenging and the TAP-Vid group, each with its average (mean
    over the group's datasets; Horse10 has no occlusion labels and enters only the delta_avg average)."""
    lines = []
    for group in (benchmarks.CHALLENGING, benchmarks.TAPVID):
        names = [b for b in group if b in scores]
        if not names:
            continue
        lines.append(f"{'':<20}" + "".join(f"{benchmarks.NAMES[b]:>10}" for b in names) + f"{'Avg':>10}")
        for key, label in zip(metrics.KEYS, ("delta_avg", "OA", "AJ"), strict=True):
            row = [
                None if key != "delta_avg" and b in benchmarks.NO_OCCLUSION_LABELS else scores[b][key] for b in names
            ]
            complete = len(names) == len(group)
            average = np.mean([v for v in row if v is not None]) if complete else None
            lines.append(f"{label:<20}" + "".join(f"{'-' if v is None else f'{v:.1f}':>10}" for v in [*row, average]))
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["cosmos", "wan", "fast"], default="cosmos")
    parser.add_argument(
        "--benchmarks", nargs="+", choices=list(benchmarks.LOADERS), default=benchmarks.CHALLENGING + benchmarks.TAPVID
    )
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--max_clips", type=int, help="only the first clips of each benchmark (a quick check)")
    args = parser.parse_args()

    get_tracker = functools.cache(lambda: vimo.load(args.model))  # loaded on first use: rescoring needs no GPU
    out = args.out / args.model
    scores = {b: evaluate(get_tracker, b, args.data_root, out, args.max_clips) for b in args.benchmarks}
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    print("\n" + table(scores))


if __name__ == "__main__":
    main()
