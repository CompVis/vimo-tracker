"""Generate DAVIS-C: the 30 TAP-Vid DAVIS clips under 11 ImageNet-C corruptions at severity 2.

    pip install imagenet_c scikit-image   # imagenet_c needs Wand / ImageMagick for motion_blur and snow
    python -m eval.prepare.davis_c --data_root DIR [--corruptions fog snow ...] [--workers 16]

Each clip is resized to 256x256 (PIL Lanczos, as the TAP-Vid reader) and every frame is corrupted independently with
``imagenet_c.corrupt(frame, corruption, severity=2)``, after seeding numpy's global generator with a seed derived from
(0, corruption index, clip index, frame index). impulse_noise uses scikit-image's salt-and-pepper noise with amount
0.06 (ImageNet-C's severity-2 value) and the same seed. Writes <data_root>/davis_c/<corruption>/<clip index>.npy,
uint8 [T, 256, 256, 3]. The paper used imagenet-c 0.0.2, numpy 2.4, scipy 1.18, scikit-image 0.26, Wand 0.7.2;
other versions may not reproduce the frames bit for bit.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from imagenet_c import corrupt as imagenet_c_corrupt  # import before seeding: importing changes the global RNG state
from skimage.util import random_noise

from ..benchmarks import CORRUPTIONS, lanczos, load_pickle

SEVERITY = 2


def frame_seed(corruption: str, clip: int, frame: int) -> int:
    sequence = np.random.SeedSequence([0, CORRUPTIONS.index(corruption), clip, frame])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def corrupt(frame: np.ndarray, corruption: str, seed: int) -> np.ndarray:
    """One uint8 [256, 256, 3] frame."""
    np.random.seed(seed)
    if corruption == "impulse_noise":
        noisy = random_noise(frame / 255.0, mode="s&p", amount=0.06, rng=np.random.default_rng(seed))
        return np.asarray(np.clip(noisy, 0, 1) * 255.0, np.uint8)
    return np.asarray(imagenet_c_corrupt(frame, corruption_name=corruption, severity=SEVERITY), np.uint8)


def corrupt_clip(frames: np.ndarray, corruption: str, clip: int, path: Path) -> str:
    frames = np.stack([lanczos(frame, (256, 256)) for frame in frames])
    out = np.stack([corrupt(frame, corruption, frame_seed(corruption, clip, t)) for t, frame in enumerate(frames)])
    np.save(path, out)
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--corruptions", nargs="+", choices=CORRUPTIONS, default=CORRUPTIONS)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    clips = list(load_pickle(args.data_root / "tapvid_davis/tapvid_davis.pkl").values())
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = []
        for corruption in args.corruptions:
            (args.data_root / "davis_c" / corruption).mkdir(parents=True, exist_ok=True)
            for index, clip in enumerate(clips):
                path = args.data_root / "davis_c" / corruption / f"{index:03d}.npy"
                if not path.exists():
                    jobs.append(pool.submit(corrupt_clip, clip["video"], corruption, index, path))
        for job in jobs:
            print(job.result(), flush=True)


if __name__ == "__main__":
    main()
