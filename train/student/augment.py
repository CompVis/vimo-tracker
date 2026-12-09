"""Training-time augmentations of the student.

* ``photometric_real``: clip-consistent photometric augmentation of real clips, applied to the pseudo-labelled
  windows; ported from Track-On-R's Real_World_Dataset defaults (https://github.com/gorkaydemir/track_on,
  MIT License, Copyright (c) 2025 Görkay Aydemir; see licenses/Track-On-MIT.txt).
* ``augment_geometry``: label-consistent geometric augmentation of a pseudo-labelled window: one affine map per frame
  (a zoom crop that may drift linearly over the clip, then an optional horizontal flip) applied to the frames and to
  the teacher's tracks together; the teacher is never re-run. Tracks that leave the crop become invisible; a track may
  be re-queried at a later frame where it is visible.
* ``kubric_photometric`` / ``kubric_spatial``: synthetic occluders, colour jitter and blur, and a smoothly drifting
  zoom crop with flips, for the Kubric clips.

All randomness comes from NumPy's / Python's global generators (and ``rng`` where passed), which the data pipeline
reseeds for every sample, so each sample is a pure function of its draw seed.
"""

from dataclasses import dataclass

import cv2
import numpy as np

# --- Track-On-R photometric augmentation (real clips) ---------------------------------------------------------------


def _clamp255(x):
    return np.clip(x, 0.0, 255.0, out=x)


def _motion_blur(img, kernel_size, angle):
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    center, rad = kernel_size // 2, np.deg2rad(angle)
    for i in range(kernel_size):
        x, y = int(center + (i - center) * np.cos(rad)), int(center + (i - center) * np.sin(rad))
        if 0 <= x < kernel_size and 0 <= y < kernel_size:
            kernel[y, x] = 1.0
    kernel /= kernel.sum()
    return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REFLECT101).astype(np.float32)


def _hsv(img, channel, fn):
    hsv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., channel] = fn(hsv[..., channel])
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)


def photometric_real(video):
    """video float32 [T, H, W, 3] in [0, 255] -> augmented copy; one parameter draw per clip (Track-On-R defaults)."""
    rand, maybe = (lambda a, b: float(np.random.uniform(a, b))), (lambda p: np.random.rand() < p)
    do_bc = maybe(0.7)
    alpha, beta = (rand(0.8, 1.25), rand(-32.0, 32.0)) if do_bc else (1.0, 0.0)
    do_gamma = maybe(0.5)
    gamma = rand(0.8, 1.25) if do_gamma else 1.0
    do_sat = maybe(0.6)
    saturation = rand(0.7, 1.4) if do_sat else 1.0
    do_hue = maybe(0.4)
    hue = rand(-10.0, 10.0) if do_hue else 0.0
    do_gray = maybe(0.15)
    gray_alpha = rand(0.1, 0.4) if do_gray else 0.0
    do_noise = maybe(0.3)
    noise = rand(2.0, 8.0) if do_noise else 0.0
    do_blur = maybe(0.25)
    blur_k, blur_s = (int(np.random.choice((3, 5))), rand(0.2, 1.0)) if do_blur else (3, 0.0)
    do_motion = maybe(0.2)
    motion_k, motion_angle = (int(np.random.choice((5, 7, 9))), rand(0, 360)) if do_motion else (5, 0.0)
    do_jpeg = maybe(0.3)
    quality = int(np.random.randint(40, 91)) if do_jpeg else 95

    out = video.copy()
    for t in range(len(out)):
        img = out[t]
        if do_bc:
            img = _clamp255(img * alpha + beta)
        if do_gamma:
            img = _clamp255(255.0 * np.power(img / 255.0, 1.0 / gamma, dtype=np.float32))
        if do_sat:
            img = _hsv(img, 1, lambda s: np.clip(s * saturation, 0, 255))
        if do_hue:
            img = _hsv(img, 0, lambda h: (h + hue / 2.0) % 180.0)
        if do_gray:
            gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)[..., None]
            img = _clamp255(gray_alpha * gray + (1.0 - gray_alpha) * img)
        if do_noise and noise > 0:
            img = _clamp255(img + np.random.normal(0.0, noise, img.shape).astype(np.float32))
        if do_blur:
            img = cv2.GaussianBlur(
                img, (blur_k, blur_k), sigmaX=blur_s, sigmaY=blur_s, borderType=cv2.BORDER_REFLECT101
            ).astype(np.float32)
        if do_motion:
            img = _motion_blur(img, motion_k, motion_angle)
        if do_jpeg:
            _, buffer = cv2.imencode(".jpg", img.astype(np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            img = cv2.cvtColor(cv2.imdecode(buffer, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32)
        out[t] = img
    return np.clip(out, 0, 255, out=out)  # the blur filters can overshoot 255 by one float ulp


# --- label-consistent geometric augmentation (pseudo-labelled clips) -------------------------------------------------


@dataclass(frozen=True)
class GeometricConfig:
    p_zoom: float = 0.7  # probability of a zoom crop; otherwise the full 384 x 512 view
    min_scale: float = 0.6  # crop side as a fraction of the view
    p_drift: float = 0.5  # zoomed clips whose crop moves linearly from a start to an end crop
    max_scale_drift: float = 0.15
    p_flip: float = 0.5
    p_requery: float = 0.5  # re-query a track even when its original query stays usable
    max_query_frame: int = 30  # prefer new query frames <= 30 (as in the paper run, also for 240/480-frame clips)
    min_kept: float = 0.85  # minimum fraction of tracks with a usable query before retrying the crop
    retries: int = 4


def _sample_crops(rng, cfg, frames, height, width):
    """Per-frame (scale, x0, y0); every interpolated crop stays inside the view."""
    if rng.random() >= cfg.p_zoom:
        return np.ones(frames), np.zeros(frames), np.zeros(frames)

    def crop(scale):
        return scale, rng.uniform(0, (1 - scale) * (width - 1)), rng.uniform(0, (1 - scale) * (height - 1))

    start_scale = rng.uniform(cfg.min_scale, 1.0)
    start = crop(start_scale)
    if rng.random() < cfg.p_drift:
        end = crop(np.clip(start_scale + rng.uniform(-cfg.max_scale_drift, cfg.max_scale_drift), cfg.min_scale, 1.0))
    else:
        end = start
    weight = np.linspace(0.0, 1.0, frames)  # (scale, x0, y0) linear: convex combinations of valid crops stay valid
    return tuple((1 - weight) * a + weight * b for a, b in zip(start, end))


def _affine_matrices(scale, x0, y0, flip, width):
    """[T, 2, 3] maps from view pixels to augmented pixels (OpenCV pixel-centre convention)."""
    matrices = np.zeros((len(scale), 2, 3), np.float64)
    matrices[:, 0, 0] = (-1.0 if flip else 1.0) / scale
    matrices[:, 0, 2] = (width - 1) + x0 / scale if flip else -x0 / scale
    matrices[:, 1, 1] = 1.0 / scale
    matrices[:, 1, 2] = -y0 / scale
    return matrices


def _requery(rng, cfg, queries, visible):
    """New query frame per track, or -1 if the track has no usable frame (visible, after its original query frame and
    not the last frame)."""
    frames, count = visible.shape
    times = np.arange(frames)[:, None]
    usable = visible & (times >= queries[None, :, 0]) & (times <= frames - 2)
    early = usable & (times <= cfg.max_query_frame)
    chosen = np.full(count, -1)
    for n in range(count):
        original = int(queries[n, 0])
        if usable[original, n] and rng.random() >= cfg.p_requery:
            chosen[n] = original
            continue
        candidates = np.flatnonzero(early[:, n]) if early[:, n].any() else np.flatnonzero(usable[:, n])
        if len(candidates):
            chosen[n] = rng.choice(candidates)
    return chosen


def augment_geometry(rng, cfg, rgb, queries, tracks, visible):
    """rgb float32 [T, H, W, 3], queries [N, 3] (t, x, y), tracks [T, N, 2], visible [T, N] -> augmented copies.

    New queries are the teacher's own positions at the chosen frame, so supervision only covers frames after the
    original query frame, where the cached labels are valid. Tracks without a usable query frame are replaced by
    re-queried copies of usable tracks, so a sample always keeps N queries."""
    frames, height, width = rgb.shape[:3]
    count = len(queries)
    flip = rng.random() < cfg.p_flip
    for attempt in range(cfg.retries + 1):
        crops = (
            _sample_crops(rng, cfg, frames, height, width)
            if attempt < cfg.retries
            else (np.ones(frames), np.zeros(frames), np.zeros(frames))
        )
        matrices = _affine_matrices(*crops, flip, width)
        moved = np.einsum("tij,tnj->tni", matrices[:, :, :2], tracks.astype(np.float64)) + matrices[:, None, :, 2]
        inside = (
            (moved[..., 0] >= -0.5)
            & (moved[..., 0] < width - 0.5)
            & (moved[..., 1] >= -0.5)
            & (moved[..., 1] < height - 0.5)
        )
        seen = visible.astype(bool) & inside
        chosen = _requery(rng, cfg, queries, seen)
        valid = np.flatnonzero(chosen >= 0)
        if len(valid) >= cfg.min_kept * count:
            break
    source = np.arange(count)
    missing = np.flatnonzero(chosen < 0)
    if len(missing):  # duplicate usable tracks; each copy gets its own re-query draw
        source[missing] = rng.choice(valid, len(missing))
        forced = GeometricConfig(**{**cfg.__dict__, "p_requery": 1.0})
        chosen[missing] = _requery(rng, forced, queries[source[missing]], seen[:, source[missing]])
    out_tracks = moved[:, source].astype(np.float32)
    out_queries = np.stack(
        [chosen, out_tracks[chosen, np.arange(count), 0], out_tracks[chosen, np.arange(count), 1]], 1
    ).astype(queries.dtype)
    out_rgb = np.empty_like(rgb)
    for t in range(frames):
        out_rgb[t] = cv2.warpAffine(
            rgb[t], matrices[t], (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
    return out_rgb, out_queries, out_tracks, seen[:, source]


# --- Kubric augmentations ----------------------------------------------------------------------------------------------


def _occlude(frame, track_xy, visible, max_boxes=10, side=(2, 100)):
    """Paint 1..max_boxes axis-aligned boxes in their own mean colour; points under a box become invisible."""
    height, width = frame.shape[:2]
    for _ in range(np.random.randint(1, max_boxes + 1)):
        box_w, box_h = np.random.randint(*side, size=2)
        left, top = (
            np.random.randint(-box_w // 2, width - box_w // 2),
            np.random.randint(-box_h // 2, height - box_h // 2),
        )
        x0, x1 = max(left, 0), min(left + box_w, width)
        y0, y1 = max(top, 0), min(top + box_h, height)
        if x1 <= x0 or y1 <= y0:
            continue
        frame[y0:y1, x0:x1] = frame[y0:y1, x0:x1].reshape(-1, 3).mean(0)
        x, y = track_xy[:, 0], track_xy[:, 1]
        visible[(x >= x0 - 0.5) & (x < x1 - 0.5) & (y >= y0 - 0.5) & (y < y1 - 0.5)] = 0


def _jitter_colour(frame):
    """Random brightness, contrast, saturation and hue shift of one float RGB frame in [0, 255]."""
    frame = frame * np.random.uniform(0.8, 1.2)  # brightness
    frame = (frame - frame.mean()) * np.random.uniform(0.8, 1.2) + frame.mean()  # contrast
    hsv = cv2.cvtColor(np.clip(frame, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * np.random.uniform(0.8, 1.2), 0, 255)  # saturation
    hsv[..., 0] = (hsv[..., 0] + np.random.uniform(-7.0, 7.0)) % 180  # hue, OpenCV's 0..180 scale
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)


def kubric_photometric(rgbs, trajs, visibles, occlusion_prob=0.5, colour_prob=0.25, blur_prob=0.25):
    """rgbs uint8 [T, H, W, 3], trajs [T, N, 2], visibles [T, N] (modified in place) -> (rgbs uint8, trajs, visibles).

    Synthetic occluders on frames after the first (each with probability ``occlusion_prob``), then, each for the whole
    clip with its probability, colour jitter and Gaussian blur drawn independently per frame."""
    video = rgbs.astype(np.float32)
    for t in range(1, len(video)):
        if np.random.rand() < occlusion_prob:
            _occlude(video[t], trajs[t], visibles[t])
    if np.random.rand() < colour_prob:
        video = np.stack([_jitter_colour(frame) for frame in video])
    if np.random.rand() < blur_prob:
        video = np.stack([cv2.GaussianBlur(frame, (11, 11), np.random.uniform(0.1, 2.0)) for frame in video])
    return np.clip(video, 0, 255).astype(np.uint8), trajs, visibles


def _random_walk(frames, step, damping=0.8):
    """[frames] smooth zero-start random walk: each step keeps ``damping`` of the previous velocity."""
    velocity, out = 0.0, np.zeros(frames)
    for t in range(1, frames):
        velocity = (
            damping * velocity + (1 - damping) * np.random.uniform(-step, step)
            if t > 1
            else np.random.uniform(-step, step)
        )
        out[t] = out[t - 1] + velocity
    return out


def kubric_spatial(
    rgbs,
    trajs,
    visibles,
    crop_size=(384, 512),
    scale_range=(0.75, 1.25),
    scale_step=0.05,
    shift_step=15.0,
    max_aspect=0.1,
):
    """rgbs [T, H, W, 3], trajs [T, N, 2] (modified in place), visibles [T, N] -> (rgbs float32 [T, h, w, 3], trajs).

    One affine map per frame into a ``crop_size`` (h, w) view: a random zoom with a small aspect change, centred on
    the points visible in the first frame, whose zoom and position drift smoothly over the clip; areas outside the
    source frame are black. Then random horizontal and vertical flips. Pixel-centre coordinates throughout."""
    frames, height, width = rgbs.shape[:3]
    crop_h, crop_w = crop_size
    zoom = np.random.uniform(*scale_range) * np.exp(_random_walk(frames, scale_step))
    aspect = np.exp(np.clip(_random_walk(frames, scale_step / 2), -max_aspect, max_aspect))
    scale_x, scale_y = zoom * np.sqrt(aspect), zoom / np.sqrt(aspect)
    seen = visibles[0] > 0
    centre = trajs[0, seen].mean(0) if seen.any() else np.array([(width - 1) / 2, (height - 1) / 2])
    centre_x = centre[0] + _random_walk(frames, shift_step)
    centre_y = centre[1] + _random_walk(frames, shift_step)

    flip_x, flip_y = np.random.rand() < 0.5, np.random.rand() < 0.5
    out = np.empty((frames, crop_h, crop_w, 3), np.float32)
    for t in range(frames):
        # source pixel p -> view pixel: scale about the drifting centre, which lands in the middle of the view
        matrix = np.array(
            [
                [scale_x[t], 0.0, (crop_w - 1) / 2 - scale_x[t] * centre_x[t]],
                [0.0, scale_y[t], (crop_h - 1) / 2 - scale_y[t] * centre_y[t]],
            ]
        )
        if flip_x:
            matrix[0] = [-matrix[0, 0], 0.0, (crop_w - 1) - matrix[0, 2]]
        if flip_y:
            matrix[1] = [0.0, -matrix[1, 1], (crop_h - 1) - matrix[1, 2]]
        out[t] = cv2.warpAffine(
            rgbs[t].astype(np.float32),
            matrix,
            (crop_w, crop_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        trajs[t] = trajs[t] @ matrix[:, :2].T + matrix[:, 2]
    return out, trajs
