"""Video degradations under which the tracker's errors are recorded for refiner training.

One degradation per clip, drawn from its seed: motion blur, low-light noise, down- and upsampling, or H.264
compression. Everything except compression acts frame by frame (noise is seeded per frame), so any subset of a clip's
frames can be degraded on its own; compression must see the whole clip.
"""

import io

import numpy as np
import torch
from torch.nn import functional as F

MODES = ("motion_blur", "low_light_noise", "downsample_upsample", "compression_artifacts")


def degradation_spec(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    spec = {"mode": MODES[int(rng.integers(len(MODES)))], "seed": int(rng.integers(2**31))}
    if spec["mode"] == "motion_blur":
        spec.update(length=int(rng.choice([9, 13, 17, 21])), angle=float(rng.uniform(0.0, np.pi)))
    elif spec["mode"] == "downsample_upsample":
        spec.update(factor=int(rng.choice([3, 4, 5])))
    elif spec["mode"] == "compression_artifacts":
        spec.update(crf=int(rng.choice([28, 31, 34])))
    return spec


def motion_kernel(length: int, angle: float) -> np.ndarray:
    kernel = np.zeros((length, length), dtype=np.float32)
    center = (length - 1) / 2.0
    for offset in np.linspace(-center, center, length):
        x, y = int(round(center + offset * np.cos(angle))), int(round(center + offset * np.sin(angle)))
        if 0 <= x < length and 0 <= y < length:
            kernel[y, x] += 1.0
    return kernel / max(float(kernel.sum()), 1.0)


def compress(frames: np.ndarray, crf: int) -> np.ndarray:
    import av

    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width, stream.height, stream.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
        stream.options = {"crf": str(crf), "preset": "veryfast"}
        for image in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    buffer.seek(0)
    with av.open(buffer) as container:
        return np.stack([frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)])


def degrade(frames: torch.Tensor, spec: dict, frame_ids=None) -> torch.Tensor:
    """frames [T, H, W, 3] uint8 (any device) -> degraded frames. ``frame_ids``: the clip indices of the frames (seeds
    the per-frame noise; defaults to 0..T-1)."""
    if spec["mode"] == "compression_artifacts":
        assert frame_ids is None, "Compression needs the whole clip."
        return torch.from_numpy(compress(frames.cpu().numpy(), spec["crf"])).to(frames.device)
    x = frames.permute(0, 3, 1, 2).float() / 255.0
    if spec["mode"] == "motion_blur":
        k = spec["length"]
        weight = torch.from_numpy(motion_kernel(k, spec["angle"])).to(x).view(1, 1, k, k).repeat(3, 1, 1, 1)
        x = torch.cat([F.conv2d(F.pad(c, (k // 2,) * 4, mode="replicate"), weight, groups=3) for c in x.split(16)])
    elif spec["mode"] == "low_light_noise":
        x = torch.clamp(x * 0.45, 0.0, 1.0).pow(1.35)
        noise = []
        for i, frame in zip(frame_ids if frame_ids is not None else range(len(x)), x):
            generator = torch.Generator(device=x.device).manual_seed(spec["seed"] + 7919 * int(i))
            read = torch.randn(frame.shape, generator=generator, device=x.device) * 0.035
            shot = torch.randn(frame.shape, generator=generator, device=x.device) * frame.sqrt() * 0.045
            noise.append(read + shot)
        x = (x + torch.stack(noise)).clamp(0.0, 1.0)
    elif spec["mode"] == "downsample_upsample":
        h, w = x.shape[-2:]
        small = F.interpolate(
            x, size=(h // spec["factor"], w // spec["factor"]), mode="bilinear", align_corners=False, antialias=True
        )
        x = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
    return (x * 255.0).round().clamp(0, 255).byte().permute(0, 2, 3, 1).contiguous()
