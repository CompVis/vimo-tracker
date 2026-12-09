"""Reading and writing videos, drawing tracks."""

import colorsys

import numpy as np
from PIL import Image, ImageDraw


def read_video(path: str, max_frames: int | None = None) -> np.ndarray:
    """RGB frames [T, H, W, 3] uint8 of a video file, decoded with PyAV (`av`) or, if missing, OpenCV (`cv2`)."""
    frames = []
    try:
        import av
    except ImportError:
        av = None
    if av is not None:
        with av.open(str(path)) as container:
            for frame in container.decode(video=0):
                frames.append(frame.to_ndarray(format="rgb24"))
                if max_frames and len(frames) == max_frames:
                    break
        return np.stack(frames)
    try:
        import cv2
    except ImportError:
        raise ImportError("Reading videos needs PyAV or OpenCV: pip install av") from None
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video {path}")
    while not (max_frames and len(frames) == max_frames):
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    return np.stack(frames)


def write_video(path: str, frames: np.ndarray, fps: float = 24) -> None:
    """Write RGB frames [T, H, W, 3] uint8 as an H.264 mp4 (requires `av`)."""
    import av

    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=round(fps))
        stream.width, stream.height = frames.shape[2] // 2 * 2, frames.shape[1] // 2 * 2
        stream.pix_fmt = "yuv420p"
        for image in frames[:, : stream.height, : stream.width]:
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def track_colors(queries: np.ndarray) -> np.ndarray:
    """A color per track from the rainbow, ordered by the query's x then y position."""
    order = np.lexsort((queries[:, 2], queries[:, 1]))
    hues = np.empty(len(queries))
    hues[order] = np.linspace(0, 0.85, len(queries))
    return (np.array([colorsys.hsv_to_rgb(h, 0.9, 1.0) for h in hues]) * 255).astype(np.uint8)


def draw_tracks(video, tracks, visible, queries=None, trail: int = 8, radius: float | None = None, dim: float = 0.7):
    """Overlay tracks on a video: video [T, H, W, 3] uint8, tracks [T, N, 2] (x, y), visible [T, N]. Visible points are
    drawn as filled dots with a trail; occluded points as hollow circles. With ``queries`` [N, 3] (t, x, y), a point
    appears at its query frame. ``dim`` darkens the video."""
    video, tracks, visible = (np.asarray(v) for v in (video, tracks, visible))
    frames, height, width = video.shape[:3]
    start = np.asarray(queries)[:, 0] if queries is not None else np.zeros(tracks.shape[1])
    radius = radius or max(2.0, min(height, width) / 160)
    colors = track_colors(np.asarray(queries) if queries is not None else np.c_[np.zeros(len(tracks[0])), tracks[0]])
    out = []
    for t in range(frames):
        image = Image.fromarray((video[t].astype(np.float32) * dim).astype(np.uint8))
        draw = ImageDraw.Draw(image)
        for s in range(max(0, t - trail), t):
            for n in np.flatnonzero(visible[s] & visible[s + 1]):
                draw.line(
                    [tuple(tracks[s, n]), tuple(tracks[s + 1, n])], fill=tuple(colors[n]), width=max(1, int(radius / 2))
                )
        for n in np.flatnonzero(start <= t):
            x, y = tracks[t, n]
            box = [x - radius, y - radius, x + radius, y + radius]
            if visible[t, n]:
                draw.ellipse(box, fill=tuple(colors[n]))
            else:
                draw.ellipse(box, outline=tuple(colors[n]))
        out.append(np.asarray(image))
    return np.stack(out)
