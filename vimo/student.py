"""The distilled fast tracker: TAPNext++ fine-tuned on real videos with pseudo-labels of the Cosmos tracker.

TAPNext is an online tracker (a recurrent video transformer) that runs at 256 x 256 and processes one frame at a time.
"""

import torch

from .tapnext import TAPNext
from .tracker import PointTracker, resize


class FastTracker(PointTracker):
    """>>> tracker = vimo.load("fast");  tracks, visibility = tracker(video, queries)"""

    size = 256

    def __init__(self, model: TAPNext | None = None):
        super().__init__()
        self.model = model if model is not None else TAPNext(image_size=(self.size, self.size))

    def preprocess(self, video, queries):
        """video [T, H, W, 3] in [0, 255], queries [N, 3] (t, x, y) -> model inputs: [1, T, 256, 256, 3] in [-1, 1]
        and queries [1, N, 3] (t, y, x) in model pixels, plus the (x, y) scale from video to model pixels."""
        height, width = video.shape[1:3]
        scale = queries.new_tensor([self.size / width, self.size / height])
        frames = resize(video, (self.size, self.size)) / 127.5 - 1
        return frames[None], torch.cat([queries[:, :1], (queries[:, 1:] * scale).flip(-1)], dim=-1)[None], scale

    def _track(self, video, queries, dtype: torch.dtype | None = torch.float16):
        """Online: frame by frame, carrying the recurrent state. ``dtype``: autocast precision on CUDA, float16 by
        default (as timed in the paper); None runs in float32 (as the paper's accuracy evaluation)."""
        height, width = video.shape[1:3]
        scale = queries.new_tensor([self.size / width, self.size / height])
        model_queries = torch.cat([queries[:, :1], (queries[:, 1:] * scale).flip(-1)], dim=-1)[None]
        state, tracks, logits = None, [], []
        autocast = dtype is not None and self.device.type == "cuda"
        with torch.autocast(self.device.type, dtype=dtype if autocast else torch.bfloat16, enabled=autocast):
            for t in range(len(video)):  # one frame on the GPU at a time (the video may live on the CPU)
                frame = resize(video[t : t + 1].to(self.device).float(), (self.size, self.size))[None] / 127.5 - 1
                yx, _, visibility, state = self.model(
                    frame, query_points=model_queries if state is None else None, state=state
                )
                tracks.append(yx[0, 0].float().flip(-1) / scale)
                logits.append(visibility[0, 0, :, 0].float())
        return torch.stack(tracks), torch.stack(logits)
