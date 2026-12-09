"""Pretrained weights."""

import os

import torch
from safetensors.torch import load_file

from .model import VideoTracker
from .refiner import TrackRefiner
from .student import FastTracker
from .tracker import Tracker

HF_REPO = "CompVis/vimo-tracker"
HF_REVISION = "v0.1.0"  # tag of the weights this code was released with
MODELS = {
    # name: (backbone, tracker weights, refiner weights)
    "cosmos": ("cosmos", "tracker_cosmos.safetensors", "refiner_cosmos.safetensors"),
    "wan": ("wan", "tracker_wan.safetensors", "refiner_wan.safetensors"),
}
STUDENT = "student_tapnextpp.safetensors"


def weight_file(filename: str) -> str:
    """Local copy of a weight file: from $VIMO_WEIGHTS if set, otherwise downloaded from the Hugging Face Hub (at the
    pinned revision)."""
    local = os.environ.get("VIMO_WEIGHTS")
    if local:
        return os.path.join(local, filename)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(HF_REPO, filename, revision=HF_REVISION)


def load_video_tracker(backbone: str, path: str, device="cuda") -> VideoTracker:
    with torch.device(device):
        model = VideoTracker(backbone)
    # The DiT matrices run in bf16 under autocast; keeping them in bf16 halves the memory.
    for module in model.dit.blocks.modules():
        if isinstance(module, torch.nn.Linear):
            module.weight.data = module.weight.data.bfloat16()
    if backbone == "cosmos":  # the Cosmos tracker runs its VAE in bf16 (the Wan tracker under bf16 autocast)
        for p in model.vae.parameters():
            p.data = p.data.bfloat16()
    model.load_state_dict(load_file(path, device=str(device)))
    return model.eval()


def load_refiner(path: str, device="cuda") -> TrackRefiner:
    with torch.device(device):
        refiner = TrackRefiner()
    refiner.load_state_dict(load_file(path, device=str(device)))
    return refiner.eval()


def load(name: str = "cosmos", device="cuda", refine: bool = True, compile: bool = False):
    """Load a pretrained tracker.

    "cosmos": Cosmos-Predict2.5-2B tracker + refiner (most accurate); "wan": Wan2.1-T2V-1.3B tracker + refiner;
    "fast": the distilled TAPNext++ student (195M parameters, online, ~6x faster than "cosmos").
    compile ("fast" only): torch.compile each of its transformer blocks, which about doubles its throughput (the
    paper's ~80 fps on an RTX 4090); the first frames are slower while it compiles.
    """
    if name == "fast":
        with torch.device(device):
            student = FastTracker()
        student.model.load_state_dict(load_file(weight_file(STUDENT), device=str(device)))
        if compile:  # regional compilation, as timed in the paper: every block of each homogeneous ModuleList
            for blocks in student.model.modules():
                if isinstance(blocks, torch.nn.ModuleList) and len(blocks) > 1 and len({type(b) for b in blocks}) == 1:
                    for block in blocks:
                        block.compile()
        return student.eval()
    backbone, tracker_file, refiner_file = MODELS[name]
    model = load_video_tracker(backbone, weight_file(tracker_file), device)
    refiner = load_refiner(weight_file(refiner_file), device) if refine else None
    return Tracker(model, refiner)
