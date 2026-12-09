"""torch.hub entry points: torch.hub.load("CompVis/vimo-tracker", "cosmos")."""

dependencies = ["torch", "torchvision", "einops", "numpy", "safetensors", "huggingface_hub", "PIL"]


def cosmos(refine: bool = True, device: str = "cuda"):
    """Cosmos-Predict2.5-2B tracker + refiner (most accurate)."""
    from vimo import load

    return load("cosmos", device=device, refine=refine)


def wan(refine: bool = True, device: str = "cuda"):
    """Wan2.1-T2V-1.3B tracker + refiner."""
    from vimo import load

    return load("wan", device=device, refine=refine)


def fast(device: str = "cuda", compile: bool = False):
    """Distilled TAPNext++ student: online, ~6x faster than cosmos; compile=True about doubles its throughput."""
    from vimo import load

    return load("fast", device=device, compile=compile)
