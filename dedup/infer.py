"""Inference wrapper.

    dedup = AnimeDedup("weights/dedupnet.pt")            # one fixed decision, no sensitivity setting
    dedup.is_duplicate(frame_a, frame_b)                 # stateless pair test
    drop = dedup(frame)                                  # stateful: True when `frame` repeats the last kept frame

Frames are (1,3,H,W) or (3,H,W) RGB tensors, float in 0..1 or uint8, at any resolution, on any device.
"""
from __future__ import annotations

import torch

from .model import DedupNet
from .model_v3 import DedupNetV3, fuse
from .video import to_work


class AnimeDedup:
    def __init__(self, weights: str, device: str | torch.device = "cuda", half: bool = True):
        ck = torch.load(weights, map_location="cpu")
        a = ck["args"]
        width, blocks = [tuple(int(x) for x in a[k].split(",")) for k in ("width", "blocks")]
        if a.get("arch") == "v3":                      # dedup/fast.py runs these weights in one CUDA kernel, several times faster
            net = DedupNetV3(width, blocks, head=a["head"], ctx=a["ctx"])
            net.load_state_dict(ck["model"])
            self.model = fuse(net)
        else:
            self.model = DedupNet(width, blocks)
            self.model.load_state_dict(ck["model"])
        self.device = torch.device(device)
        self.half = half and self.device.type == "cuda"
        self.model = self.model.eval().to(self.device).to(memory_format=torch.channels_last)
        if self.half:
            self.model = self.model.half()
        self.ref = None

    def prepare(self, frame: torch.Tensor) -> torch.Tensor:
        """Frame -> working-resolution tensor the network consumes (also the stored reference)."""
        if frame.dim() == 3:
            frame = frame[None]
        frame = frame.to(self.device)[:, :3]
        if frame.is_floating_point():
            x = to_work(frame.float()) * 255.0                 # a new tensor: small float32 frames reach this line as the caller's own memory
        else:
            x = to_work(frame.float())
        # match training, where working-resolution frames are 8-bit
        x = x.round_().clamp_(0, 255).div_(255.0)
        x = x.contiguous(memory_format=torch.channels_last)
        return x.half() if self.half else x

    @torch.inference_mode()
    def logit(self, a: torch.Tensor, b: torch.Tensor) -> float:
        return self.model(a, b)[0].item()

    @torch.inference_mode()
    def is_duplicate(self, frame_a: torch.Tensor, frame_b: torch.Tensor) -> bool:
        return self.logit(self.prepare(frame_a), self.prepare(frame_b)) <= 0.0

    @torch.inference_mode()
    def __call__(self, frame: torch.Tensor) -> bool:
        """True when `frame` is a duplicate of the last kept frame (and should be dropped)."""
        x = self.prepare(frame)
        if self.ref is None or self.ref.shape != x.shape:
            self.ref = x
            return False
        if self.logit(self.ref, x) <= 0.0:
            return True
        self.ref = x
        return False

    def reset(self):
        self.ref = None
