"""Video decoding helpers and the model's working-resolution preprocessing."""
from __future__ import annotations

import av
import numpy as np
import torch
import torch.nn.functional as F

WORK_H = 540  # frames with height >= 720 are area-downscaled to this height
LUMA = (0.299, 0.587, 0.114)


def work_size(h: int, w: int) -> tuple[int, int]:
    """Working (height, width) for a source frame size."""
    if h < 720:
        return h, w
    ww = int(round(w * WORK_H / h / 2)) * 2
    return WORK_H, ww


def to_work(rgb: torch.Tensor) -> torch.Tensor:
    """(N,3,H,W) float RGB -> working resolution, area filter (same op used at inference)."""
    h, w = rgb.shape[-2:]
    hh, ww = work_size(h, w)
    if (hh, ww) == (h, w):
        return rgb
    if h % hh == 0 and w % ww == 0 and h // hh == w // ww:
        return F.avg_pool2d(rgb, h // hh)          # same box filter as mode="area", several times faster
    return F.interpolate(rgb, size=(hh, ww), mode="area")


def luma(rgb: torch.Tensor) -> torch.Tensor:
    wgt = torch.tensor(LUMA, dtype=rgb.dtype, device=rgb.device).view(1, 3, 1, 1)
    return (rgb * wgt).sum(1, keepdim=True)


def stream_fps(stream) -> float:
    r = stream.average_rate or stream.guessed_rate
    return float(r)


def iter_frames(path: str, n0: int | None = None, n1: int | None = None, fps: float | None = None, threads: int = 4):
    """Yield (frame_index, rgb uint8 HxWx3) in presentation order.

    frame_index = round(pts * fps); with n0/n1 only indices in [n0, n1) are yielded.
    Segment files keep the original timestamps, so indices agree across encodes of one video.
    """
    c = av.open(str(path))
    s = c.streams.video[0]
    s.codec_context.thread_type = "AUTO"
    s.codec_context.thread_count = threads
    fps = fps or stream_fps(s)
    tb = float(s.time_base)
    try:
        for f in c.decode(s):
            if f.pts is None:
                continue
            n = int(round(f.pts * tb * fps))
            if n0 is not None and n < n0:
                continue
            if n1 is not None and n >= n1:
                break
            yield n, f.to_ndarray(format="rgb24")
    finally:
        c.close()


def frame_to_tensor(rgb: np.ndarray, device="cpu") -> torch.Tensor:
    """HxWx3 uint8 -> (1,3,H,W) float32 0..255"""
    return torch.from_numpy(rgb).to(device).permute(2, 0, 1)[None].float()


def to_work_u8(rgb: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 -> working-resolution HxWx3 uint8.

    Integer factors use OpenCV's box filter (identical to torch 'area' up to rounding and much faster on CPU);
    other factors go through to_work so training sees exactly the inference-time resampling.
    """
    import cv2
    h, w = rgb.shape[:2]
    hh, ww = work_size(h, w)
    if (hh, ww) == (h, w):
        return rgb
    if h % hh == 0 and w % ww == 0 and h // hh == w // ww:
        return cv2.resize(rgb, (ww, hh), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float()
    return to_work(x).round_().clamp_(0, 255).to(torch.uint8)[0].permute(1, 2, 0).contiguous().numpy()
