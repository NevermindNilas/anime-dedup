"""Inference speed of model variants at 540x960 (PyTorch fp16, channels_last), inside one GPU slice."""
import sys, time, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dedup.model import DedupNet, count_params
from dedup.gpu_gate import Slice
variants = {"w16-24-48-96 b111": ((16, 24, 48, 96), (1, 1, 1)), "w24-32-64-128 b111": ((24, 32, 64, 128), (1, 1, 1)), "w16-32-64-128 b122": ((16, 32, 64, 128), (1, 2, 2)),
            "w24-48-96-192 b122": ((24, 48, 96, 192), (1, 2, 2)), "w32-64-128-256 b122": ((32, 64, 128, 256), (1, 2, 2))}
sl = Slice(); sl.acquire()
try:
    torch.backends.cudnn.benchmark = True
    a = torch.rand(1, 3, 540, 960, device="cuda").half().contiguous(memory_format=torch.channels_last); b = torch.rand_like(a)
    full = torch.rand(1, 3, 1080, 1920, device="cuda").half()
    for name, (w, bl) in variants.items():
        m = DedupNet(w, bl).cuda().half().eval().to(memory_format=torch.channels_last)
        with torch.inference_mode():
            for _ in range(30): m(a, b)
            torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(200): y = m(a, b)[0]
            y.item(); torch.cuda.synchronize(); dt = (time.perf_counter() - t) / 200 * 1000
        print(f"{name:22s} params={count_params(m)/1e3:7.0f}k  {dt:.3f} ms/pair", flush=True)
    with torch.inference_mode():
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(200): w_ = torch.nn.functional.interpolate(full, size=(540, 960), mode="area")
        torch.cuda.synchronize(); print(f"area downscale 1080p->540p: {(time.perf_counter() - t) / 200 * 1000:.3f} ms/frame")
finally:
    sl.release()
