"""DedupNet v3 as one CUDA kernel: same interface as dedup.infer.AnimeDedup, a fraction of the latency.

    dedup = FastDedup("weights/dedupnet_v3.pt")
    drop = dedup(frame)                       # True when `frame` repeats the last kept frame
    dedup.is_duplicate(frame_a, frame_b)      # stateless pair test

    dedup.submit(frame); ...; dedup.result()  # queue frames without waiting; results come back in order

Frames are (1,3,H,W), (3,H,W) or (H,W,3) RGB tensors at any resolution, uint8 or fp16/fp32 in 0..1. The work is queued on
the current CUDA stream, so frames that were just produced on that stream need no synchronization.
Build the library once with `cuda/build.sh infer`.
"""
from __future__ import annotations

import ctypes
import os
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .model_v3 import DedupNetV3, fuse
from .video import work_size

_LIB = Path(os.environ.get("DD_INFER_LIB") or Path(__file__).resolve().parents[1] / "cuda" / "lib" / "libdd_infer.so")
_DTYPE = {torch.uint8: 0, torch.float16: 1, torch.float32: 2}
_lib = None


def _load():
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(str(_LIB))
        vp, i, u, ll, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_longlong, ctypes.c_float
        lib.dd_infer_net.restype = vp
        lib.dd_infer_net.argtypes = [vp, vp, i, i, f, vp, ll]
        lib.dd_infer_net_free.argtypes = [vp]
        lib.dd_infer_plan.restype = vp
        lib.dd_infer_plan.argtypes = [vp, i, i, vp]
        lib.dd_infer_plan_free.argtypes = [vp]
        lib.dd_infer_run.argtypes = [vp, vp, ll, ll, i, i, i, i, i, i, i, u, vp]
        lib.dd_infer_run.restype = None
        lib.dd_infer_wait.argtypes = [vp, u]
        lib.dd_infer_wait.restype = f
        lib.dd_infer_ready.argtypes = [vp, u]
        lib.dd_infer_buffer.argtypes = [vp, i, vp]
        lib.dd_infer_buffer.restype = vp
        lib.dd_infer_read.argtypes = [vp, vp, ll]
        lib.dd_infer_ref.argtypes = [vp]
        lib.dd_infer_info.argtypes = [vp, vp]
        _lib = lib
    return _lib


def pack(model: DedupNetV3) -> np.ndarray:
    """All parameters in the order the kernel library expects, weight standardization folded in."""
    out = []

    def conv(m):
        w = m.effective() if hasattr(m, "effective") else m.weight               # plain convolutions: the .pth release file
        out.append(w.permute(0, 2, 3, 1).reshape(-1))
        out.append(m.bias)

    with torch.no_grad():
        conv(model.c1), conv(model.c2)
        for down, stage in ((None, model.s4), (model.d8, model.s8), (model.d16, model.s16)):
            if down is not None:
                conv(down)
            for blk in stage:
                conv(blk.a), conv(blk.b)
        if model.ctx is not None:
            out += [model.ctx.weight, model.ctx.bias]
        out += [model.cell.weight, model.cell.bias, model.fc1.weight, model.fc1.bias, model.fc2.weight, model.fc2.bias]
        return torch.cat([t.detach().reshape(-1).float().cpu() for t in out]).numpy().astype(np.float32, copy=True)


def load_model(weights) -> DedupNetV3:
    """A DedupNetV3, a checkpoint {"model", "args"}, a bare state dict, or the path of either -> DedupNetV3 on the CPU."""
    if isinstance(weights, DedupNetV3):
        return weights
    ck = torch.load(weights, map_location="cpu") if isinstance(weights, (str, Path)) else weights
    sd = ck.get("ema") or ck.get("model") or ck if isinstance(ck, dict) else ck
    n = lambda s: len({k.split(".")[1] for k in sd if k.startswith(s + ".")})
    width = tuple(sd[k + ".bias"].numel() for k in ("c1", "c2", "d8", "d16"))
    args = ck.get("args", {}) if isinstance(ck.get("args", {}), dict) else {}
    model = DedupNetV3(width, (n("s4"), n("s8"), n("s16")), sd["fc1.bias"].numel(), "ctx.weight" in sd, float(args.get("diff_gain", 8.0)))
    if "c1.gain" not in sd:
        model = fuse(model)
    model.load_state_dict(sd)
    return model.eval()


class _Plan:
    def __init__(self, owner, h, w, tiles=None):
        self.lib = owner.lib
        t = (ctypes.c_int * (2 * len(tiles)))(*[x for p in tiles for x in p]) if tiles else None
        self.p = self.lib.dd_infer_plan(owner.net, h, w, t)
        if not self.p:
            raise RuntimeError(f"no plan for {h}x{w}")

    def close(self):
        if self.p:
            self.lib.dd_infer_plan_free(self.p)
            self.p = None


class FastDedup:
    def __init__(self, weights, device: str | torch.device = "cuda"):
        self.lib = _load()
        self.device = torch.device(device)
        if self.device.index is not None:
            torch.cuda.set_device(self.device)
        torch.zeros(1, device=self.device)                       # the CUDA context
        model = load_model(weights)
        p = pack(model)
        w, b = (ctypes.c_int * 4)(*model.width), (ctypes.c_int * 3)(*model.blocks)
        self.net = self.lib.dd_infer_net(w, b, model.fc1.out_features, int(model.ctx is not None), model.diff_gain, p.ctypes.data, p.size)
        if not self.net:
            raise RuntimeError("unsupported network")
        self.plans = {}
        self.plan = None                                         # plan of the current sequence
        self.shape = None
        self.has_ref = False
        self.seq = 0
        self.stream = None                                       # of the latest call
        self.pending = deque()

    # ---- plumbing
    def _plan_for(self, h, w):
        k = work_size(h, w)
        p = self.plans.get(k)
        if p is None:
            if not self.net:
                raise RuntimeError("the detector is closed")
            p = self.plans[k] = _Plan(self, *k)
        return p

    def _describe(self, frame):
        """-> keyword-free argument tuple (pointer, channel / row / pixel stride, H, W, dtype) and the tensor to keep alive."""
        if frame.device.type != "cuda":
            frame = frame.to(self.device, non_blocking=True)
        dt = _DTYPE.get(frame.dtype)
        if dt is None:
            frame, dt = frame.float(), 2
        s, st = frame.shape, frame.stride()
        if len(s) == 4:
            s, st = s[1:], st[1:]
        if s[0] in (3, 4) and s[2] not in (3, 4) or s[2] < 3:
            return (frame.data_ptr(), st[0], st[1], st[2], s[1], s[2], dt), frame
        return (frame.data_ptr(), st[2], st[0], st[1], s[0], s[1], dt), frame

    def _launch(self, plan, desc, dst, ref, net):
        seq = (self.seq + 1) & 0xffffffff or 1
        stream = torch.cuda.current_stream()
        if self.pending:
            if (seq - self.pending[0][1]) & 0xffffffff >= 256:   # its place in the ring of 256 results would be reused
                raise RuntimeError("too many calls since the oldest submitted frame: collect it with result() first")
            if stream != self.stream:                            # open calls share the plan's buffers and reference: keep their order
                stream.wait_stream(self.stream)
        self.seq, self.stream = seq, stream
        self.lib.dd_infer_run(plan.p, *desc, dst, ref, net, seq, stream.cuda_stream)
        return seq

    # ---- pipelined interface
    def submit(self, frame: torch.Tensor):
        """Queue one frame. The kernel itself updates the reference, so the next frame can follow immediately (at most 255 open)."""
        if len(self.pending) >= 255:
            raise RuntimeError("too many frames without result()")
        desc, frame = self._describe(frame)
        shape = desc[4:6]
        if shape != self.shape:
            plan = self._plan_for(*shape)
            if plan is not self.plan:
                self.plan, self.has_ref = plan, False
            self.shape = shape
        net = self.has_ref
        self.pending.append((self.plan, self._launch(self.plan, desc, -1, -1, int(net)), net))
        self.has_ref = True

    def result(self) -> bool:
        """Decision for the oldest submitted frame: True when it repeats the last kept frame."""
        plan, seq, net = self.pending.popleft()
        logit = self.lib.dd_infer_wait(plan.p, seq)
        if logit != logit:
            raise RuntimeError("the kernel did not answer")
        self.last_logit = logit
        return logit <= 0.0

    # ---- AnimeDedup interface
    def __call__(self, frame: torch.Tensor) -> bool:
        if self.pending:
            raise RuntimeError("collect the submitted frames with result() first")
        self.submit(frame)
        return self.result()

    def logit(self, frame_a: torch.Tensor, frame_b: torch.Tensor) -> float:
        da, frame_a = self._describe(frame_a)
        db, frame_b = self._describe(frame_b)
        plan = self._plan_for(*da[4:6])
        if plan is not self._plan_for(*db[4:6]):
            raise ValueError("frames of different sizes")
        self._launch(plan, da, 2, 2, 0)
        logit = self.lib.dd_infer_wait(plan.p, self._launch(plan, db, 3, 2, 1))
        if logit != logit:
            raise RuntimeError("the kernel did not answer")
        return logit

    def is_duplicate(self, frame_a: torch.Tensor, frame_b: torch.Tensor) -> bool:
        return self.logit(frame_a, frame_b) <= 0.0

    def reset(self):
        self.has_ref = False

    # ---- for tests
    def buffer(self, what: int, plan=None) -> torch.Tensor:
        """Copy of a device buffer: 0..3 frame slots (H,W,4 uint8), 4 cell map, 5 features (H,W,C fp16), 16+i output of layer i."""
        plan = plan or self.plan
        d = (ctypes.c_int * 3)()
        ptr = self.lib.dd_infer_buffer(plan.p, what, d)
        dt = np.uint8 if what < 4 else np.float32 if what == 4 else np.float16
        n = d[0] * d[1] * d[2]
        out = torch.empty(n, dtype={np.uint8: torch.uint8, np.float32: torch.float32, np.float16: torch.float16}[dt])
        self.lib.dd_infer_read(ptr, out.data_ptr(), n * out.element_size())
        return out.view(d[0], d[1], d[2])

    def info(self, plan=None):
        o = (ctypes.c_int * (8 * 40))()
        n = self.lib.dd_infer_info((plan or self.plan).p, o)
        return [tuple(o[8 * i:8 * i + 8]) for i in range(n)]

    def close(self):
        for p in self.plans.values():
            p.close()
        self.plans = {}
        self.pending.clear()
        self.plan = None
        self.shape = None
        if self.net:
            self.lib.dd_infer_net_free(self.net)
            self.net = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
