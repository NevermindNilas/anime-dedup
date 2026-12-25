"""DedupNet v3: normalization-free early-fusion CNN deciding whether frame B shows a change over frame A.

Same inputs and outputs as v2 (dedup/model.py), but no BatchNorm: every convolution standardizes its weights
(zero mean, unit variance per output channel, times a learned gain), so training needs no second pass over the
activations, train and eval compute the same function, and a layer is exactly conv + bias + ReLU for the kernels.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

GAMMA = 1.7139588594436646                    # sqrt(2 / (1 - 1/pi)): keeps unit variance through a ReLU


class WSConv(nn.Module):
    """3x3 convolution with scaled weight standardization; weight_eff = gain * GAMMA * (w - mean) / (std * sqrt(fan_in))."""

    def __init__(self, cin, cout, stride=1, gain=1.0):
        super().__init__()
        self.stride = stride
        # the scale of w does not change the function, only how fast AdamW can turn it: use the usual He scale
        self.weight = nn.Parameter(torch.randn(cout, cin, 3, 3) * (2.0 / (9 * cin)) ** 0.5)
        self.gain = nn.Parameter(torch.full((cout,), float(gain)))
        self.bias = nn.Parameter(torch.zeros(cout))

    def effective(self):
        w = self.weight
        fan = w[0].numel()
        var, mean = torch.var_mean(w, dim=(1, 2, 3), keepdim=True, unbiased=False)
        return (w - mean) * (self.gain.view(-1, 1, 1, 1) * GAMMA * torch.rsqrt(var * fan + 1e-8))

    def forward(self, x):
        return F.conv2d(x, self.effective().to(x.dtype), self.bias.to(x.dtype), self.stride, 1)


class Block(nn.Module):
    def __init__(self, c, gain2=0.2):
        super().__init__()
        self.a = WSConv(c, c)
        self.b = WSConv(c, c, gain=gain2)

    def forward(self, x):
        return F.relu(x + self.b(F.relu(self.a(x))))


class DedupNetV3(nn.Module):
    def __init__(self, width=(16, 32, 64, 128), blocks=(1, 2, 2), head=64, ctx=True, diff_gain=8.0):
        super().__init__()
        self.width, self.blocks, self.diff_gain = tuple(width), tuple(blocks), diff_gain
        w0, w1, w2, w3 = width
        self.c1, self.c2 = WSConv(9, w0, 2), WSConv(w0, w1, 2)
        self.s4 = nn.Sequential(*[Block(w1) for _ in range(blocks[0])])
        self.d8 = WSConv(w1, w2, 2)
        self.s8 = nn.Sequential(*[Block(w2) for _ in range(blocks[1])])
        self.d16 = WSConv(w2, w3, 2)
        self.s16 = nn.Sequential(*[Block(w3) for _ in range(blocks[2])])
        # frame context: the mean features say how noisy the encode is; they shift every cell before the maximum is taken
        self.ctx = nn.Linear(w3, w3) if ctx else None
        if ctx:
            nn.init.zeros_(self.ctx.weight); nn.init.zeros_(self.ctx.bias)
        self.cell = nn.Conv2d(w3, 1, 1)
        self.fc1, self.fc2 = nn.Linear(2 * w3 + 2, head), nn.Linear(head, 1)

    def features(self, a, b):
        d = (b - a) * self.diff_gain
        x = torch.cat([a, d, d.abs()], 1)
        x = F.relu(self.c2(F.relu(self.c1(x))))
        x = self.s4(x)
        x = self.s8(F.relu(self.d8(x)))
        return self.s16(F.relu(self.d16(x)))

    def forward(self, a, b):
        f = self.features(a, b)
        m = f.mean((2, 3))
        if self.ctx is not None:
            f = F.relu(f + self.ctx(m)[:, :, None, None])
        cell = self.cell(f)
        cm = cell.flatten(1)
        g = torch.cat([f.amax((2, 3)), m, cm.amax(1, keepdim=True), cm.mean(1, keepdim=True)], 1)
        return self.fc2(F.relu(self.fc1(g))).squeeze(1), cell


def fuse(model):
    """The same network with plain nn.Conv2d layers (weight standardization folded in): for fp16, ONNX and other runtimes."""
    def swap(m):
        for name, c in m.named_children():
            if isinstance(c, WSConv):
                k = nn.Conv2d(c.weight.shape[1], c.weight.shape[0], 3, c.stride, 1)
                k.weight.data, k.bias.data = c.effective().detach().clone(), c.bias.detach().clone()
                setattr(m, name, k)
            else:
                swap(c)
        return m
    return swap(copy.deepcopy(model)).eval()


def macs(width, blocks, h=540, w=960):
    """Multiply-accumulates of the convolutions for one frame pair, in millions."""
    w0, w1, w2, w3 = width
    s = lambda k: -(-h // k) * -(-w // k)
    t = 9 * w0 * s(2) + w0 * w1 * s(4) + 2 * blocks[0] * w1 * w1 * s(4) + w1 * w2 * s(8) + 2 * blocks[1] * w2 * w2 * s(8) + w2 * w3 * s(16) + 2 * blocks[2] * w3 * w3 * s(16)
    return t * 9 / 1e6
