"""DedupNet: small early-fusion CNN deciding whether frame B shows a change over frame A.

Input: two RGB frames at working resolution (see video.to_work), values 0..1.
Output: frame logit (>0 = changed / keep, <=0 = duplicate) and a stride-16 map of per-cell change logits.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Sequential):
    def __init__(self, cin, cout, k=3, s=1):
        super().__init__(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = ConvBNAct(c, c)
        self.b = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.b(self.a(x)), inplace=True)


class DedupNet(nn.Module):
    def __init__(self, width=(16, 24, 48, 96), blocks=(1, 1, 1), diff_gain=8.0, head=64):
        super().__init__()
        self.diff_gain = diff_gain
        w0, w1, w2, w3 = width
        # input: A (3), signed diff (3), |diff| (3)
        self.stem = nn.Sequential(ConvBNAct(9, w0, 3, 2), ConvBNAct(w0, w1, 3, 2))        # /4
        self.s4 = nn.Sequential(*[Block(w1) for _ in range(blocks[0])])
        self.d8 = ConvBNAct(w1, w2, 3, 2)
        self.s8 = nn.Sequential(*[Block(w2) for _ in range(blocks[1])])
        self.d16 = ConvBNAct(w2, w3, 3, 2)
        self.s16 = nn.Sequential(*[Block(w3) for _ in range(blocks[2])])
        self.cell = nn.Conv2d(w3, 1, 1)
        self.agg = nn.Sequential(nn.Linear(2 * w3 + 2, head), nn.ReLU(inplace=True), nn.Linear(head, 1))

    def features(self, a, b):
        d = (b - a) * self.diff_gain
        x = torch.cat([a, d, d.abs()], 1)
        x = self.s4(self.stem(x))
        x = self.s8(self.d8(x))
        return self.s16(self.d16(x))

    def forward(self, a, b):
        f = self.features(a, b)
        cell = self.cell(f)                                           # (N,1,h,w)
        cm = cell.flatten(1)
        g = torch.cat([f.amax((2, 3)), f.mean((2, 3)), cm.amax(1, keepdim=True), cm.mean(1, keepdim=True)], 1)
        return self.agg(g).squeeze(1), cell


def count_params(m):
    return sum(p.numel() for p in m.parameters())
