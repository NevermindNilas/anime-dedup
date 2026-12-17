"""Re-implementations of existing duplicate-frame detectors as pair scores.

Every function takes two frames a (reference / previous) and b (current) as (1,3,H,W) float RGB in 0..255
at the native decode resolution and returns a float. BASELINES maps a name to
(score_fn, default_threshold, direction): direction "le" means duplicate when score <= threshold,
"ge" means duplicate when score >= threshold. Binary detectors return 1.0 (duplicate) / 0.0 with ("ge", 0.5).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_LW = (0.299, 0.587, 0.114)


def _luma(x):
    w = torch.tensor(_LW, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x * w).sum(1, keepdim=True)


def _yuv709(x):
    """Approximate 8-bit limited-range BT.709 planes (Y full-res, U/V 2x2 subsampled), what plane-based filters see."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    u = (b - y) / 1.8556; v = (r - y) / 1.5748
    yl = (y * 219 / 255 + 16).round()
    ul = F.avg_pool2d(u * 224 / 255 + 128, 2).round(); vl = F.avg_pool2d(v * 224 / 255 + 128, 2).round()
    return yl, ul, vl


def _gauss(ks=11, sigma=1.5, device="cpu", dtype=torch.float32):
    g = torch.arange(ks, device=device, dtype=dtype) - ks // 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    return g


def ssim(a, b, data_range=255.0, ks=11, sigma=1.5):
    """Standard Gaussian-window SSIM (Wang et al.), mean over channels and positions."""
    C = a.shape[1]
    g = _gauss(ks, sigma, a.device, a.dtype)
    def blur(x):
        x = F.conv2d(x, g.view(1, 1, ks, 1).expand(C, 1, ks, 1), groups=C)
        return F.conv2d(x, g.view(1, 1, 1, ks).expand(C, 1, 1, ks), groups=C)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu_a, mu_b = blur(a), blur(b)
    saa = blur(a * a) - mu_a * mu_a; sbb = blur(b * b) - mu_b * mu_b; sab = blur(a * b) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a * mu_a + mu_b * mu_b + c1) * (saa + sbb + c2))
    return m.mean().item()


# ---- TheAnimeScripter ---------------------------------------------------------------------------
def tas_block(a, b, block=32):
    la, lb = _luma(a), _luma(b)
    h, w = la.shape[-2:]
    k = max(2, round(block * h / 1080))
    grid = (-(-h // k), -(-w // k))
    ch = (lb - la).abs()
    if k >= 8:
        ch = F.avg_pool2d(ch, 4, 4, ceil_mode=True)
    return F.adaptive_avg_pool2d(ch, grid).amax().item()


def _rs(x, size, mode="bilinear"):
    return F.interpolate(x, size=size, mode=mode, align_corners=False if mode != "nearest" else None)


def tas_ssim224(a, b):
    return ssim(_rs(a, (224, 224)), _rs(b, (224, 224)))


def tas_mse224(a, b):
    return ((_rs(a, (224, 224)) - _rs(b, (224, 224))) ** 2).mean().item()


def max_pixel_diff(a, b):
    return (a - b).abs().amax().item()


def tas_ssim_guard(a, b):
    """TAS ssim 0.965 + PixelDiffGuard(40): binary."""
    return float(tas_ssim224(a, b) >= 0.965 and max_pixel_diff(a, b) <= 40.5)


# ---- FFmpeg mpdecimate ----------------------------------------------------------------------------
def _mpdecimate_plane(pa, pb, hi, lo, frac):
    h, w = pa.shape[-2:]
    t = int((w // 16) * (h // 16) * frac)
    d = (pa - pb).abs()
    sad = F.avg_pool2d(d, 8, 4) * 64          # 8x8 windows, stride 4: positions y=0,4,..  x=0,4,..
    sad = sad[..., :, 2:]                       # x starts at 8
    if (sad > hi).any():
        return True
    return int((sad > lo).sum().item()) > t


def mpdecimate(a, b, hi=768, lo=320, frac=0.33):
    """1.0 = similar (would be dropped), 0.0 = different."""
    pa, pb = _yuv709(a), _yuv709(b)
    for x, y in zip(pa, pb):
        if _mpdecimate_plane(x, y, hi, lo, frac):
            return 0.0
    return 1.0


def mpdecimate_max_sad(a, b):
    """Continuous variant: largest 8x8 SAD over the planes (for threshold sweeps of the hi test)."""
    pa, pb = _yuv709(a), _yuv709(b)
    return max((F.avg_pool2d((x - y).abs(), 8, 4) * 64).amax().item() for x, y in zip(pa, pb))


# ---- VDecimate / decimate / TDecimate / Dup metric ------------------------------------------------
def vdecimate_pct(a, b, block=32):
    """maxbdiff as % of the maximum block change (255*block*block); chroma SAD is added into the luma blocks."""
    ya, ua, va = _yuv709(a); yb, ub, vb = _yuv709(b)
    hb = block // 2
    s = F.avg_pool2d((ya - yb).abs(), hb, hb, ceil_mode=True, divisor_override=1)
    c = F.avg_pool2d((ua - ub).abs() + (va - vb).abs(), hb // 2, hb // 2, ceil_mode=True, divisor_override=1)
    hh, ww = min(s.shape[-2], c.shape[-2]), min(s.shape[-1], c.shape[-1])
    s = s[..., :hh, :ww] + c[..., :hh, :ww]
    blk = F.avg_pool2d(s, 2, 1, divisor_override=1)
    return blk.amax().item() / (255.0 * block * block) * 100.0


# ---- freezedetect ---------------------------------------------------------------------------------
def freezedetect_mafd(a, b):
    pa, pb = _yuv709(a), _yuv709(b)
    sad = sum((x - y).abs().sum().item() for x, y in zip(pa, pb))
    cnt = sum(x.numel() for x in pa)
    return sad / cnt / 256.0


# ---- RIFE -----------------------------------------------------------------------------------------
def rife_ssim32(a, b):
    return ssim(_rs(a, (32, 32)) / 255.0, _rs(b, (32, 32)) / 255.0, data_range=1.0)


def psnr_y_512(a, b):
    h, w = a.shape[-2:]
    size = (min(h, 512), min(w, 512))
    ya = _yuv709(_rs(a, size, "bicubic").clamp(0, 255))[0]; yb = _yuv709(_rs(b, size, "bicubic").clamp(0, 255))[0]
    mse = ((ya - yb) ** 2).mean().item()
    return 100.0 if mse <= 1e-10 else min(100.0, 10 * math.log10(255.0 ** 2 / mse))


# ---- DDFI -----------------------------------------------------------------------------------------
def ddfi(a, b):
    h, w = a.shape[-2:]
    size = (h // 4 * 2, w // 4 * 2)
    ya, yb = _luma(_rs(a, size)), _luma(_rs(b, size))
    s = ssim(ya, yb)
    return float(s >= 0.999 and max_pixel_diff(a, b) <= 40.0)


def ssim_half_luma(a, b):
    h, w = a.shape[-2:]
    size = (h // 4 * 2, w // 4 * 2)
    return ssim(_luma(_rs(a, size)), _luma(_rs(b, size)))


# ---- Eisai (Chen et al. ECCV 2022) linear Lab classifier -----------------------------------------
def _rgb_to_lab(x):
    x = (x / 255.0).clamp(0, 1)
    lin = torch.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
    X = 0.412453 * r + 0.357580 * g + 0.180423 * b
    Y = 0.212671 * r + 0.715160 * g + 0.072169 * b
    Z = 0.019334 * r + 0.119193 * g + 0.950227 * b
    xyz = torch.cat([X / 0.95047, Y, Z / 1.08883], 1)
    f = torch.where(xyz > 0.008856, xyz.clamp_min(1e-8) ** (1 / 3), 7.787 * xyz + 4.0 / 29.0)
    L = 116 * f[:, 1:2] - 16; A = 500 * (f[:, 0:1] - f[:, 1:2]); B = 200 * (f[:, 1:2] - f[:, 2:3])
    return torch.cat([L, A, B], 1)


def eisai_lab(a, b):
    """Decision value; duplicate when > 0."""
    la = _rgb_to_lab(_rs(a, (360, 640))); lb = _rgb_to_lab(_rs(b, (360, 640)))
    d = (la - lb).norm(dim=1)
    return (-2.15927968008257 * d.mean() - 0.20383991277453878 * d.amax() + 4.087916207710239).item()


# ---- generic metrics ------------------------------------------------------------------------------
def psnr_full(a, b):
    mse = ((a - b) ** 2).mean().item()
    return 100.0 if mse <= 1e-10 else min(100.0, 10 * math.log10(255.0 ** 2 / mse))


def mse_full(a, b):
    return ((a - b) ** 2).mean().item()


def mad_full(a, b):
    return (a - b).abs().mean().item()


def ssim_full(a, b):
    return ssim(_luma(a), _luma(b))


def fuzz_pct(a, b):
    """ImageMagick-style Fuzz distortion as percent: sqrt(mean squared normalised channel difference) * 100."""
    return math.sqrt(((a - b) ** 2).mean().item()) / 255.0 * 100.0


def _dct_matrix(n, device):
    k = torch.arange(n, device=device).float()
    m = torch.cos(math.pi * (2 * k[None] + 1) * k[:, None] / (2 * n))
    m[0] /= math.sqrt(2)
    return m * math.sqrt(2 / n)


def phash_dist(a, b, hash_size=8, highfreq=4):
    """Hamming distance of imagehash-style pHash (64 bits)."""
    n = hash_size * highfreq
    D = _dct_matrix(n, a.device)
    def h(x):
        g = F.interpolate(_luma(x), size=(n, n), mode="bilinear", antialias=True, align_corners=False)[0, 0]
        c = (D @ g @ D.T)[:hash_size, :hash_size]
        return c > c.median()
    return int((h(a) != h(b)).sum().item())


def dhash_dist(a, b, hash_size=8):
    def h(x):
        g = F.interpolate(_luma(x), size=(hash_size, hash_size + 1), mode="bilinear", antialias=True, align_corners=False)[0, 0]
        return g[:, 1:] > g[:, :-1]
    return int((h(a) != h(b)).sum().item())


def hist_corr(a, b, bins=128):
    """Histogram correlation of luma (PySceneDetect HistogramDetector style)."""
    ha = torch.histc(_luma(a), bins, 0, 255); hb = torch.histc(_luma(b), bins, 0, 255)
    ha = ha - ha.mean(); hb = hb - hb.mean()
    return (ha * hb).sum().item() / (ha.norm().item() * hb.norm().item() + 1e-12)


BASELINES = {
    # name: (fn, default threshold, direction)
    "tas_block": (tas_block, 5.0, "le"),
    "tas_ssim224": (tas_ssim224, 0.965, "ge"),
    "tas_mse224": (tas_mse224, 35.0, "le"),
    "tas_ssim224_guard40": (tas_ssim_guard, 0.5, "ge"),
    "mpdecimate": (mpdecimate, 0.5, "ge"),
    "mpdecimate_max_sad": (mpdecimate_max_sad, 768.0, "le"),
    "vdecimate_pct": (vdecimate_pct, 1.1, "le"),
    "freezedetect_mafd": (freezedetect_mafd, 0.001, "le"),
    "rife_ssim32": (rife_ssim32, 0.996, "ge"),
    "rife_ncnn_psnr512": (psnr_y_512, 60.0, "ge"),
    "ddfi": (ddfi, 0.5, "ge"),
    "ssim_half_luma": (ssim_half_luma, 0.999, "ge"),
    "eisai_lab": (eisai_lab, 0.0, "ge"),
    "ssim_full": (ssim_full, 0.95, "ge"),
    "psnr_full": (psnr_full, 40.0, "ge"),
    "mse_full": (mse_full, 10.0, "le"),
    "mad_full": (mad_full, 1.0, "le"),
    "max_pixel_diff": (max_pixel_diff, 40.0, "le"),
    "flowframes_fuzz": (fuzz_pct, 2.0, "le"),
    "phash_dist": (phash_dist, 0.0, "le"),
    "dhash_dist": (dhash_dist, 0.0, "le"),
    "hist_corr": (hist_corr, 0.999, "ge"),
}
