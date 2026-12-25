"""PyTorch versions of the conv/wgrad entry points (same arguments, tensors instead of pointers): the reference in the tests, and what
TrainEngine runs on when a kernel library has not been built. Activations NHWC fp16, weights [Cout][3][3][Cin]."""
import torch
import torch.nn.functional as F

FORCE = set()                                  # names of entry points for which TrainEngine uses these even when the libraries exist


def _nchw(x): return x.float().permute(0, 3, 1, 2)
def _w(w, cout, cin): return w.float().view(cout, 3, 3, cin).permute(0, 3, 1, 2)
def _val(s): return s.t if hasattr(s, "t") and not isinstance(s, torch.Tensor) else s


def _pad(H, W, stride):                        # output_padding that gives back H x W
    return ((H - 1) % stride if stride > 1 else 0, (W - 1) % stride if stride > 1 else 0)


@torch.no_grad()
def dd_conv_fwd(x, y, w, bias, add, relu, N, H, W, Cin, Cout, stride):
    r = F.conv2d(_nchw(x), _w(w, Cout, Cin), bias.float(), stride, 1)
    if add is not None: r = r + _nchw(add)
    y.copy_((r.relu() if relu else r).permute(0, 2, 3, 1))


@torch.no_grad()
def dd_conv_bwd(g, dx, w, mask, add, N, H, W, Cin, Cout, stride):
    r = F.conv_transpose2d(_nchw(g), _w(w, Cout, Cin), None, stride, 1, _pad(H, W, stride)).permute(0, 2, 3, 1)
    if add is not None: r = r + add.float()
    if mask is not None: r = r * (mask > 0)
    dx.copy_(r)


@torch.no_grad()
def dd_conv_wgrad(x, g, dw, db, N, H, W, Cin, Cout, stride, scratch):
    r = torch.nn.grad.conv2d_weight(_nchw(x), (Cout, Cin, 3, 3), _nchw(g), stride, 1)
    dw.copy_(r.permute(0, 2, 3, 1).reshape(-1)); db.copy_(g.float().sum((0, 1, 2)))


def network_input(pool, desc):
    """The batch a descriptor list stands for: x = [A/255, 8(B-A)/255, 8|B-A|/255] in fp32 NCHW."""
    d = desc.long(); f = d[:, 3].view(-1, 1, 1, 1)
    a, b = (pool[d[:, i], :, :, :3].float().permute(0, 3, 1, 2) / 255 for i in (0, 1))
    a, b = torch.where((f & 4) > 0, b, a), torch.where((f & 4) > 0, a, b)
    a, b = (torch.where((f & 1) > 0, t.flip(3), t) for t in (a, b)); a, b = (torch.where((f & 2) > 0, t.flip(2), t) for t in (a, b))
    return a, b


def cell_labels(labels, desc):
    d = desc.long(); f = d[:, 3].view(-1, 1, 1); e = labels[d[:, 2]].float()
    e = torch.where((f & 1) > 0, e.flip(2), e)
    return torch.where((f & 2) > 0, e.flip(1), e)


def _stem_in(pool, desc):
    a, b = network_input(_val(pool), _val(desc)); d = (b - a) * 8
    return torch.cat([a, d, d.abs()], 1).half().float()


@torch.no_grad()
def dd_stem_fwd(pool, desc, y, w, bias, N, H, W, Cout):
    y.copy_(F.conv2d(_stem_in(pool, desc), _w(w, Cout, 9), bias.float(), 2, 1).relu().permute(0, 2, 3, 1))


@torch.no_grad()
def dd_stem_wgrad(pool, desc, g, dw, db, N, H, W, Cout, scratch):
    r = torch.nn.grad.conv2d_weight(_stem_in(pool, desc), (Cout, 9, 3, 3), _nchw(g), 2, 1)
    dw.copy_(r.permute(0, 2, 3, 1).reshape(-1)); db.copy_(g.float().sum((0, 1, 2)))
