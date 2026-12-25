"""Release files of a v3 checkpoint: <out>.pt (weights and arguments), <out>.pth (plain state dict of ordinary convolutions), <out>.onnx.

usage: export_v3.py runs/<name>/final.pt weights/dedupnet_v3 [--offset 0.0]    offset: calibration added to the logit, folded into the last bias
"""
import argparse, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dedup.model_v3 import DedupNetV3, fuse
ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("out"); ap.add_argument("--offset", type=float, default=0.0); ap.add_argument("--note", default="")
a = ap.parse_args(); ck = torch.load(a.ckpt, map_location="cpu"); m = ck["args"]; w, b = [tuple(int(x) for x in m[k].split(",")) for k in ("width", "blocks")]
def build(sd): n = DedupNetV3(w, b, head=m["head"], ctx=m["ctx"]); n.load_state_dict(sd); return n.eval()
old = build(ck["model"]); sd = {k: v.clone() for k, v in ck["model"].items()}; sd["fc2.bias"] += a.offset; net = build(sd); plain = fuse(net)
torch.save(dict(model=sd, args=m, step=ck.get("step"), calibration=dict(offset=a.offset, note=a.note)), a.out + ".pt"); torch.save(plain.state_dict(), a.out + ".pth")
class Wrap(torch.nn.Module):
    def __init__(s, n): super().__init__(); s.n = n
    def forward(s, ref, cur): return s.n(ref, cur)[0]
torch.manual_seed(0); x = torch.rand(2, 3, 540, 960); y = (x + 0.02 * torch.randn_like(x)).clamp(0, 1)
torch.onnx.export(Wrap(plain), (x, y), a.out + ".onnx", input_names=["ref", "cur"], output_names=["logit"], opset_version=17, dynamic_axes={k: {0: "n", 2: "h", 3: "w"} for k in ("ref", "cur")} | {"logit": {0: "n"}}, dynamo=False)
with torch.no_grad(): r = old(x, y)[0] + a.offset; print("calibrated", (net(x, y)[0] - r).abs().max().item(), "plain convolutions", (plain(x, y)[0] - r).abs().max().item(), "logits", r.tolist())
try:
    import onnxruntime as ort
    s = ort.InferenceSession(a.out + ".onnx", providers=["CPUExecutionProvider"]); q = x[:1, :, :480, :854], y[:1, :, :480, :854]
    print("onnx", np.abs(s.run(None, {"ref": x.numpy(), "cur": y.numpy()})[0] - r.numpy()).max(), "other size", np.abs(s.run(None, {"ref": q[0].numpy(), "cur": q[1].numpy()})[0] - plain(*q)[0].detach().numpy()).max())
except ImportError: print("onnxruntime is not installed: the ONNX file was not checked")
for e in (".pt", ".pth", ".onnx"): print(a.out + e, Path(a.out + e).stat().st_size)
