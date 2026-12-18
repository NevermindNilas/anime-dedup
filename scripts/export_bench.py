"""Export the release model to ONNX and time the PyTorch pipeline (one GPU slice)."""
import sys, time, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dedup.infer import AnimeDedup
from dedup.gpu_gate import Slice
w = sys.argv[1] if len(sys.argv) > 1 else "weights/dedupnet_v1.pt"
d = AnimeDedup(w, "cpu", half=False)
class Wrap(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, a, b): return s.m(a, b)[0]
a = torch.rand(1, 3, 540, 960); b = torch.rand(1, 3, 540, 960)
onnx_path = str(Path(w).with_suffix(".onnx"))
torch.onnx.export(Wrap(d.model), (a, b), onnx_path, input_names=["ref", "cur"], output_names=["logit"], opset_version=17,
                  dynamic_axes={"ref": {0: "n", 2: "h", 3: "w"}, "cur": {0: "n", 2: "h", 3: "w"}, "logit": {0: "n"}}, dynamo=False)
print("onnx written", onnx_path, Path(onnx_path).stat().st_size // 1024, "KiB", flush=True)
sl = Slice(); sl.acquire()
try:
    torch.backends.cudnn.benchmark = True
    d = AnimeDedup(w, "cuda", half=True)
    for name, shape in (("1080p", (1080, 1920)), ("720p", (720, 1280)), ("2160p", (2160, 3840)), ("480p", (480, 854))):
        frames = [torch.rand(1, 3, *shape, device="cuda").half() for _ in range(8)]
        for f in frames * 4: d(f)
        torch.cuda.synchronize(); t = time.perf_counter(); N = 200
        for i in range(N): d(frames[i % 8])
        torch.cuda.synchronize(); full = (time.perf_counter() - t) / N * 1000
        x = [d.prepare(f) for f in frames]
        torch.cuda.synchronize(); t = time.perf_counter()
        for i in range(N): d.logit(x[i % 8], x[(i + 1) % 8])
        torch.cuda.synchronize(); net = (time.perf_counter() - t) / N * 1000
        print(f"{name}: full per-frame call (downscale + network + decision) {full:.2f} ms; network only {net:.2f} ms", flush=True)
finally:
    sl.release()
