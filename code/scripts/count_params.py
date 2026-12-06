"""Report the number of parameters and the mean single-sample inference time of a CLAWS-Net configuration."""
import argparse, time
import torch
from claws_net.models import CLAWSNet

ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=int, default=50); ap.add_argument("--widths", type=int, nargs=4, default=[16, 32, 64, 128])
ap.add_argument("--depth", type=int, default=2); ap.add_argument("--d", type=int, default=256)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = CLAWSNet(d=a.d, depth=a.depth, widths=tuple(a.widths)).to(dev).eval()
print(f"parameters: {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M | device: {dev}")
x = [torch.rand(1, 3, 64, 64, device=dev) for _ in range(3)]
with torch.no_grad():
    for _ in range(5): m(x)
    if dev == "cuda": torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(a.runs): m(x)
    if dev == "cuda": torch.cuda.synchronize()
print(f"inference time per nodule (3 views): {(time.perf_counter() - t) / a.runs * 1000:.1f} ms")
