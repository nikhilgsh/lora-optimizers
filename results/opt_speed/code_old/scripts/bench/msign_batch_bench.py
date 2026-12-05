"""msign_gram_shared per shape group (as the recipe and DiMuon call it today) vs one call over every group (all
LoRA factors share r = 256), Llama-3.2-1B r256 shapes, fp32 (TF32 on, as the compiled step) and fp16, 8 steps,
CUDA-graph replay.

  python scripts/bench/msign_batch_bench.py --out results/timing/msign_batch_bench.txt
"""
import argparse

import torch

from lora_playground.optim import msign_gram_shared

R = 256
GROUPS = [(32, 2048, 2048), (32, 2048, 512), (32, 2048, 8192), (16, 8192, 2048)]   # (n, d_in, d_out)


def timed(fn, reps=30):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--nsteps", type=int, default=8)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda")
    zs = []
    for n, din, dout in GROUPS:
        zs.append((torch.randn(n, R, din, device=dev), torch.randn(n, dout, R, device=dev)))
    flat = [z for pair in zs for z in pair]
    lines = [f"# {torch.cuda.get_device_name()}  torch {torch.__version__}  nsteps {a.nsteps}"]
    for prec in ("fp32", "fp16"):
        per = timed(lambda: [msign_gram_shared(p, a.nsteps, prec) for p in zs])
        one = timed(lambda: msign_gram_shared(flat, a.nsteps, prec))
        lines.append(f"{prec}: per-group calls {per:.2f} ms   one call over all groups {one:.2f} ms   "
                     f"saving {per - one:.2f} ms")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
