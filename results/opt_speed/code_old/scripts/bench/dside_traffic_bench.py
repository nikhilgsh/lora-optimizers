"""Memory-traffic pieces of kl-lowrank-polar-lora's d side, Llama-3.2-1B r256 (k 256, l 320) shapes, timed per
step (sum over shape groups and sides) under CUDA-graph replay, as the compiled step runs:

  proj_sep / proj_stack / proj_stack_cat: the whiten's projection a U and the sketch's Zw U as two GEMMs, as one
      GEMM on a preallocated stacked [a; Zw] (2r x d) operand, and as one GEMM including the torch.cat that would
      build that operand;
  dq_fp32 / dq_fp16: the compact int8 U (block-64 scales) dequantized to fp32 (today) or straight to fp16;
  ny_eager / ny_fused: the sketch EMA Ny <- cb Ny + (1-cb) inc on the bf16 store through an fp32 temporary as the
      eager code writes it (Ny.float(), mul_, add_, copy_), and the same expression compiled to one kernel.
Each row in fp32 (TF32 on) and fp16 where it applies.

  python scripts/bench/dside_traffic_bench.py --out results/timing/dside_traffic_bench.txt
"""
import argparse

import torch

R, K, ELL, QB = 256, 256, 320, 64
GROUPS = [("q,o", 32, 2048, 2048), ("k,v", 32, 2048, 512), ("gate,up", 32, 2048, 8192), ("down", 16, 8192, 2048)]


def timed(fn, reps=50):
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


def dq(q, sc, d, dtype):
    n, dp, k = q.shape
    return (q.view(n, dp // QB, QB, k).float() * sc.unsqueeze(2)).to(dtype).view(n, dp, k)[:, :d]


def ny_update(Ny, inc, cb):
    t = Ny.float()
    t.mul_(cb).add_(inc, alpha=1.0 - cb)
    Ny.copy_(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda")
    ny_fused = torch.compile(ny_update)
    dq_c = torch.compile(dq, dynamic=False)
    rows = []
    for gname, n, din, dout in GROUPS:
        for side, d in (("A", din), ("B", dout)):
            for dtn, dt in (("fp32", torch.float32), ("fp16", torch.float16)):
                U = torch.randn(n, d, K, device=dev, dtype=dt)
                x = torch.randn(n, R, d, device=dev, dtype=dt)
                zw = torch.randn(n, R, d, device=dev, dtype=dt)
                st = torch.randn(n, 2 * R, d, device=dev, dtype=dt)
                rows.append(("proj_sep", dtn, gname, side, timed(lambda: (x @ U, zw @ U))))
                rows.append(("proj_stack", dtn, gname, side, timed(lambda: st @ U)))
                rows.append(("proj_stack_cat", dtn, gname, side, timed(lambda: torch.cat([x, zw], 1) @ U)))
            dp = -(-d // QB) * QB
            q = torch.randint(-127, 128, (n, dp, K), device=dev, dtype=torch.int8)
            sc = torch.rand(n, dp // QB, K, device=dev) / 127
            for dtn, dt in (("fp32", torch.float32), ("fp16", torch.float16)):
                rows.append((f"dq_{dtn}", "-", gname, side, timed(lambda: dq_c(q, sc, d, dt))))
            Ny = torch.randn(n, d, ELL, device=dev).to(torch.bfloat16)
            inc = torch.randn(n, d, ELL, device=dev)
            rows.append(("ny_eager", "-", gname, side, timed(lambda: ny_update(Ny, inc, 0.99))))
            rows.append(("ny_fused", "-", gname, side, timed(lambda: ny_fused(Ny, inc, 0.99))))
    lines = [f"# {torch.cuda.get_device_name()}  torch {torch.__version__}",
             f"{'item':15s} {'dtype':5s} {'group':8s} side ms"]
    lines += [f"{p:15s} {dt:5s} {g:8s} {s:4s} {ms:.3f}" for p, dt, g, s, ms in rows]
    tot = {}
    for p, dt, g, s, ms in rows:
        tot[(p, dt)] = tot.get((p, dt), 0.0) + ms
    lines.append("")
    lines += [f"TOTAL {p:15s} {dt:5s} {v:.2f} ms" for (p, dt), v in tot.items()]
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
