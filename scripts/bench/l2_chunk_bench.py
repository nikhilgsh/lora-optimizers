"""Does running the recipe's fold chain on small chunks of pairs (intermediates L2-resident) beat the whole shape
group at once (intermediates through DRAM)? The chain, per pair (A side, r = k = 256): a = m * qw (elementwise),
P = a U, E = [P C; P C2] Uᵀ, z = a + E_z, y = a + E_y, G = z zᵀ, o = Q y (Q from G, a fixed polynomial stand-in),
W = o * qw, ‖W‖. Whole group (n pairs) vs chunks of c pairs, one CUDA graph each; reports L2 size.
  python scripts/bench/l2_chunk_bench.py --out <txt>"""
import argparse

import torch

R = K = 256


def graph_time(fn, reps=30):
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


@torch.compile(dynamic=False)
def chain(m, qw, U, C, C2):
    a = m * qw
    P = a @ U
    E = torch.cat([P @ C, P @ C2], 1) @ U.transpose(-2, -1)
    z = a + E[:, :R]
    y = a + E[:, R:]
    G = z @ z.transpose(-2, -1)
    G = G / G.diagonal(dim1=-2, dim2=-1).sum(-1).view(-1, 1, 1)
    Q = 1.5 * torch.eye(R, device=G.device) - 0.5 * G
    o = Q @ y
    W = o * qw
    return W, W.flatten(1).norm(dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a_ = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    p = torch.cuda.get_device_properties(0)
    lines = [f"# {p.name} L2 {p.L2_cache_size / 2**20:.0f} MiB  torch {torch.__version__}  (ms per group)"]
    for n, d in ((32, 2048), (32, 8192), (16, 8192)):
        g = torch.Generator(device="cuda").manual_seed(0)
        m = torch.randn(n, R, d, device="cuda", generator=g)
        qw = torch.rand(n, 1, d, device="cuda", generator=g)
        U = torch.randn(n, d, K, device="cuda", generator=g) / d ** 0.5
        C = torch.randn(n, K, K, device="cuda", generator=g) * 0.01
        C2 = torch.randn(n, K, K, device="cuda", generator=g) * 0.01
        mb = 4 * R * d * 4 / 2**20
        row = [f"n={n} d={d} (~{mb:.0f} MiB of fp32 intermediates per pair):"]
        for c in (n, 16, 8, 4, 2, 1):
            if c > n or n % c:
                continue
            def run():
                for i in range(0, n, c):
                    chain(m[i:i + c], qw[i:i + c], U[i:i + c], C[i:i + c], C2[i:i + c])
            row.append(f"chunk {c}: {graph_time(run):.3f}")
        lines.append("  ".join(row))
    txt = "\n".join(lines)
    print(txt)
    if a_.out:
        open(a_.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
