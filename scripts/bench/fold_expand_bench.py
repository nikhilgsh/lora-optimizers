"""lora_playground.kernels.fold_expand vs the unfused path (one fp16 GEMM on the stacked [Mz; My] writing E, then a
compiled epilogue z = a + E_z sz, y = a + E_y sy), A-side shapes of the four Llama-3.2-1B r256 shape groups, CUDA-graph
replay; correctness vs fold_expand_ref.  python scripts/bench/fold_expand_bench.py --out <txt>"""
import argparse
import itertools

import torch

from lora_playground.kernels.fold_expand import (fold_expand, fold_expand_left, fold_expand_left_ref,
                                                fold_expand_ref)

R, K = 256, 256
GROUPS = [("q,o", 32, 2048), ("k,v", 32, 2048), ("gate,up", 32, 2048), ("down", 16, 8192)]   # A side: d_in


def graph_time(fn, reps=50):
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
def _epi(a, E, sz, sy, r):
    return a + E[:, :r].float() * sz, a + E[:, r:].float() * sy


def unfused(a, Mz, sz, My, sy, U):
    E = torch.cat([Mz, My], 1) @ U.transpose(-2, -1)
    return _epi(a, E, sz, sy, a.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a_ = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    lines = [f"# {torch.cuda.get_device_name()} torch {torch.__version__}  (ms per call, CUDA-graph replay)"]
    cfgs = list(itertools.product((64, 128), (64, 128), (32, 64), (4, 8), (2, 3)))
    tot = {"unfused": 0.0}
    for name, n, d in GROUPS:
        g = torch.Generator(device="cuda").manual_seed(0)
        a = torch.randn(n, R, d, device="cuda", generator=g)
        Mz = (torch.randn(n, R, K, device="cuda", generator=g) * 0.3).half()
        My = (torch.randn(n, R, K, device="cuda", generator=g) * 0.3).half()
        sz = torch.exp2(torch.randint(-3, 4, (n, R, 1), device="cuda", generator=g).float())
        sy = torch.exp2(torch.randint(-3, 4, (n, R, 1), device="cuda", generator=g).float())
        U = (torch.randn(n, d, K, device="cuda", generator=g) / K ** 0.5).half()
        zr, yr = fold_expand_ref(a, Mz, sz, My, sy, U)
        t_un = graph_time(lambda: unfused(a, Mz, sz, My, sy, U))
        tot["unfused"] += t_un
        best = None
        for bm, bn, bk, w, st in cfgs:
            try:
                z, y = fold_expand(a, Mz, sz, My, sy, U, BM=bm, BN=bn, BK=bk, num_warps=w, num_stages=st)
                err = max(((z - zr).norm() / zr.norm()).item(), ((y - yr).norm() / yr.norm()).item())
                t = graph_time(lambda: fold_expand(a, Mz, sz, My, sy, U, BM=bm, BN=bn, BK=bk, num_warps=w,
                                                   num_stages=st))
                if best is None or t < best[0]:
                    best = (t, (bm, bn, bk, w, st), err)
            except Exception as e:
                continue
        tot.setdefault("fused_best", 0.0)
        tot["fused_best"] += best[0]
        lines.append(f"{name:8s} n={n} d={d}: unfused {t_un:.3f}  fused {best[0]:.3f} cfg={best[1]} err={best[2]:.1e}")
    lines.append(f"TOTAL A side per step: unfused {tot['unfused']:.3f} ms, fused {tot['fused_best']:.3f} ms")
    # B side: a (n, d, r), groups' d_out
    tb = {"unfused": 0.0, "fused": 0.0}
    for name, n, d in [("q,o", 32, 2048), ("k,v", 32, 512), ("gate,up", 32, 8192), ("down", 16, 2048)]:
        g = torch.Generator(device="cuda").manual_seed(1)
        a = torch.randn(n, d, R, device="cuda", generator=g)
        M = (torch.randn(n, K, 2 * R, device="cuda", generator=g) * 0.3).half()
        Mz, My = M[:, :, :R], M[:, :, R:]
        sz = torch.exp2(torch.randint(-3, 4, (n, 1, R), device="cuda", generator=g).float())
        sy = torch.exp2(torch.randint(-3, 4, (n, 1, R), device="cuda", generator=g).float())
        U = (torch.randn(n, d, K, device="cuda", generator=g) / K ** 0.5).half()
        zr, yr = fold_expand_left_ref(a, Mz, sz, My, sy, U)

        @torch.compile(dynamic=False)
        def epi(a, E, sz, sy):
            return a + E[..., :R].float() * sz, a + E[..., R:].float() * sy

        def unf():
            return epi(a, U @ M, sz, sy)
        t_un = graph_time(unf)
        best = None
        for bm, bn, bk, w, st in cfgs:
            try:
                z, y = fold_expand_left(a, Mz, sz, My, sy, U, BM=bm, BN=bn, BK=bk, num_warps=w, num_stages=st)
                err = max(((z - zr).norm() / zr.norm()).item(), ((y - yr).norm() / yr.norm()).item())
                t = graph_time(lambda: fold_expand_left(a, Mz, sz, My, sy, U, BM=bm, BN=bn, BK=bk, num_warps=w,
                                                        num_stages=st))
                if best is None or t < best[0]:
                    best = (t, (bm, bn, bk, w, st), err)
            except Exception:
                continue
        tb["unfused"] += t_un
        tb["fused"] += best[0]
        lines.append(f"B {name:8s} n={n} d={d}: unfused {t_un:.3f}  fused {best[0]:.3f} cfg={best[1]} err={best[2]:.1e}")
    lines.append(f"TOTAL B side per step: unfused {tb['unfused']:.3f} ms, fused {tb['fused']:.3f} ms")
    txt = "\n".join(lines)
    print(txt)
    if a_.out:
        open(a_.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
