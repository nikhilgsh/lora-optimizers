"""Symmetric-output batched product for Gram-space PolarExpress (R², M Q, M R, (M R) M are all symmetric): a Triton
kernel computing only the tiles on and above the diagonal and writing each off-diagonal tile twice, vs cuBLAS A @ B
(TF32), at the recipe / DiMuon shapes (n = 224 matrices of r x r, r = 256). Correctness vs fp64 and time per product
under CUDA-graph replay, over a grid of tile configurations.

  python scripts/bench/sym_bmm_bench.py --out results/timing/sym_bmm_blackwell.txt
"""
import argparse
import itertools

import torch
import triton
import triton.language as tl


@triton.jit
def _sym_bmm_kernel(A, B, C, R, tile_i, tile_j, sab, sar, sac, sbb, sbr, sbc, scb, scr, scc,
                    BLOCK: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr):
    b = tl.program_id(1)
    t = tl.program_id(0)
    ti = tl.load(tile_i + t)
    tj = tl.load(tile_j + t)
    rm = ti * BLOCK + tl.arange(0, BLOCK)
    rn = tj * BLOCK + tl.arange(0, BLOCK)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    a_ptr = A + b * sab + rm[:, None] * sar + rk[None, :] * sac
    b_ptr = B + b * sbb + rk[:, None] * sbr + rn[None, :] * sbc
    for k in range(0, R, BK):
        acc += tl.dot(tl.load(a_ptr), tl.load(b_ptr), input_precision=PREC)
        a_ptr += BK * sac
        b_ptr += BK * sbr
    tl.store(C + b * scb + rm[:, None] * scr + rn[None, :] * scc, acc)
    if ti != tj:
        tl.store(C + b * scb + rn[:, None] * scr + rm[None, :] * scc, tl.trans(acc))


def make(block, bk, warps, stages, prec="tf32"):
    tiles = {}

    def run(A, B):
        n, r, _ = A.shape
        T = r // block
        if T not in tiles:
            ij = [(i, j) for i in range(T) for j in range(i, T)]
            tiles[T] = (torch.tensor([i for i, _ in ij], dtype=torch.int32, device=A.device),
                        torch.tensor([j for _, j in ij], dtype=torch.int32, device=A.device))
        ti, tj = tiles[T]
        C = torch.empty_like(A)
        _sym_bmm_kernel[(ti.numel(), n)](A, B, C, r, ti, tj, *A.stride(), *B.stride(), *C.stride(),
                                        BLOCK=block, BK=bk, PREC=prec, num_warps=warps, num_stages=stages)
        return C
    return run


def make_full(block, bk, warps, stages, prec="tf32"):
    """The same kernel over ALL T x T tiles (each written once): the control for the symmetric skip."""
    tiles = {}

    def run(A, B):
        n, r, _ = A.shape
        T = r // block
        if T not in tiles:
            ij = [(i, j) for i in range(T) for j in range(T)]
            tiles[T] = (torch.tensor([i for i, _ in ij], dtype=torch.int32, device=A.device),
                        torch.tensor([j for _, j in ij], dtype=torch.int32, device=A.device))
        ti, tj = tiles[T]
        C = torch.empty_like(A)
        _full_kernel[(ti.numel(), n)](A, B, C, r, ti, tj, *A.stride(), *B.stride(), *C.stride(),
                                     BLOCK=block, BK=bk, PREC=prec, num_warps=warps, num_stages=stages)
        return C
    return run


@triton.jit
def _full_kernel(A, B, C, R, tile_i, tile_j, sab, sar, sac, sbb, sbr, sbc, scb, scr, scc,
                 BLOCK: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr):
    b = tl.program_id(1)
    t = tl.program_id(0)
    ti = tl.load(tile_i + t)
    tj = tl.load(tile_j + t)
    rm = ti * BLOCK + tl.arange(0, BLOCK)
    rn = tj * BLOCK + tl.arange(0, BLOCK)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    a_ptr = A + b * sab + rm[:, None] * sar + rk[None, :] * sac
    b_ptr = B + b * sbb + rk[:, None] * sbr + rn[None, :] * sbc
    for k in range(0, R, BK):
        acc += tl.dot(tl.load(a_ptr), tl.load(b_ptr), input_precision=PREC)
        a_ptr += BK * sac
        b_ptr += BK * sbr
    tl.store(C + b * scb + rm[:, None] * scr + rn[None, :] * scc, acc)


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
    return e0.elapsed_time(e1) / reps * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=224)
    ap.add_argument("--r", type=int, default=256)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    X = torch.randn(a.n, a.r, a.r, device="cuda")
    S = X @ X.mT / a.r
    S2 = 0.3 * S + 0.1 * S @ S                              # commutes with S: S S2 symmetric
    ref = S.double() @ S2.double()
    err = lambda y: ((y.double() - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)).max().item()
    lines = [f"# {torch.cuda.get_device_name()}  torch {torch.__version__}  triton {triton.__version__}  "
             f"n={a.n} r={a.r}  (us per product, CUDA-graph replay; err = max rel vs fp64)",
             f"cuBLAS TF32        {graph_time(lambda: S @ S2):8.1f} us  err {err(S @ S2):.1e}"]
    h = a.r // 2

    def sym_cublas(A, B):
        """3/4 of the FLOPs with cuBLAS: top rows C[:h] = A[:h] B, bottom-right C[h:, h:] = A[h:] B[:, h:],
        bottom-left = C[:h, h:]ᵀ (exact for a symmetric product)."""
        C = torch.empty_like(A)
        torch.matmul(A[:, :h], B, out=C[:, :h])
        C[:, h:, h:] = A[:, h:] @ B[:, :, h:]
        C[:, h:, :h] = C[:, :h, h:].transpose(-2, -1)
        return C
    lines.append(f"sym cuBLAS 3/4     {graph_time(lambda: sym_cublas(S, S2)):8.1f} us  err {err(sym_cublas(S, S2)):.1e}")
    try:                                    # control: the Triton kernel computing ALL tiles (no symmetry skip)
        full = make_full(64, 32, 4, 2)
        lines.append(f"triton FULL b64    {graph_time(lambda: full(S, S2)):8.1f} us  err {err(full(S, S2)):.1e}")
        full = make_full(128, 32, 4, 2)
        lines.append(f"triton FULL b128   {graph_time(lambda: full(S, S2)):8.1f} us  err {err(full(S, S2)):.1e}")
    except Exception as e:
        lines.append(f"triton FULL failed: {str(e)[:60]}")
    for block, bk, warps, stages in itertools.product((64, 128), (16, 32, 64), (4, 8), (2, 3, 4)):
        if block == 128 and bk == 64 and stages > 2:
            continue
        try:
            f = make(block, bk, warps, stages)
            out = f(S, S2)
            lines.append(f"sym b{block} k{bk} w{warps} s{stages}  {graph_time(lambda: f(S, S2)):8.1f} us  "
                         f"err {err(out):.1e}")
        except Exception as e:      # resource limits for a config
            lines.append(f"sym b{block} k{bk} w{warps} s{stages}  failed: {str(e)[:60]}")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
