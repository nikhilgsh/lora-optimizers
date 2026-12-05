"""Tile configurations of the fold_2pass kernels (lora_playground.kernels.fold_2pass) at Llama-3.2-1B's r = k = 256 group
shapes (q/o 2048 x 2048, k/v 2048 x 512, gate/up 2048 x 8192 (n = 32 each), down 8192 x 2048 (n = 16)), A side
(X = a, (n, r, d_in)) and B side (X = aᵀ, a view of (n, d_out, r)). Prints the summed ms per step (all groups, both
sides) per configuration, CUDA events, median of --reps. A kernel-config picker only: the step's number comes from
scripts/bench/optim_step_fast.py.

  python scripts/bench/fold_2pass_bench.py
"""
import argparse
import itertools
import json

import torch

from lora_playground.kernels.fold_2pass import pass1, pass2

GROUPS = [(32, 2048, 2048), (32, 2048, 512), (32, 2048, 8192), (16, 8192, 2048)]


def timeit(fn, reps):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return sorted(ts)[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--r", type=int, default=256)
    ap.add_argument("--k", type=int, default=256)
    a = ap.parse_args()
    r, k = a.r, a.k
    torch.manual_seed(0)
    cases = []
    for n, din, dout in GROUPS:
        aA = torch.randn(n, r, din, device="cuda")
        aB = torch.randn(n, dout, r, device="cuda")
        for X, d, left in ((aA, din, False), (aB.transpose(-2, -1), dout, True)):
            U = torch.randn(n, d, k, device="cuda") / d ** 0.5
            cases.append((X, U, U.half(), torch.randn(n, r, r, device="cuda") / r ** 0.5,
                          torch.randn(n, r, k, device="cuda"), torch.rand(n, d, device="cuda"), left))
    for BM, BK, nw, ns in itertools.product((64, 128), (32, 64), (4, 8), (2, 3, 4)):
        if BM == 128 and nw == 4:
            continue
        try:
            ms = timeit(lambda: [pass1(X, U, kernel=True, BM=BM, BK=BK, num_warps=nw, num_stages=ns)
                                 for X, U, *_ in cases], a.reps)
        except Exception as ex:      # out of shared memory etc.
            print(json.dumps({"pass": 1, "BM": BM, "BK": BK, "warps": nw, "stages": ns, "error": str(ex)[:80]}))
            continue
        print(json.dumps({"pass": 1, "BM": BM, "BK": BK, "warps": nw, "stages": ns, "ms": round(ms, 3)}), flush=True)
    for BM, BN, BK2, nw, ns in itertools.product((64, 128), (64, 128), (32, 64), (4, 8), (2, 3)):
        try:
            ms = timeit(lambda: [pass2(Q, X, V, U16, colscale=cs, kernel=True, left=left, BM=BM, BN=BN, BK2=BK2,
                                       num_warps=nw, num_stages=ns)
                                 for X, U, U16, Q, V, cs, left in cases], a.reps)
        except Exception as ex:
            print(json.dumps({"pass": 2, "BM": BM, "BN": BN, "BK2": BK2, "warps": nw, "stages": ns,
                              "error": str(ex)[:80]}))
            continue
        print(json.dumps({"pass": 2, "BM": BM, "BN": BN, "BK2": BK2, "warps": nw, "stages": ns, "ms": round(ms, 3)}),
              flush=True)


if __name__ == "__main__":
    main()
