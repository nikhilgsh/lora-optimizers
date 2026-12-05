"""Kernel-config microbench of the v2 fused DiMuon passes (kernels/dimuon_fused.py `_gram2_impl`, `_out2_impl`) on
Llama-3.2-1B's r = 256 LoRA shape groups: GPU ms per step summed over the groups (CUDA events, median of --reps).
Warm worker: mu-worker run ... scripts.bench.optim_step_fast -- --micro scripts.bench.dimuon_v2_micro [--reps N]."""
import argparse
import importlib
import itertools

import torch

GROUPS = [(96, 256, 2048), (16, 256, 8192), (48, 2048, 256), (32, 512, 256), (32, 8192, 256)]


def _inputs():
    from lora_playground.kernels import dimuon_fused as df
    g = torch.Generator(device="cuda").manual_seed(0)
    out = []
    for n, p, q in GROUPS:
        M = (torch.randn(n, p, q, device="cuda", generator=g) * 1e-3).to(torch.bfloat16)
        G = torch.randn(n, p, q, device="cuda", generator=g) * 1e-3
        s = M.float().square()
        left = (s.sum(-1) / s.sum(-1).amax(-1, keepdim=True) + 0.1) ** -0.25
        right = (s.sum(-2) / s.sum(-2).amax(-1, keepdim=True) + 0.1) ** -0.25
        s_r, s_d = (right, left) if p > q else (left, right)
        sc = df.v2_scale(s.sum(-1), left, right)
        A = (torch.randn(n, 256, 256, device="cuda", generator=g)).to(torch.float16)
        coef = torch.full((n,), -1e-3, device="cuda")
        P = torch.randn(n, p, q, device="cuda", generator=g)
        out.append((M, G, torch.tensor(1.0, device="cuda"), s_r, s_d, sc, A, coef, P))
    return out


def _time(fn, reps):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return sorted(ts)[len(ts) // 2]


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--which", default="gram,out")
    a = ap.parse_args(argv)
    from lora_playground.kernels import dimuon_fused as df
    importlib.reload(df)
    ins = _inputs()
    recs = []
    if "gram" in a.which:
        for BM, BK, nw, ns, progs in itertools.product([64, 128], [32, 64], [4, 8], [3, 4], [150, 300, 600]):
            if BM == 128 and nw == 4:
                continue
            cfg = dict(BM=BM, BK=BK, num_warps=nw, num_stages=ns, programs=progs)
            try:
                ms = _time(lambda: [df._gram2_impl(M, G, gs, sr, sd, sc, 0.95, True, cfg=cfg)
                                    for M, G, gs, sr, sd, sc, *_ in ins], a.reps)
            except Exception as e:      # noqa: BLE001 (an unbuildable config: out of shared memory / registers)
                ms = f"fail {type(e).__name__}"
            recs.append({"pass": "gram2", **cfg, "ms": ms})
            print(recs[-1], flush=True)
    if "out" in a.which:
        for BN, BK, nw, ns in itertools.product([32, 64, 128], [16, 32, 64], [4, 8], [1, 2, 3]):
            cfg = dict(BN=BN, BK=BK, num_warps=nw, num_stages=ns)
            try:
                ms = _time(lambda: [df._out2_impl(M, G, gs, sr, sd, sc, A, cf, P, 0.95, True, cfg=cfg)
                                    for M, G, gs, sr, sd, sc, A, cf, P in ins], a.reps)
            except Exception as e:      # noqa: BLE001
                ms = f"fail {type(e).__name__}"
            recs.append({"pass": "out2", **cfg, "ms": ms})
            print(recs[-1], flush=True)
    return recs
