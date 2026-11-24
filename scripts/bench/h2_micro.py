"""Microbench of kernels.gram.bmm_h2 (fp16 head + tail) against bmm at tf32x3 on msign's r-space restart
R = Q_r G0 Q_rᵀ (Q_r fp16, G0 an fp32 Gram) and on DiMuon's norm product Q W (Q fp16, W fp32): max relative error
(Frobenius, per matrix) against fp64 of the same operands, and GPU ms per call (CUDA events, median).

  python -m scripts.bench.h2_micro --n 224 --r 256
(or as a warm-worker request: --micro scripts.bench.h2_micro --n 224 --r 256)
"""
import argparse
import json

import torch

from lora_playground.kernels.gram import bmm, bmm_h2


def _rel(a, b):
    return ((a.double() - b.double()).flatten(1).norm(dim=1) / b.double().flatten(1).norm(dim=1)).max().item()


def _time(fn, reps=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return torch.tensor(ts).median().item()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=224)
    ap.add_argument("--r", type=int, default=256)
    ap.add_argument("--d", type=int, default=2048)
    ap.add_argument("--cond", type=float, default=1e6, help="condition number of the Gram's spectrum")
    ap.add_argument("--sweep", action="store_true", help="instead: a bmm_h2 tile-config sweep")
    a = ap.parse_args(argv)
    if a.sweep:
        return sweep()
    n, r, d = a.n, a.r, a.d
    g = torch.Generator(device="cuda").manual_seed(0)
    # G0 = X Xᵀ with a geometric singular spectrum (condition a.cond), scale ~1e-4 (unnormalized gradients)
    sv = torch.logspace(0, -0.5 * torch.log10(torch.tensor(a.cond)).item(), r, device="cuda")
    U = torch.linalg.qr(torch.randn(n, r, r, device="cuda", generator=g, dtype=torch.float64))[0].float()
    V = torch.linalg.qr(torch.randn(n, d, r, device="cuda", generator=g, dtype=torch.float64))[0].float()
    X = (U * sv * 1e-2) @ V.transpose(-2, -1)
    G0 = (X.double() @ X.double().transpose(-2, -1)).float()
    # Q_r: an fp16 polynomial-like map with entries up to ~1e2 (msign's Q after two steps on R = c² G0)
    c2 = 1.0 / G0.diagonal(dim1=-2, dim2=-1).sum(-1).view(-1, 1, 1)
    R = G0 * c2
    Q = 8.0 * torch.eye(r, device="cuda") - 20.0 * R + 15.0 * R @ R
    Qh = Q.half()
    ref = (Qh.double() @ G0.double()) @ Qh.double().transpose(-2, -1)
    recs = []

    def tf32x3():
        return bmm(bmm(Qh, G0), Qh.transpose(-2, -1))

    def h2():
        return bmm_h2(bmm_h2(Qh, G0), Qh.transpose(-2, -1))
    recs.append({"case": "restart", "n": n, "r": r, "rel_tf32x3": _rel(tf32x3(), ref), "rel_h2": _rel(h2(), ref),
                 "ms_tf32x3": _time(tf32x3), "ms_h2": _time(h2)})
    # DiMuon norm product: Q (fp16, max in [2^14, 2^15)) times W = X1 diag(w) X1ᵀ (fp32, PSD)
    A = (Q / Q.abs().amax(dim=(-2, -1), keepdim=True) * 2.0 ** 14.5).half()
    W = G0 * 1e3
    refn = A.double() @ W.double()
    Af = A.float()

    def tf32_split():         # update_norm's two TF32 GEMMs on a bf16 head / residual split of W
        Wh = W.to(torch.bfloat16).float()
        return Af @ Wh + Af @ (W - Wh)

    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        recs.append({"case": "norm", "n": n, "r": r, "rel_tf32split": _rel(tf32_split(), refn),
                     "rel_h2": _rel(bmm_h2(A, W), refn), "ms_tf32split": _time(tf32_split),
                     "ms_h2": _time(lambda: bmm_h2(A, W))})
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    for rec in recs:
        print(json.dumps(rec), flush=True)
    return recs


def sweep():
    """Tile configs of bmm_h2 on r x r products (fp16 times fp32 and fp32 times fp16), beside bmm at tf32x3."""
    n, r = 224, 256
    g = torch.Generator(device="cuda").manual_seed(0)
    Qh = torch.randn(n, r, r, device="cuda", generator=g).half()
    G = torch.randn(n, r, r, device="cuda", generator=g)
    out = []
    for cfg in [(64, 64, 32, 4, 3), (64, 128, 32, 4, 3), (128, 64, 32, 4, 3), (128, 128, 32, 8, 3),
                (64, 64, 64, 4, 3), (128, 64, 64, 8, 3), (64, 128, 64, 8, 3), (128, 128, 64, 8, 2),
                (64, 64, 32, 4, 4), (64, 64, 16, 4, 4), (32, 64, 32, 4, 3)]:
        try:
            rec = {"cfg": cfg, "ms_splitX": _time(lambda: bmm_h2(Qh, G, *cfg)),
                   "ms_splitA": _time(lambda: bmm_h2(G, Qh.transpose(-2, -1), *cfg))}
        except Exception as e:      # noqa: BLE001
            rec = {"cfg": cfg, "err": str(e)[:100]}
        out.append(rec)
        print(json.dumps(rec), flush=True)
    out.append({"tf32x3_splitX": _time(lambda: bmm(Qh, G)), "tf32x3_splitA": _time(lambda: bmm(G, Qh.transpose(-2, -1)))})
    print(json.dumps(out[-1]), flush=True)
    return out


if __name__ == "__main__":
    main()
