"""Kernel microbench for the fold_2pass pass-2 Gram epilogue (cw_step_fuse "wgram2"), run in the optimizer warm worker:
    mu-worker run --dir <wt>/.optworker --wait --reload scripts.bench.wgram_micro -- --micro scripts.bench.wgram_micro
Per recipe_b16 side shape (Llama-3.2-1B, r = k = 256): ms of fold pass 1 (tf32x3), pass 2, the mgram pair (pass 1, TF32,
128 tiles) on W, and the fused pass 2 + Grams, each with L2 flushed before every call (cold) and summed over the 8
sides."""
import argparse

import torch

SIDES = [  # (n, d) per stacked side: q/o, k/v, gate/up, down; A (d_in) then B (d_out)
    (32, 2048), (32, 2048), (32, 2048), (16, 8192),
    (32, 2048), (32, 512), (32, 8192), (16, 2048),
]


def _time(fn, iters, flush):
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    fn()
    torch.cuda.synchronize()
    for s, e in ev:
        flush.zero_()
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    t = sorted(s.elapsed_time(e) for s, e in ev)
    return t[len(t) // 2]


def main(argv=None):
    from lora_playground.kernels import fold_2pass as F2
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--variants", default="")
    a = ap.parse_args(argv)
    torch.manual_seed(0)
    flush = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    r = k = 256
    tot = {}
    recs = []
    for i, (n, d) in enumerate(SIDES):
        left = i >= 4
        X = torch.randn(n, r, d, device="cuda")
        U = torch.linalg.qr(torch.randn(n, d, k, device="cuda"))[0]
        U16 = U.half()
        V = torch.randn(n, r, k, device="cuda") * 0.1
        Q = torch.randn(n, r, r, device="cuda") / r ** 0.5
        cs = torch.rand(n, d, device="cuda") + 0.5
        F = torch.randn(n, r, d, device="cuda") * 0.02          # A side's A; B side: Bᵀ view below
        Fb = torch.randn(n, d, r, device="cuda") * 0.02
        W = F2.pass2(Q, X, V, U16, colscale=cs, kernel=True, left=left)
        Wx = W.transpose(-2, -1) if left else W
        Fu = Fb if left else F.transpose(-2, -1)                # U operand of the pair: Aᵀ (d, r) or B (d, r)
        res = {
            "fold_p1": _time(lambda: F2.pass1(X, U, kernel=True), a.iters, flush),
            "pass2": _time(lambda: F2.pass2(Q, X, V, U16, colscale=cs, kernel=True, left=left), a.iters, flush),
            "mgram": _time(lambda: F2.pass1(Wx, Fu, kernel=True, precision="tf32", BM=128, num_warps=8),
                           a.iters, flush),
        }
        # mgram right after the pass 2 that wrote W (W partly L2-resident), timed alone
        def hot():
            ts = []
            for _ in range(a.iters):
                flush.zero_()
                W2 = F2.pass2(Q, X, V, U16, colscale=cs, kernel=True, left=left)
                W2 = W2.transpose(-2, -1) if left else W2
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                F2.pass1(W2, Fu, kernel=True, precision="tf32", BM=128, num_warps=8)
                e.record()
                ts.append((s, e))
            torch.cuda.synchronize()
            t = sorted(s.elapsed_time(e) for s, e in ts)
            return t[len(t) // 2]
        res["mgram_after_p2"] = hot()
        for sp in (2, 3, 4):
            res[f"mgram_s{sp}"] = _time(lambda: F2.pass1(Wx, Fu, kernel=True, precision="tf32", BM=128, num_warps=8,
                                                         split=sp), a.iters, flush)
        res["mgram_bm64"] = _time(lambda: F2.pass1(Wx, Fu, kernel=True, precision="tf32"), a.iters, flush)
        # "wfree" extra pass-1 work (same flops as its D-weighted products, weights left out): (X Xᵀ, X [U, Fᵀ]) and
        # (Uᵀ U, Uᵀ Fᵀ), TF32, 128 tiles, split as mgram_split would pick
        from lora_playground.optim import LowRankCurvatureWhitenLoRA as LC
        UF = torch.cat([U, Fu], -1)
        Ut = U.transpose(-2, -1)
        s1 = LC._mgram_split(n, r, 2 * k, d, 128, 188)
        s2 = LC._mgram_split(n, k, r, d, 128, 188)
        res["wfree_extra"] = _time(lambda: (F2.pass1(X, UF, kernel=True, precision="tf32", BM=128, num_warps=8,
                                                     split=s1),
                                            F2.pass1(Ut, Fu, kernel=True, precision="tf32", BM=128, num_warps=8,
                                                     split=s2)), a.iters, flush)
        res["mgram_splitpick"] = _time(lambda: F2.pass1(Wx, Fu, kernel=True, precision="tf32", BM=128, num_warps=8,
                                                        split=LC._mgram_split(n, r, k, d, 128, 188)), a.iters, flush)
        ref = F2.pass1(Wx, Fu, kernel=True, precision="tf32", BM=128, num_warps=8)
        for sp in (2, 4):
            got = F2.pass1(Wx, Fu, kernel=True, precision="tf32", BM=128, num_warps=8, split=sp)
            res[f"relerr_s{sp}"] = max(((g - r_).norm() / r_.norm()).item() for g, r_ in zip(got, ref))
        if hasattr(F2, "pass2_wgram"):
            for v in [x for x in a.variants.split(",") if x] or [""]:
                kw = dict(kv.split("=") for kv in v.split(";") if kv) if v else {}
                kw = {kk: int(vv) for kk, vv in kw.items()}
                res["fused" + (f"[{v}]" if v else "")] = _time(
                    lambda: F2.pass2_wgram(Q, X, V, U16, Fu, colscale=cs, left=left, **kw), a.iters, flush)
        for kk, vv in res.items():
            tot[kk] = tot.get(kk, 0.0) + vv
        rec = {"n": n, "d": d, "left": left, **{kk: round(vv, 4) for kk, vv in res.items()}}
        print(rec, flush=True)
        recs.append(rec)
    print({"total_ms": {kk: round(vv, 3) for kk, vv in tot.items()}}, flush=True)
    recs.append({"total_ms": tot})
    return recs
