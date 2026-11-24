"""Kernel microbench for cw_step_fuse "mgram16", run in the optimizer warm worker:
    mu-worker run --dir <wt>/.optworker --wait --reload scripts.bench.mgram16_micro -- --micro scripts.bench.mgram16_micro
Per recipe_b16 side shape (Llama-3.2-1B, r = k = 256): ms of the mgram pair in TF32 (`fold_2pass.pass1`, the split
mgram_split picks) and in fp16 operands (`mgram16.pair16`) over tile configs, L2 flushed before every call, summed over
the 8 sides; and each pair's relative error (Frobenius) against the fp64 products."""
import argparse

import torch

from scripts.bench.wgram_micro import SIDES, _time


def main(argv=None):
    from lora_playground.kernels import fold_2pass as F2, mgram16 as M16
    from lora_playground.optim import LowRankCurvatureWhitenLoRA as LC
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--configs", default="32,2,4;16,4,8;16,5,8;16,4,4;16,6,4")   # BK,stages,warps
    ap.add_argument("--pass2", action="store_true", help="time fold_2pass pass 2's Q a precisions instead")
    a = ap.parse_args(argv)
    if a.pass2:
        return pass2_main(a)
    torch.manual_seed(0)
    flush = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    r = k = 256
    tot, recs = {}, []
    cfgs = [tuple(int(v) for v in c.split(",")) for c in a.configs.split(";") if c]
    for i, (n, d) in enumerate(SIDES):
        left = i >= 4
        # W at msign-output scale with a spread of magnitudes; the factor at LoRA scale
        W = torch.randn(n, d, r, device="cuda") * torch.rand(n, 1, r, device="cuda") * 3e-3 if left else \
            torch.randn(n, r, d, device="cuda") * torch.rand(n, r, 1, device="cuda") * 3e-3
        Wx = W.transpose(-2, -1) if left else W
        Fu = torch.randn(n, d, r, device="cuda") * 0.02
        sp = LC._mgram_split(n, r, k, d, 128, sms)
        nx = Wx.square().sum((-2, -1)).sqrt()
        nu = Fu.square().sum((-2, -1)).sqrt()
        sx = torch.exp2(8 - torch.ceil(torch.log2(nx)))
        su = torch.exp2(8 - torch.ceil(torch.log2(nu)))
        res = {"tf32": _time(lambda: F2.pass1(Wx, Fu, kernel=True, precision="tf32", BM=128, num_warps=8, split=sp),
                             a.iters, flush)}
        for bk, st, nw in cfgs:
            try:
                res[f"fp16[bk{bk},st{st},w{nw}]"] = _time(
                    lambda: M16.pair16(Wx, Fu, sx, su, kernel=True, BK=bk, num_stages=st, num_warps=nw, split=sp),
                    a.iters, flush)
            except Exception as e:      # out of shared memory on this card
                print(f"fp16[bk{bk},st{st},w{nw}]: {type(e).__name__}", flush=True)
        # upper bounds: W (and the factor) stored fp16, pre-scaled (option 2: pass 2 writes W in fp16)
        Wh = (W * (sx.view(-1, 1, 1))).half()
        Whx = Wh.transpose(-2, -1) if left else Wh
        Fh = (Fu * su.view(-1, 1, 1)).half()
        for bk, st, nw in cfgs + [(64, 3, 8), (64, 2, 8), (64, 3, 4)]:
            for nm, (xx, uu) in (("W16", (Whx, Fu)), ("W16F16", (Whx, Fh))):
                try:
                    res[f"{nm}[bk{bk},st{st},w{nw}]"] = _time(
                        lambda: M16.pair16(xx, uu, sx, su, kernel=True, BK=bk, num_stages=st, num_warps=nw,
                                           split=sp), a.iters, flush)
                except Exception as e:
                    print(f"{nm}[bk{bk},st{st},w{nw}]: {type(e).__name__}", flush=True)
        Gr = Wx.double() @ Wx.double().transpose(-2, -1)
        Hr = Wx.double() @ Fu.double()
        rel = lambda x, y: ((x.double() - y).norm() / y.norm()).item()
        g32, h32 = F2.pass1(Wx, Fu, kernel=True, precision="tf32", BM=128, num_warps=8, split=sp)
        g16, h16 = M16.pair16(Wx, Fu, sx, su, kernel=True, split=sp)
        gref, href = M16.pair16_ref(Wx, Fu, sx, su)
        err = {"err_tf32_G": rel(g32, Gr), "err_tf32_H": rel(h32, Hr), "err_fp16_G": rel(g16, Gr),
               "err_fp16_H": rel(h16, Hr), "fp16_vs_ref": max(rel(g16, gref.double()), rel(h16, href.double()))}
        for kk, vv in res.items():
            tot[kk] = tot.get(kk, 0.0) + vv
        rec = {"n": n, "d": d, "left": left, "split": sp, **{kk: round(vv, 4) for kk, vv in res.items()},
               **{kk: float(f"{vv:.3g}") for kk, vv in err.items()}}
        print(rec, flush=True)
        recs.append(rec)
    print({"total_ms": {kk: round(vv, 3) for kk, vv in tot.items()}}, flush=True)
    recs.append({"total_ms": tot})
    return recs


def pass2_main(a):
    """fold_2pass pass 2 per side shape: tf32x3 (production) vs the fp16 split forms (fp16x3, fp16x2) and plain TF32;
    ms (L2 flushed) and the relative error of O = Q a + (Q V) Uᵀ against fp64, on operands where the two terms
    cancel (V = P C2 with C2 = -0.9 I: y = a R̂^-1 removes most of a's U component)."""
    from lora_playground.kernels import fold_2pass as F2
    torch.manual_seed(0)
    flush = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    r = k = 256
    tot, recs = {}, []
    for i, (n, d) in enumerate(SIDES):
        left = i >= 4
        aa = torch.randn((n, d, r) if left else (n, r, d), device="cuda")
        U = torch.linalg.qr(torch.randn(n, d, k, device="cuda"))[0]
        aa = aa + 30 * ((U @ torch.randn(n, k, r, device="cuda")) if left else
                        (torch.randn(n, r, k, device="cuda") @ U.transpose(-2, -1))) / d ** 0.5
        aa = aa / aa.abs().amax((-2, -1), keepdim=True)
        X = aa.transpose(-2, -1) if left else aa
        U16 = U.half()
        V = (X @ U) @ (-0.9 * torch.eye(k, device="cuda"))
        Q = torch.randn(n, r, r, device="cuda") / r ** 0.5 * 37.0
        cs = torch.rand(n, d, device="cuda") + 0.5
        ref = F2.pass2_ref(Q.double(), X.double(), V, U16, cs.double().unsqueeze(1))
        ref = ref.transpose(-2, -1) if left else ref
        res = {}
        for prec in ("tf32x3", "fp16x3", "fp16x2", "tf32"):
            f = lambda: F2.pass2(Q, X, V, U16, colscale=cs, kernel=True, left=left, precision=prec)
            res[prec] = _time(f, a.iters, flush)
            o = f()
            res["err_" + prec] = ((o.double() - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)).max().item()
        for kk, vv in res.items():
            if not kk.startswith("err"):
                tot[kk] = tot.get(kk, 0.0) + vv
        rec = {"n": n, "d": d, "left": left, **{kk: float(f"{vv:.4g}") for kk, vv in res.items()}}
        print(rec, flush=True)
        recs.append(rec)
    print({"total_ms": {kk: round(vv, 3) for kk, vv in tot.items()}}, flush=True)
    recs.append({"total_ms": tot})
    return recs
