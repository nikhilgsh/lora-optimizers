"""Measured (cross-fit) T-weighted step error of exact top-k metrics at polon's diagonal vs the iterated factor-analysis
diagonal: does the bound's FA gain (fa_diag_iter.py) show up in the step error on the real window momenta?

Fit on truth pass 1 (T₁ = c_a T_pass1 + c_b I, damped as polon's D): D_FA by `--fa_iters` FA iterations from polon's D
(fa_diag_iter.py's update); exact largest-λ eigenpairs (metric_oracle.eig_init 'top') of D^-1/2 T₁ D^-1/2 at each D;
leftover level: 1 (polon's fill) or the best z on a grid, selected on pass 1 (T₁-weighted error vs pass-1 dense steps).
Score on pass 2: mean over the window momenta of 1 - cos_{T₂}(step, dense step with T₂). Also polon itself.

    python scripts/diag/fa_diag_measured.py --only <sides> --out <json>
"""
import argparse
import json
import os
import sys
import time

import torch

from lora_playground.metric_oracle import cos_err, dense_step, eig_init, filler_form, lowrank_step, sym_pow

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from head_block_score import truth  # noqa: E402

ZGRID = (0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)


def fa_update(T, D, k, floor, ref="one"):
    """One FA step. ref='one': subtract the excess over 1 of the top-k (factor analysis); ref='kplus1': subtract only the
    excess over the (k+1)-th eigenvalue, the level the rank-k part cannot resolve (= FA when the excess has rank <= k)."""
    ds = D.sqrt()
    lam_all, V = torch.linalg.eigh(T / ds[:, None] / ds[None, :])
    base = 1.0 if ref == "one" else max(lam_all[-k - 1].item(), 1.0)
    lam, V = lam_all[-k:], V[:, -k:]
    keep = lam > base
    Vk = V[:, keep] * ds[:, None]
    return (T.diagonal() - ((Vk ** 2) * (lam[keep] - base)).sum(1)).clamp_min(floor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/moms8000_every10_live.pt")
    ap.add_argument("--acc", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p1.pt,"
                                     "/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p2.pt")
    ap.add_argument("--only", required=True)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--fa_iters", type=int, default=4)
    ap.add_argument("--ref", default="one", choices=["one", "kplus1"])
    ap.add_argument("--insample", action="store_true",
                    help="fit and score on the merged truth (both passes): the noise-free world of the warm-sketch model")
    ap.add_argument("--Dfrom", default=None,
                    help="spectral_bound_D json: score its Dstar in place of the FA diagonal (fit on merged truth)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, dt = torch.device("cuda"), torch.float32
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    pays = [torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")]
    names = {v: k_ for k_, v in mm["names"].items()}
    win = sorted({o for o, _, _ in mm["moms"]})[1:]
    rows = []
    for s in a.only.split(","):
        t0 = time.time()
        L, mod, side = s.split(".")
        i = names[(int(L), mod)]
        fx = mm["fixed"][(i, side)]
        D, q, U, K = (fx[x].to(dev).double() for x in ("D", "q", "U", "K"))
        ca, cb = torch.linalg.lstsq(torch.stack([q, torch.ones_like(q)], 1), D.unsqueeze(1)).solution.squeeze(1).tolist()
        d = D.numel()
        I = torch.eye(d, dtype=torch.float64, device=dev)
        if a.insample:
            from dside_kl_fit import merge
            T1 = T2 = ca * truth(merge(pays), i, side, dev)[0].double() + cb * I
        else:
            T1, T2 = (ca * truth(p, i, side, dev)[0].double() + cb * I for p in pays)
        k = min(a.k, d - 16)
        Dfa = D.clone()
        for _ in range(a.fa_iters):
            Dfa = fa_update(T1, Dfa, k, 1e-3 * T1.diagonal().mean(), a.ref)
        if a.Dfrom:
            src = {(r_["layer"], r_["module"], r_["side"]): r_ for r_ in json.load(open(a.Dfrom))}
            Dfa = torch.tensor(src[(int(L), mod, side)]["Dstar"], dtype=torch.float64, device=dev)
        Ms = torch.stack([mm["moms"][(o, i, side)] for o in win]).to(dev, dt)
        T1f, T2f = T1.to(dt), T2.to(dt)
        ref1, ref2 = dense_step(Ms, sym_pow(T1f, -0.5)), dense_step(Ms, sym_pow(T2f, -0.5))
        err = lambda f, ref, W: cos_err(lowrank_step(Ms, *(x.to(dt) for x in f)), ref, W).mean().item()
        res = dict(polon=err((D.sqrt(), U, K), ref2, T2f), dense_pass1=cos_err(ref1, ref2, T2f).mean().item())
        for n, Dv in (("Dpolon", D), ("Dfa", Dfa)):
            ds = Dv.sqrt()
            Ut, Kt = eig_init(T1, ds, k, "top")
            res[f"top1_{n}"] = err((ds, Ut, Kt), ref2, T2f)
            zs = {}
            for z in ZGRID:                                                      # selection on pass 1
                try:
                    zs[z] = err(filler_form(ds, Ut, Kt, z), ref1, T1f)
                except (ValueError, RuntimeError):
                    pass
            zb = min(zs, key=zs.get)
            res[f"topz_{n}"] = err(filler_form(ds, Ut, Kt, zb), ref2, T2f)
            res[f"z_{n}"] = zb
        row = dict(layer=int(L), module=mod, side=side, d=d, k=k, **res,
                   logD_shift_std=(Dfa.log() - D.log()).std().item(), sec=time.time() - t0)
        rows.append(row)
        print(json.dumps({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in row.items()}), flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(rows, open(a.out, "w"), indent=1)
    print(f"FA_DIAG_MEASURED_OK rows {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
