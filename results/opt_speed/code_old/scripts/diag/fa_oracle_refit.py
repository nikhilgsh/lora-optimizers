"""Refit the Q-only oracle (metric_oracle.fit_oracle, free diagonal, stochastic descent on synthetic momenta G T₁^1/2,
T₁-weighted) starting from the FA diagonal + exact top-k (fill at 1) instead of the structured candidates: how much can a
free fit still gain over the FA point? Same protocol as score_window's oracle_q (fit on truth pass 1, score on pass 2 with
the real window momenta, T₂-weighted); the old oracle_q is read from results/oracle_window/geomT_step8000_L{3,11}.json.

    python scripts/diag/fa_oracle_refit.py --only <sides> --out <json>
"""
import argparse
import json
import os
import sys
import time

import torch

from lora_playground.metric_oracle import cos_err, dense_step, eig_init, fit_oracle, lowrank_step, msign, sym_pow

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from fa_diag_measured import fa_update  # noqa: E402
from head_block_score import truth  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/moms8000_every10_live.pt")
    ap.add_argument("--acc", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p1.pt,"
                                     "/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p2.pt")
    ap.add_argument("--only", required=True)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--fa_iters", type=int, default=4)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--syn_batch", type=int, default=8)
    ap.add_argument("--syn_eval", type=int, default=16)
    ap.add_argument("--geomT_dir", default="results/oracle_window")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, dt = torch.device("cuda"), torch.float32
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    pays = [torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")]
    names = {v: k_ for k_, v in mm["names"].items()}
    win = sorted({o for o, _, _ in mm["moms"]})[1:]
    old = {}
    for L in (3, 11):
        f = os.path.join(a.geomT_dir, f"geomT_step8000_L{L}.json")
        if os.path.exists(f):
            for r_ in json.load(open(f))["rows"]:
                old[(r_["layer"], r_["module"], r_["side"])] = r_
    gen = torch.Generator(device=dev).manual_seed(0)
    rows = []
    for s in a.only.split(","):
        t0 = time.time()
        L, mod, side = s.split(".")
        i = names[(int(L), mod)]
        fx = mm["fixed"][(i, side)]
        D, q = fx["D"].to(dev).double(), fx["q"].to(dev).double()
        ca, cb = torch.linalg.lstsq(torch.stack([q, torch.ones_like(q)], 1), D.unsqueeze(1)).solution.squeeze(1).tolist()
        d = D.numel()
        I = torch.eye(d, dtype=torch.float64, device=dev)
        T1, T2 = (ca * truth(p, i, side, dev)[0].double() + cb * I for p in pays)
        k = min(a.k, d - 16)
        Dfa = D.clone()
        for _ in range(a.fa_iters):
            Dfa = fa_update(T1, Dfa, k, 1e-3 * T1.diagonal().mean())
        ds = Dfa.sqrt()
        Ut, Kt = eig_init(T1, ds, k, "top")
        ds, Ut, Kt, T1f, T2f = (x.to(dt) for x in (ds, Ut, Kt, T1, T2))
        Ms = torch.stack([mm["moms"][(o, i, side)] for o in win]).to(dev, dt)
        ref2 = dense_step(Ms, sym_pow(T2f, -0.5))
        err = lambda ds_, U_, K_: cos_err(lowrank_step(Ms, ds_, U_, K_), ref2, T2f).mean().item()
        Tis, Th = sym_pow(T1f, -0.5), sym_pow(T1f, 0.5)
        r = Ms.shape[-2]
        mk = lambda n: (lambda G: (G @ Th, msign(G) @ Tis))(torch.randn(n, r, d, dtype=dt, device=dev, generator=gen))
        Sev, Rev = mk(a.syn_eval)
        fq = fit_oracle(Sev, Rev, ds, [("fa_top", Ut, Kt, ds)], a.iters, a.lr, free_diag=True,
                        batch_fn=lambda: mk(a.syn_batch), W=T1f)
        o = old.get((int(L), mod, side), {})
        row = dict(layer=int(L), module=mod, side=side, d=d, fa_top=err(ds, Ut, Kt), oracle_fa=err(fq["ds"], fq["U"], fq["K"]),
                   oracle_fa_it=fq.get("it"), oracle_old=o.get("oracle_q"), polon=o.get("polon"), dense_floor=o.get("dense"),
                   sec=time.time() - t0)
        rows.append(row)
        print(json.dumps({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in row.items()}), flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(rows, open(a.out, "w"), indent=1)
    print(f"FA_ORACLE_REFIT_OK rows {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
