"""Real-checkpoint test of the FA diagonal with polon's OWN estimate (no truth in the metric): post-process polon's saved
metric Q̂ = D^1/2 (I + U (K - 1) Uᵀ) D^1/2 (step-8000 refresh state, mm["fixed"]) by factor-analysis iterations on Q̂
itself, D <- diag(Q̂ - ΛΛᵀ) (fa_diag_measured.fa_update with T = Q̂), then re-pick the top-k of D^-1/2 Q̂ D^-1/2 with
fill at 1. The sketch and its subspace are unchanged: this is the cheapest estimator-level form (an O(dk²) operation on
polon's state in an implementation; dense here). Scored like fa_diag_measured.py: T₂-weighted 1 - cos to the pass-2 dense
step on the real window momenta (T₂ = c_a T_pass2 + c_b I).

    python scripts/diag/fa_polon_real.py --only <sides> --out <json>
"""
import argparse
import json
import os
import sys
import time

import torch

from lora_playground.metric_oracle import cos_err, dense_step, eig_init, lowrank_step, sym_pow

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from fa_diag_measured import fa_update  # noqa: E402
from head_block_score import truth  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/moms8000_every10_live.pt")
    ap.add_argument("--acc2", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p2.pt")
    ap.add_argument("--only", required=True)
    ap.add_argument("--iters", default="1,2,4,8")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, dt = torch.device("cuda"), torch.float32
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    pay2 = torch.load(a.acc2, map_location="cpu", weights_only=False, mmap=True)
    names = {v: k_ for k_, v in mm["names"].items()}
    win = sorted({o for o, _, _ in mm["moms"]})[1:]
    its = sorted(int(x) for x in a.iters.split(","))
    rows = []
    for s in a.only.split(","):
        t0 = time.time()
        L, mod, side = s.split(".")
        i = names[(int(L), mod)]
        fx = mm["fixed"][(i, side)]
        D, q, U, K = (fx[x].to(dev).double() for x in ("D", "q", "U", "K"))
        ca, cb = torch.linalg.lstsq(torch.stack([q, torch.ones_like(q)], 1), D.unsqueeze(1)).solution.squeeze(1).tolist()
        d, k = D.numel(), U.shape[1]
        T2 = ca * truth(pay2, i, side, dev)[0].double() + cb * torch.eye(d, dtype=torch.float64, device=dev)
        ds = D.sqrt()
        Qh = ds[:, None] * (torch.eye(d, dtype=torch.float64, device=dev) + U @ torch.diag(K - 1) @ U.T) * ds[None, :]
        Ms = torch.stack([mm["moms"][(o, i, side)] for o in win]).to(dev, dt)
        T2f = T2.to(dt)
        ref2 = dense_step(Ms, sym_pow(T2f, -0.5))
        err = lambda ds_, U_, K_: cos_err(lowrank_step(Ms, ds_.to(dt), U_.to(dt), K_.to(dt)), ref2, T2f).mean().item()
        row = dict(layer=int(L), module=mod, side=side, d=d, k=k, polon=err(ds, U, K))
        Dc, done = D.clone(), 0
        for n in its:
            while done < n:
                Dc = fa_update(Qh, Dc, k, 1e-3 * D.mean())
                done += 1
            Ut, Kt = eig_init(Qh, Dc.sqrt(), k, "top")
            row[f"fa{n}"] = err(Dc.sqrt(), Ut, Kt)
        # FA with the REAL diagonal: polon's D already is the damped diag of T (D = c_a q + c_b), and polon's model of
        # T is D + D^1/2 U (K - 1) Uᵀ D^1/2 (whose diagonal exceeds D). FA model: Ψ = D - diag(Λ Λᵀ), Λ Λᵀ = D^1/2 U
        # (K - 1)₊ Uᵀ D^1/2 (polon's Λ), metric Ψ + Λ Λᵀ re-expressed as Ψ^1/2 (I + U' (K' - 1) U'ᵀ) Ψ^1/2.
        Kp = (K - 1).clamp_min(0)
        for fl in (0.05, 0.2):
            Psi = (D - D * (U ** 2 * Kp).sum(1)).clamp_min(fl * D)
            W = (ds / Psi.sqrt())[:, None] * U * Kp.sqrt()
            Qw, Rw = torch.linalg.qr(W)
            e, Vw = torch.linalg.eigh(Rw @ Rw.T)
            row[f"faq_floor{fl}"] = err(Psi.sqrt(), Qw @ Vw, 1 + e)
            row[f"faq_floor{fl}_frac"] = (Psi <= fl * D * 1.0001).double().mean().item()
        row["sec"] = time.time() - t0
        rows.append(row)
        print(json.dumps({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in row.items()}), flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(rows, open(a.out, "w"), indent=1)
    print(f"FA_POLON_REAL_OK rows {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
