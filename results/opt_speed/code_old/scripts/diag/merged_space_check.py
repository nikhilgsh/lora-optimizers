"""Does scoring the factor update (r side identity) instead of its contribution to the merged update ΔW = B ΔA + ΔB A
change the ranking of d-side metric candidates?

A side: <B ΔA, B ΔA'> weights the r side by BᵀB; B side: <ΔB A, ΔB' A> weights it by A Aᵀ. Per module side at the
step-8000 checkpoint: the spread of that r x r weight (condition number, effective rank), and each candidate's T-weighted
step error (window momenta, reference = dense step) with r-side weight identity (what oracle_window / surrogate_check
report) vs the factor's r-side weight, <X, Y> = tr(W_r X T̃ Yᵀ). Spearman between the two rankings per side.

    python scripts/diag/merged_space_check.py --ckpt <ckpt> --moms m.pt --acc a.pt,b.pt --out <json>
"""
import argparse
import glob
import json
import os
import sys

import torch
from safetensors import safe_open

from lora_playground.metric_oracle import candidate_forms, dense_step, lowrank_step, sym_pow

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge  # noqa: E402
from head_block_score import truth  # noqa: E402


def wcos_err(X, Y, Wr, Wd):
    """1 - cos with <X, Y> = tr(Wr X Wd Yᵀ), X, Y (..., r, d)."""
    ip = lambda P, R: ((Wr @ P @ Wd) * R).sum((-2, -1))
    return 1 - ip(X, Y) / torch.sqrt(ip(X, X) * ip(Y, Y))


def spearman(x, y):
    rx = torch.tensor(x).argsort().argsort().double()
    ry = torch.tensor(y).argsort().argsort().double()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return (rx * ry).sum().item() / (rx.norm() * ry.norm()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--moms", required=True)
    ap.add_argument("--acc", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, dt = torch.device("cuda"), torch.float32
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    moms, fixed, names = mm["moms"], mm["fixed"], mm["names"]
    pay = merge([torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")])
    files = glob.glob(os.path.join(a.ckpt, "adapter", "*.safetensors"))
    assert files, f"no adapter safetensors under {a.ckpt}/adapter"
    fac = {}
    with safe_open(files[0], "pt") as h:
        keys = list(h.keys())
        for i, (L, mod) in names.items():
            ka = [k for k in keys if f"layers.{L}." in k and f".{mod}.lora_A" in k]
            kb = [k for k in keys if f"layers.{L}." in k and f".{mod}.lora_B" in k]
            assert len(ka) == 1 and len(kb) == 1, (L, mod, ka, kb)
            fac[i] = (h.get_tensor(ka[0]).to(dev, dt), h.get_tensor(kb[0]).to(dev, dt))
    win = sorted({o for o, _, _ in moms})[1:]
    rows = []
    for i, (L, mod) in sorted(names.items()):
        Af, Bf = fac[i]
        for side in "AB":
            f = fixed[(i, side)]
            D, q, U, K = (f[x].to(dev) for x in ("D", "q", "U", "K"))
            A_ = torch.stack([q, torch.ones_like(q)], 1)
            ca, cb = torch.linalg.lstsq(A_, D.unsqueeze(1)).solution.squeeze(1).tolist()
            d = D.numel()
            Tt = (ca * truth(pay, i, side, dev)[0] + cb * torch.eye(d, dtype=torch.float64, device=dev)).to(dt)
            Wr = Bf.T @ Bf if side == "A" else Af @ Af.T              # r x r weight of this side in ΔW (plain Frobenius)
            # curvature-weighted merged space: the other side's truth T_other (d_other x d_other) weights the output
            # (A side: Bᵀ T_out B) / input (B side: A T_in Aᵀ) of this side's contribution to ΔW
            To = truth(pay, i, "B" if side == "A" else "A", dev)[0].to(dt)
            Wc = Bf.T @ To @ Bf if side == "A" else Af @ To @ Af.T
            ev = torch.linalg.eigvalsh(Wr.double()).clamp_min(0)
            evc = torch.linalg.eigvalsh(Wc.double()).clamp_min(0)
            Ms = torch.stack([moms[(o, i, side)] for o in win]).to(dev, dt)
            refs = dense_step(Ms, sym_pow(Tt, -0.5))
            forms, _, _, _, _ = candidate_forms(Tt, D.to(dt), U.to(dt), K.to(dt), Ms, refs)
            I = torch.eye(Wr.shape[0], device=dev, dtype=dt)
            res = {n: dict(J_factor=wcos_err(lowrank_step(Ms, *fm), refs, I, Tt).mean().item(),
                           J_merged=wcos_err(lowrank_step(Ms, *fm), refs, Wr, Tt).mean().item(),
                           J_merged_curv=wcos_err(lowrank_step(Ms, *fm), refs, Wc, Tt).mean().item()) for n, fm in forms.items()}
            nc = list(res)
            row = dict(layer=L, module=mod, side=side, d=d, cond=(ev.max() / ev[ev > 0].min()).item(),
                       eff_rank=((ev.sum() ** 2) / (ev ** 2).sum()).item(),
                       cond_curv=(evc.max() / evc[evc > 0].min()).item(), eff_rank_curv=((evc.sum() ** 2) / (evc ** 2).sum()).item(),
                       r=Wr.shape[0], cand=res,
                       rho=spearman([res[n]["J_factor"] for n in nc], [res[n]["J_merged"] for n in nc]),
                       rho_curv=spearman([res[n]["J_factor"] for n in nc], [res[n]["J_merged_curv"] for n in nc]))
            rows.append(row)
            print(json.dumps(dict(side=f"{L}.{mod}.{side}", cond=round(row["cond"], 1), eff_rank=round(row["eff_rank"], 1),
                                  cond_curv=round(row["cond_curv"], 1), eff_rank_curv=round(row["eff_rank_curv"], 1),
                                  rho=round(row["rho"], 2), rho_curv=round(row["rho_curv"], 2),
                                  polon=(round(res["polon"]["J_factor"], 3), round(res["polon"]["J_merged"], 3),
                                         round(res["polon"]["J_merged_curv"], 3)))),
                  flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rows, open(a.out, "w"), indent=1)
    print(f"MERGED_SPACE_OK rows {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
