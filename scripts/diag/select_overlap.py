"""How many of the k kept refresh directions change if the KL selection score is replaced?

At a checkpoint of a kl-lowrank-polar-lora run, every (shape group, side) is fitted as the next refresh would
(_refresh_fit: Nyström of the stored sketch, re-based, Rayleigh-Ritz matrix Kfull, l x l); its eigenvalues lam are the
candidates. Scores: kl = lam - 1 - log lam (production), regret = (sqrt(lam) - 1)^2, inv = (lam - 1)^2 / lam.
Reported per module side: overlap |S_kl ∩ S_alt| / k of the top-k sets, and the fraction of kept directions with lam < 1.

    python scripts/diag/select_overlap.py --ckpt <ckpt_stepN> --out <json>
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import load_frozen  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fz = load_frozen(a.ckpt, list(range(16)), torch.device("cuda"))
    opt, named = fz["opt"], fz["named"]
    step = int(opt.pair_state[0]["step"])
    rows = []
    with torch.no_grad():
        for idxs, gkey in opt._lr_groups.items():
            for side, dkey in (("A", "Q"), ("B", "P")):
                s = opt._lr_store[(gkey, side)]
                js = list(range(len(idxs)))
                fit = opt._refresh_fit(idxs, js, side, dkey, s, step)
                Kf, k = fit[2], fit[6]
                lam = torch.linalg.eigvalsh(0.5 * (Kf + Kf.transpose(-2, -1))).clamp_min(1e-8)
                sc = {"kl": lam - 1 - lam.log(), "regret": (lam.sqrt() - 1) ** 2, "inv": (lam - 1) ** 2 / lam}
                top = {n: v.topk(k, dim=-1).indices for n, v in sc.items()}
                for t, j in enumerate(js):
                    mod = named[idxs[j]][2].split(".")[-1].split("[")[0]
                    S = {n: set(v[t].tolist()) for n, v in top.items()}
                    kept_kl = lam[t][top["kl"][t]]
                    rows.append(dict(pair=idxs[j], module=mod, side=side, k=k, ell=lam.shape[-1],
                                     ov_regret=len(S["kl"] & S["regret"]) / k, ov_inv=len(S["kl"] & S["inv"]) / k,
                                     frac_lt1_kl=(kept_kl < 1).float().mean().item(),
                                     frac_lt1_all=(lam[t] < 1).float().mean().item(),
                                     lam_min=lam[t].min().item(), lam_max=lam[t].max().item()))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(ckpt=a.ckpt, step=step, rows=rows), open(a.out, "w"), indent=1)
    by = {}
    for r in rows:
        by.setdefault(f"{r['module']}_{r['side']}", []).append(r)
    med = lambda x: sorted(x)[len(x) // 2]
    print(f"step {step}; per module side, median over 16 layers")
    print(f"{'side':>12} {'ov regret':>9} {'ov inv':>7} {'kept<1 (kl)':>11} {'cand<1':>7} {'lam min':>8} {'lam max':>8}")
    for key, rr in sorted(by.items()):
        print(f"{key:>12} {med([r['ov_regret'] for r in rr]):9.2f} {med([r['ov_inv'] for r in rr]):7.2f} "
              f"{med([r['frac_lt1_kl'] for r in rr]):11.2f} {med([r['frac_lt1_all'] for r in rr]):7.2f} "
              f"{med([r['lam_min'] for r in rr]):8.3f} {med([r['lam_max'] for r in rr]):8.1f}")


if __name__ == "__main__":
    main()
