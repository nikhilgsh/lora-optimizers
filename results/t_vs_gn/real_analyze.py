"""Real-state step comparison on long_cand (cf_multi.py outputs real_at{250,500,750,1000}.pt + the step adapters).
Per t in {250, 500, 750} and rule in {cand, phi} (direction Δ = w_{t+1}^rule - w_t, both production steps from the same
optimizer state and batch):
  ΔᵀHΔ at w_t (sampled-target projections, κ-normalised; cf_pair_analyze.py's split: per-factor blocks, A-B within
  module, cross-module, attention-MLP), first-order -ḡ·Δ with ḡ from the NEIGHBOURING checkpoints' true-target means
  (t=250: 500; t=500: 250 and 750; t=750: 500 and 1000) = jiggle-free, and at w_t itself (contaminated), R = ΔᵀHΔ/(-ḡ·Δ);
  held-out one-step loss change L(w_t + Δ) - L(w_t) on 160 eval microbatches (paired between rules);
  A/B split per pair ρ_AB = ‖BΔA‖/‖ΔB A‖ and the A / B parts of the cross first-order term.
Paired bootstrap over batches (400) for R_phi - R_cand.
usage: python real_analyze.py <fut dir> <out json>"""
import json
import math
import os
import sys

import torch

sys.path.insert(0, "/mnt/home/nghosh/lora/scripts/analysis")   # sibling analysis script, not a package: its reader
from projected_snr import load_factors  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: t_vs_gn.py's PEFT reader
from t_vs_gn import adapter_factors  # noqa: E402

from lora_playground.checkpoint import read_checkpoint  # noqa: E402

F, outp = sys.argv[1], sys.argv[2]
D = {t: torch.load(os.path.join(F, f"real_at{t}.pt"), weights_only=False) for t in (250, 500, 750, 1000)}
NB = {250: [500], 500: [750], 750: [500, 1000]}     # the passes that carry each t's directions (real_at250 has only its own)


def col(t, name, kind):
    d = D[t]
    return d[f"S_{kind}"][:, d["names"].index(name)]                    # nb x M x 2


def quad(f, kap, attn):
    q = lambda x: (x.square() / kap).mean().item()
    tot = q(f.sum((1, 2)))
    blocks = sum(q(f[:, m, j]) for m in range(f.shape[1]) for j in (0, 1))
    modsum = sum(q(f[:, m].sum(1)) for m in range(f.shape[1]))
    am = tot - q((f.sum(2) * attn).sum(1)) - q((f.sum(2) * (1 - attn)).sum(1))
    return {"dHd": tot, "blocks": blocks, "AB_within": modsum - blocks, "cross_mod": tot - modsum, "attn_mlp": am}


res = {}
g = torch.Generator().manual_seed(0)
for t in (250, 500, 750):
    mods = D[t]["mods"]; attn = torch.tensor([".self_attn." in m for m in mods]).double()
    kap = D[t]["kappa"]
    row = {}
    for rule in ("cand", "phi"):
        nm = f"{rule}{t}"
        f = col(t, nm, "fish")
        qd = quad(f, kap, attn)
        tr_nb = [col(tn, nm, "true") for tn in NB[t]]
        c1x = sum(-x.sum((1, 2)).mean().item() for x in tr_nb) / len(tr_nb)
        c1A = sum(-x[:, :, 0].sum(1).mean().item() for x in tr_nb) / len(tr_nb)
        c1B = sum(-x[:, :, 1].sum(1).mean().item() for x in tr_nb) / len(tr_nb)
        c1w = -col(t, nm, "true").sum((1, 2)).mean().item()
        row[rule] = {**qd, "c1_cross": c1x, "c1_cross_A": c1A, "c1_cross_B": c1B, "c1_within": c1w,
                     "R_cross": qd["dHd"] / c1x, "R_within": qd["dHd"] / c1w}
    # paired bootstrap of R_phi - R_cand (resample batches jointly at w_t and at the neighbours)
    dR = []
    for _ in range(400):
        rs = {}
        for rule in ("cand", "phi"):
            nm = f"{rule}{t}"
            i0 = torch.randint(0, kap.numel(), (kap.numel(),), generator=g)
            f = col(t, nm, "fish")[i0]
            q = (f.sum((1, 2)).square() / kap[i0]).mean().item()
            c1 = 0.0
            for tn in NB[t]:
                x = col(tn, nm, "true"); ii = torch.randint(0, x.shape[0], (x.shape[0],), generator=g)
                c1 += -x[ii].sum((1, 2)).mean().item() / len(NB[t])
            rs[rule] = q / c1
        dR.append(rs["phi"] - rs["cand"])
    row["R_phi_minus_cand_ci90"] = torch.quantile(torch.tensor(dR), torch.tensor([0.05, 0.95])).tolist()
    h = D[t]["heldout"]; Lv = h["L"]; nmh = h["names"]
    dl = {n: Lv[:, 1 + i] - Lv[:, 0] for i, n in enumerate(nmh)}
    pc, pp = dl[f"cand{t}"], dl[f"phi{t}"]
    row["heldout"] = {"dL_cand": pc.mean().item(), "dL_phi": pp.mean().item(), "se_cand": (pc.std() / len(pc) ** 0.5).item(),
                      "se_phi": (pp.std() / len(pp) ** 0.5).item(), "phi_minus_cand": (pp - pc).mean().item(),
                      "phi_minus_cand_se": ((pp - pc).std() / len(pc) ** 0.5).item(), "n": len(pc)}
    # A/B split per pair from the adapters
    w0 = {n: (B.double(), A.double()) for n, (B, A) in adapter_factors(read_checkpoint(os.path.join(F, f"ckpt_step{t}.copy"), adapter_in_memory=True)["adapter"]).items()}
    lr_ = {}
    for rule in ("cand", "phi"):
        w1 = load_factors(os.path.join(F, f"real_{rule}_{t}", f"adapter_step{t + 1}.safetensors"), "cpu")
        rho = {}
        for n in w0:
            B, A = w0[n]; dB = w1[n][0].double() - B; dA = w1[n][1].double() - A
            t1 = ((B.T @ B) * (dA @ dA.T)).sum(); t2 = ((dB.T @ dB) * (A @ A.T)).sum()
            rho[n] = (t1.sqrt() / t2.sqrt()).item()
        lr_[rule] = rho
    lrr = torch.tensor([math.log(lr_["phi"][n] / lr_["cand"][n]) for n in w0])
    k = int((lrr > 0).sum()); n_ = len(lrr)
    p = sum(math.comb(n_, j) for j in range(n_ + 1) if abs(j - n_ / 2) >= abs(k - n_ / 2)) / 2 ** n_
    row["ab_split"] = {"median_log_rho_ratio": lrr.median().item(),
                       "iqr": torch.quantile(lrr, torch.tensor([0.25, 0.75], dtype=lrr.dtype)).tolist(),
                       "frac_phi_toward_A": k / n_, "sign_p": p,
                       "median_rho_cand": torch.tensor(list(lr_["cand"].values())).median().item(),
                       "median_rho_phi": torch.tensor(list(lr_["phi"].values())).median().item()}
    res[str(t)] = row
    c, ph = row["cand"], row["phi"]
    print(f"== t={t} R_cross cand {c['R_cross']:.3f} phi {ph['R_cross']:.3f} (Δ CI {row['R_phi_minus_cand_ci90']}) | R_within "
          f"{c['R_within']:.3f}/{ph['R_within']:.3f} | cross-mod share {c['cross_mod'] / c['dHd']:.2f}/{ph['cross_mod'] / ph['dHd']:.2f} "
          f"| heldout dL cand {row['heldout']['dL_cand']:+.2e} phi {row['heldout']['dL_phi']:+.2e} phi-cand "
          f"{row['heldout']['phi_minus_cand']:+.2e}±{row['heldout']['phi_minus_cand_se']:.1e} | ab median log ratio "
          f"{row['ab_split']['median_log_rho_ratio']:+.4f} frac {row['ab_split']['frac_phi_toward_A']:.2f} p {row['ab_split']['sign_p']:.2g}",
          flush=True)
json.dump(res, open(outp, "w"), indent=1)
print("REAL_ANALYZE_OK")
