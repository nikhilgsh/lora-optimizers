"""Edge test at the real scale, per side, from the central-flow data (cf.py) and the saved iterates.

Scale of H. Z_b = g_b / sqrt(r), g_b the factor gradient of one B16 step's loss = sum over its 4 microbatches of
(token-mean CE) / 4. With targets drawn from p the per-token gradients are independent given the inputs, with zero
mean and second moment GN_t (softmax CE: Fisher = Gauss-Newton), so
    E[vec g_b vec g_bᵀ] = sum_mb (1 / (16 n_mb²)) sum_{t in mb} GN_t  ≈  H / N_tok,
H = the token-mean GN of the training loss, N_tok = 16 n̄ the tokens of one B16 batch (exact when the 4 microbatches
carry equal token counts; packed sequences, so they nearly do). Under the d-side Kronecker form H ≈ I_r ⊗ H_d,
E[g_bᵀ g_b] = r H_d / N_tok, so  H_d = N_tok · T_fish  (T_fish = E Z_bᵀZ_b at w̄, centred; the 1/sqrt(r) cancels).
Statistics, per side (rows of the factor: A side A (r x d_in), B side Bᵀ (r x d_out)):
 (a) direct, rule-free, on the ACTUAL applied updates of the Phi run Δ_t = X_{t+1} - X_t (t = 401..439):
     c2 = tr(Δ H_d Δᵀ) (twice the second-order loss change), c1 = -tr(ḡ Δᵀ) (first-order decrease, ḡ = sqrt(r) Z̄ the
     true-target mean gradient at w̄); R = Σ_t c2 / Σ_t c1. Along Δ the loss change is -c1 + c2/2: R = 1 is the
     optimal step length, R = 2 the edge (no decrease), R > 2 an increase. Also per top-10 eigenvector v_i of H_d:
     R_i = Σ_t λ_i ‖Δ_t v_i‖² / Σ_t (-(ḡ v_i)·(Δ_t v_i)).
 (b) per rule Y (Y_Φ: D = oiD, Y_cand: D = oim; shared U, K, ℓ of the step-400 checkpoint): λ_i = top-10 eigenvalues of
     Y^1/2 H_d Y^1/2, ε = mean_t ‖Δ_t‖_F / ‖ḡ Y‖_F (the step of a linear preconditioned update -ε ḡ Y matched in
     Frobenius norm to the applied one), reported as ε λ_i and ε γ λ_i (γ = (1-β1)(1+2β1)/(1+β1) = 0.147, β1 = 0.9)
     against the edge 2.
usage: python cf_edge.py --cf <dir1,...> --iter_dir <dir> --ckpt <ckpt> --tokens_json <accum_meta.json,...> --out <json>
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: analyze.py's helpers
from analyze import ORDER, eigh_desc, tracker_Y  # noqa: E402

from lora_playground.checkpoint import read_checkpoint  # noqa: E402

B1 = 0.9
GAM = (1 - B1) * (1 + 2 * B1) / (1 + B1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cf", required=True)
    ap.add_argument("--iter_dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokens_json", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    tj = [json.load(open(p)) for p in a.tokens_json.split(",")]
    N_tok = sum(t["tokens"]["n"] for t in tj) / sum(t["args"]["n_batches"] for t in tj)
    print(f"N_tok per B16 batch {N_tok:.0f}", flush=True)
    ps_all = read_checkpoint(a.ckpt)["payload"]["pair_state"]
    paths = sorted(glob.glob(os.path.join(a.iter_dir, "adapter_step*.safetensors")),
                   key=lambda p: int(re.search(r"step(\d+)", p).group(1)))
    handles = [safe_open(p, "pt") for p in paths]
    keys = list(handles[0].keys())
    cfd = a.cf.split(",")
    stems = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(cfd[0], "L*.pt")))
    res = []
    for stem in stems:
        parts = [torch.load(os.path.join(td, stem + ".pt"), weights_only=False, map_location=dev) for td in cfd]
        n, s = parts[0]["name"], parts[0]["side"]
        nb = sum(sum(q["n_half"]) for q in parts)
        Tf = sum(q["fbar_h0"].to(dev, torch.float64) * q["n_half"][0] + q["fbar_h1"].to(dev, torch.float64) * q["n_half"][1]
                 for q in parts) / nb
        zf = sum(q["zsum_fbar"].to(dev, torch.float64) for q in parts) / nb
        zb = sum(q["zsum_bar"].to(dev, torch.float64) for q in parts) / nb
        del parts
        r = zb.shape[0]
        Hd = N_tok * (Tf - zf.T @ zf) * (nb / (nb - 1))
        gbar = r ** 0.5 * zb                                              # r x d, true-target mean gradient at w̄
        key = next(k for k in keys if k.endswith(f"{n}[default].{s}"))
        X = [h.get_tensor(key).to(dev, torch.float64) for h in handles]
        X = [x if s == "A" else x.T for x in X]                           # rows: r x d
        D = [X[t + 1] - X[t] for t in range(len(X) - 1)]
        Xbar = sum(X) / len(X)
        # scale check: with Σ_k (X_k - X̄) = 0 the first-order term cancels in the mean, so
        # mean_k L(w_k) - L(w̄) ≈ mean_k ½ (w_k - w̄)ᵀ H (w_k - w̄); this side's diagonal-block share of it:
        q_osc = sum(0.5 * ((x - Xbar) @ Hd * (x - Xbar)).sum() for x in X).item() / len(X)
        lam, V = eigh_desc(Hd)
        c2 = sum((Dt @ Hd * Dt).sum() for Dt in D).item()
        c1 = sum(-(gbar * Dt).sum() for Dt in D).item()
        Vk = V[:, :10]
        c2i = sum(((Dt @ Vk) ** 2).sum(0) for Dt in D) * lam[:10]
        c1i = sum(-((gbar @ Vk) * (Dt @ Vk)).sum(0) for Dt in D)
        row = {"name": n, "side": s, "d": Hd.shape[0], "N_tok": N_tok, "n_batches": nb, "steps": len(D),
               "R": c2 / c1, "q_osc_half_dHd": q_osc, "c1_sum": c1, "c2_sum": c2, "lam_H_top10": lam[:10].tolist(),
               "R_top10": (c2i / c1i).tolist(),
               "frac_c2_top10": (c2i.sum() / c2).item(),
               "dnorm_mean": sum(Dt.norm() for Dt in D).item() / len(D)}
        L = int(re.search(r"layers\.(\d+)", n).group(1)); st = ps_all[7 * L + ORDER.index(n.split(".")[-1])]
        ps = {k: st[f"lroi{k}_{s}"].to(dev, torch.float64) for k in ("U", "K", "l")}
        row["rules"] = {}
        for rule, kk in (("phi", "D"), ("cand", "m")):
            S = tracker_Y(ps, st[f"lroi{kk}_{s}"].to(dev, torch.float64))
            Y = S @ S.T
            lY = torch.linalg.eigvalsh(S.T @ Hd @ S).flip(0)[:10]
            eps = row["dnorm_mean"] / (gbar @ Y).norm().item()
            row["rules"][rule] = {"lam_top10": lY.tolist(), "eps": eps,
                                  "eps_lam_top10": (eps * lY).tolist(), "eps_gam_lam_top10": (eps * GAM * lY).tolist()}
        res.append(row)
        P, C = row["rules"]["phi"], row["rules"]["cand"]
        print(f"== {stem} q_osc {q_osc:.3g} R {row['R']:.3f} c1/step {c1 / len(D):.3g} c2/step {c2 / len(D):.3g} R_top10 {[round(x, 2) for x in row['R_top10'][:5]]} "
              f"| eps*lam1 phi {P['eps_lam_top10'][0]:.3g} cand {C['eps_lam_top10'][0]:.3g} "
              f"(eps*gam*lam1 {P['eps_gam_lam_top10'][0]:.3g} / {C['eps_gam_lam_top10'][0]:.3g}) {time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    print("EDGE_OK", len(res), f"wall {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
