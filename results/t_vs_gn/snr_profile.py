"""Signal-to-noise of the mean gradient against curvature, per side, on one rule's own lr-0.12 run.
Modes: eigenvectors u_j of the sampled-target Fisher F (centred, both halves pooled) at w̄, eigenvalue h_j (curvature).
Per mode, with G^(a) the mean gradient (r x d rows; A side: A, B side: Bᵀ) from independent batch sets a and T the
empirical second moment E[ZᵀZ], Z = g/√r:
  S_j  = (G^(1) u_j)·(G^(2) u_j) / r          (unbiased: the two sets share no batches)
  N_j  = u_jᵀ T u_j − S_j                       (per-batch noise)
Two signals: "now" (G^(1), G^(2) = the two share dirs at the same w̄) and "persist" (G^(1) at w̄ of step t,
G^(2) at w̄ of step t2, projected on the step-t modes: signal that survives between the two times).
Bins: 12 log-spaced bins of h over the top 95% of the spectrum's mass range; per bin SNR = Σ S / Σ N;
slope β = OLS of log SNR_bin on log h_bin over bins with Σ S > 0; CI from 400 bootstrap resamples of modes.
--synthetic: replace S with a planted profile S_j = N_j · s0 · (h_j/h_med)^β0 (+ product noise of the measured size)
and report the recovered β, to show the estimator can see a slope.
usage: python snr_profile.py <rule> <shares t: d1,d2> <shares t2: d1,d2> <out json> [--synthetic β0]"""
import json
import os
import sys

import torch

dev = "cuda" if torch.cuda.is_available() else "cpu"
rule, sh_t, sh_2, outp = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(","), sys.argv[4]
SYN = float(sys.argv[sys.argv.index("--synthetic") + 1]) if "--synthetic" in sys.argv else None
gen = torch.Generator(device="cpu").manual_seed(0)


def load(d, stem):
    return torch.load(os.path.join(d, stem + ".pt"), weights_only=False, map_location=dev)


def slope(lh, S, N, idx=None):
    if idx is not None:
        lh, S, N = lh[idx], S[idx], N[idx]
    edges = torch.linspace(lh.min().item(), lh.max().item() + 1e-9, 13, dtype=lh.dtype)
    xs, ys = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (lh >= a) & (lh < b)
        if m.sum() < 3:
            continue
        s, n = S[m].sum(), N[m].sum()
        if s > 0 and n > 0:
            xs.append(lh[m].mean()); ys.append(torch.log(s / n))
    if len(xs) < 3:
        return float("nan")
    x = torch.stack(xs); y = torch.stack(ys)
    x = x - x.mean()
    return ((x * (y - y.mean())).sum() / x.square().sum()).item()


stems = sorted(set(s[:-3] for s in os.listdir(sh_t[0]) if s.startswith("L")) &
               set(s[:-3] for s in os.listdir(sh_2[0]) if s.startswith("L")))
res = []
for stem in stems:
    P = [load(d, stem) for d in sh_t]; Q = [load(d, stem) for d in sh_2]
    name, s = P[0]["name"], P[0]["side"]
    r = P[0]["zsum_emp"].shape[0]
    n = [sum(p["n_half"]) for p in P]
    G = [p["zsum_emp"].double() * r ** 0.5 / ni for p, ni in zip(P, n)]
    G2 = sum(q["zsum_emp"].double() for q in Q) * r ** 0.5 / sum(sum(q["n_half"]) for q in Q)
    nt = sum(n)
    T = sum(p["emp_h0"].double() * p["n_half"][0] + p["emp_h1"].double() * p["n_half"][1] for p in P) / nt
    Fm = sum(p["fish_h0"].double() * p["n_half"][0] + p["fish_h1"].double() * p["n_half"][1] for p in P) / nt
    zf = sum(p["zsum_fish"].double() for p in P) / nt
    Fm = Fm - zf.T @ zf
    h, U = torch.linalg.eigh(Fm)
    keep = h > h.max() * 1e-6
    h, U = h[keep], U[:, keep]
    TU = (U * (T @ U)).sum(0)
    out = {"name": name, "side": s, "n_modes": int(keep.sum())}
    for tag, (Ga, Gb) in (("now", (G[0], G[1])), ("persist", ((G[0] + G[1]) / 2, G2))):
        S = ((Ga @ U) * (Gb @ U)).sum(0) / r
        N = TU - S.clamp_min(0)
        if SYN is not None:
            noise = S - S.mean()          # keep the measured product noise, plant the profile
            S = N * 0.02 * (h / h.median()) ** SYN + noise * 0.1
        lh = torch.log(h)
        b = slope(lh.cpu(), S.cpu(), N.cpu())
        boots = []
        for _ in range(400):
            idx = torch.randint(0, h.numel(), (h.numel(),), generator=gen)
            boots.append(slope(lh.cpu(), S.cpu(), N.cpu(), idx))
        boots = torch.tensor([x for x in boots if x == x])
        out[f"beta_{tag}"] = b
        out[f"ci_{tag}"] = [torch.quantile(boots, 0.05).item(), torch.quantile(boots, 0.95).item()] if len(boots) else None
        out[f"snr_{tag}"] = (S.sum() / N.sum()).item()
    res.append(out)
    print(f"== {rule} {stem} β_now {out['beta_now']:+.2f} {out['ci_now']} β_persist {out['beta_persist']:+.2f} "
          f"{out['ci_persist']} SNR now {out['snr_now']:.3f} persist {out['snr_persist']:.3f}", flush=True)
json.dump(res, open(outp, "w"), indent=1)
print("SNR_PROFILE_OK", rule, len(res), "synthetic" if SYN is not None else "")
