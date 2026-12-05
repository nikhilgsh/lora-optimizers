"""Per-mode d-side signal-to-noise vs curvature, at w400 and w̄, from the saved share sums (no new runs).
Basis 1: eigenvectors q_j of C_d (the d-side noise factor; ∝ curvature under (A6)), λ_j its eigenvalues.
Basis 2: eigenvectors of N_tok·T_fish at the same point (T_share fish at w400; CF_share fbar at w̄), λ_j its eigenvalues.
Per mode: signal g_j² = Σ_rows (Ḡ1 q_j)(Ḡ2 q_j) (split-half: Ḡ1 = shares {1,2}, Ḡ2 = {3,4}; unbiased);
noise_j = q_jᵀ Cd_raw q_j (= tr(C_r) λ_j in basis 1; Cd_raw = E ξᵀξ, the per-B16-batch noise energy of mode j);
SNR_j = g_j² / noise_j. Bins: log-spaced in λ (10, merged until ≥ 64 modes each); per bin mean λ, SNR = Σg²/Σnoise,
split-half error |SNR(shares 1 vs 2) - SNR(3 vs 4)|. Fit log SNR = s log λ + b over bins with SNR > 0 (OLS); CI from
200 bootstrap resamples of modes within bins; slope without the top bin; residual rms.
usage: python snr_modes.py <w400 dirs> <w̄ dirs> <T_share dirs> <CF_share dirs> <out json>"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: jfun.py's helpers
from jfun import dev, moments  # noqa: E402
from jfun_bar import load  # noqa: E402

N_TOK = 23401.0


def bins_of(lam, nmin=64, nb=10):
    lo, hi = lam.clamp_min(lam.max() * 1e-12).log10().min().item(), lam.log10().max().item()
    edges = torch.linspace(lo, hi + 1e-9, nb + 1, dtype=torch.float64)
    idx = torch.bucketize(lam.clamp_min(lam.max() * 1e-12).log10().cpu(), edges[1:-1])
    groups = [torch.nonzero(idx == k).flatten() for k in range(nb)]
    out, cur = [], torch.tensor([], dtype=torch.long)
    for g in groups:                                   # merge adjacent bins until each has >= nmin modes
        cur = torch.cat([cur, g])
        if len(cur) >= nmin:
            out.append(cur); cur = torch.tensor([], dtype=torch.long)
    if len(cur):
        if out:
            out[-1] = torch.cat([out[-1], cur])
        else:
            out.append(cur)
    return out


def fit(x, y):
    X = torch.stack([x, torch.ones_like(x)], 1)
    sol = torch.linalg.lstsq(X, y[:, None]).solution[:, 0]
    res = y - X @ sol
    return sol[0].item(), res.square().mean().sqrt().item()


def analyse(Q, lam, Ga, Gc, Gd, Cd_raw):
    """Q (d x d) basis, lam (d,) its curvature proxy; Ga,Gb = full split halves; Gc/Gd pairs for the half error."""
    lam, Q = lam.cpu(), Q
    noise = torch.einsum("dj,de,ej->j", Q, Cd_raw, Q).cpu()
    gp = lambda X, Y: ((X @ Q) * (Y @ Q)).sum(0).cpu()
    g2, gh1, gh2 = gp(*Ga), gp(*Gc), gp(*Gd)
    B = bins_of(lam)
    rows = []
    for b in B:
        rows.append({"n": len(b), "lam": lam[b].mean().item(), "snr": (g2[b].sum() / noise[b].sum()).item(),
                     "snr_h1": (gh1[b].sum() / noise[b].sum()).item(), "snr_h2": (gh2[b].sum() / noise[b].sum()).item()})
    for rw in rows:
        rw["err"] = abs(rw["snr_h1"] - rw["snr_h2"])
    pos = [i for i, rw in enumerate(rows) if rw["snr"] > 0]
    x = torch.tensor([rows[i]["lam"] for i in pos]).log(); y = torch.tensor([rows[i]["snr"] for i in pos]).log()
    s, rms = fit(x, y) if len(pos) >= 3 else (float("nan"), float("nan"))
    s_drop = fit(x[:-1], y[:-1])[0] if len(pos) >= 4 and pos[-1] == len(rows) - 1 else (fit(x, y)[0] if len(pos) >= 3 else float("nan"))
    g = torch.Generator().manual_seed(0); bs = []
    for _ in range(200):
        xs, ys = [], []
        for b in B:
            bb = b[torch.randint(0, len(b), (len(b),), generator=g)]
            sn = g2[bb].sum() / noise[bb].sum()
            if sn > 0:
                xs.append(lam[bb].mean().log()); ys.append(sn.log())
        if len(xs) >= 3:
            bs.append(fit(torch.stack(xs), torch.stack(ys))[0])
    bst = torch.tensor(bs)
    sh = []
    for key in ("snr_h1", "snr_h2"):
        p2 = [i for i, rw in enumerate(rows) if rw[key] > 0]
        sh.append(fit(torch.tensor([rows[i]["lam"] for i in p2]).log(), torch.tensor([rows[i][key] for i in p2]).log())[0]
                  if len(p2) >= 3 else float("nan"))
    snrs = [rw["snr"] for rw in rows]
    mono = all(a >= b for a, b in zip(snrs, snrs[1:])) or all(a <= b for a, b in zip(snrs, snrs[1:]))
    return {"bins": rows, "n_bins_nonpos": len(rows) - len(pos), "slope": s, "slope_ci90": torch.quantile(bst, torch.tensor([0.05, 0.95], dtype=bst.dtype)).tolist() if len(bst) else None,
            "slope_drop_top": s_drop, "slope_h1": sh[0], "slope_h2": sh[1], "resid_rms_log": rms, "monotone": mono}


def point(P, Tf):
    Ga = (moments(P[:2], 0)[0], moments(P[2:], 0)[0])
    Gc = (moments(P[:1], 0)[0], moments(P[1:2], 0)[0]); Gd = (moments(P[2:3], 0)[0], moments(P[3:], 0)[0])
    n = sum(p["n"] for p in P); G = moments(P, 0)[0]
    Cd_raw = (sum(p["sGtG"] for p in P) / n - G.T @ G) * n / (n - 1)
    out = {}
    lam, Q = torch.linalg.eigh(0.5 * (Cd_raw + Cd_raw.T))
    out["Cd_basis"] = analyse(Q, lam.clamp_min(0), Ga, Gc, Gd, Cd_raw)
    if Tf is not None:
        lt, Qt = torch.linalg.eigh(0.5 * (Tf + Tf.T) * N_TOK)
        out["Tfish_basis"] = analyse(Qt, lt.clamp_min(0), Ga, Gc, Gd, Cd_raw)
    return out


def tfish(dirs, stem, kind):
    tot, n = 0, 0
    for dd in dirs:
        o = torch.load(os.path.join(dd, stem + ".pt"), weights_only=False, map_location=dev)
        for h in (0, 1):
            tot = tot + o[f"{kind}_h{h}"].to(torch.float64) * o["n_half"][h]
        n += sum(o["n_half"])
    return tot / n


def main():
    d4, db, dt, dc, outp = [x.split(",") for x in sys.argv[1:5]] + [sys.argv[5]]
    stems = sorted(s[:-3] for s in os.listdir(db[0]) if s.startswith("L"))
    stems.sort(key=lambda t: ("down_proj" in t or "up_proj" in t, t))
    res = []
    for stem in stems:
        P4, (name, side, r) = load(d4, stem); Pb, _ = load(db, stem)
        row = {"name": name, "side": side, "w400": point(P4, tfish(dt, stem, "fish")), "wbar": point(Pb, tfish(dc, stem, "fbar"))}
        res.append(row)
        f = lambda p, b: f"{row[p][b]['slope']:+.2f} [{row[p][b]['slope_ci90'][0]:+.2f},{row[p][b]['slope_ci90'][1]:+.2f}] drop {row[p][b]['slope_drop_top']:+.2f} rms {row[p][b]['resid_rms_log']:.2f} mono {row[p][b]['monotone']}"
        print(f"== {stem} s Cd-basis w̄ {f('wbar', 'Cd_basis')} | w400 {f('w400', 'Cd_basis')} | Tfish w̄ {f('wbar', 'Tfish_basis')}", flush=True)
        json.dump(res, open(outp, "w"), indent=1)
        torch.cuda.empty_cache()
    print("SNR_MODES_OK", len(res))


if __name__ == "__main__":
    main()
