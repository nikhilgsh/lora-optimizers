"""Read-out of nqm_floor.py: measured pooled SNR (sum s2 / sum n) against the predicted NQM floor by bin, 4 states.
Bins: zbins.py z_tot = m_bin q1 T / eta_s (m_bin = 1 and 56), and the tau/theta0 bands of bands.py.
usage: python nqm_read.py <stride>"""
import math
import sys

import numpy as np

sys.path.insert(0, "/mnt/home/nghosh/lora/results/theta_pers_attrib")   # bootstrap: sibling script, not a package
from nqm_floor import C, EDGES, MS, N_TOK, NU, T  # noqa: E402

STEPS = [2000, 4500, 7500, 8500]
ETA = np.array([1 - s / T for s in STEPS])
BANDS = [(0, 1 / 9), (1 / 9, 1 / 3), (1 / 3, 3), (3, 9), (9, 1e300)]
GAM = 0.5772156649
stride = int(sys.argv[1])
D = {s: np.load(f"/mnt/home/nghosh/lora/results/theta_pers_attrib/nqm_floor_s{s}.npz") for s in STEPS}
VAR = [f"m{m:g}" for m in MS] + ["ck"]


def u_of(s):
    keys = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith(f"s{s}_cand|")})[::stride]
    th = []
    for k in keys:
        nb, s2b, d, tr, s_p, r, N, eta, cb = C[k + "|sc"]
        S = s_p * T / (2 * eta)
        th.append((r / N_TOK) / S * math.sqrt(NU * tr / (math.log(d) + GAM)))
    return D[s]["tau"] / np.array(th)[D[s]["sid"]]


def fit(y):
    X = np.stack([ETA, np.ones(4)], 1)
    w = 1 / np.abs(y)
    c, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    return c


def table(title, masks):
    print(f"\n=== {title}")
    for j, lab in enumerate(masks[STEPS[0]][1]):
        mk = {s: masks[s][0] == j for s in STEPS}
        cnt = np.mean([mk[s].sum() for s in STEPS])
        if cnt < 20:
            continue
        meas = np.array([D[s]["s2"][mk[s]].sum() / D[s]["n"][mk[s]].sum() for s in STEPS])
        a, b = fit(meas)
        print(f" {lab}: {cnt:.0f} dirs (of {len(D[STEPS[1]]['n'])})   measured SNR " + " ".join(f"{v:.2e}" for v in meas)
              + f" | ratios " + " ".join(f"{meas[k + 1] / meas[k]:.2f}" for k in range(3)) + f" | fit a {a:+.2e} b {b:+.2e}")
        for v in VAR:
            for dr in ("drift", "const"):
                if dr == "const" and v not in ("m1", "m56", "ck"):
                    continue
                p = np.array([(D[s]["n"][mk[s]] * D[s][f"snr_{v}_{dr}"][mk[s]]).sum() / D[s]["n"][mk[s]].sum()
                              for s in STEPS])
                pa, pb = fit(p)
                print(f"    {v:5s} {dr:5s} pred " + " ".join(f"{x:.2e}" for x in p) + "  pred/meas "
                      + " ".join(f"{x:.2f}" for x in p / meas) + "  ratios " + " ".join(f"{p[k + 1] / p[k]:.2f}" for k in range(3))
                      + f"  fit b {pb:+.2e} (b/a {pb / pa:+.2f}; meas b/a {b / a:+.2f})")


labs_z = [f"z[{EDGES[i]},{EDGES[i + 1]:g})" for i in range(len(EDGES) - 1)]
for mb in (1.0, 56.0):
    masks = {s: (np.digitize(mb * D[s]["q1"] * T / float(D[s]["eta"]), EDGES) - 1, labs_z) for s in STEPS}
    table(f"zbins binning, m_bin = {mb:g} (z_tot = m_bin q1 T/eta)", masks)
labs_u = [f"u[{lo:.2g},{hi:.2g})" for lo, hi in BANDS]
masks = {s: (np.searchsorted([lo for lo, _ in BANDS][1:], u_of(s), side="right"), labs_u) for s in STEPS}
table("tau/theta0 bands (bands.py)", masks)
for s in STEPS:
    mck = D[s]["m_ck"]
    print(f"m_ck at {s}: share by value " + ", ".join(f"{v:.3g}: {np.mean(np.isclose(mck, v)):.2f}" for v in np.unique(mck)))
print("NQM_READ_OK")
