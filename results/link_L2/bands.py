"""Model-free: pooled debiased SNR Σ s2_j / Σ n_j in bands of τ_j/θ₀ at each state, θ₀ = NM (15) per side.
θ₀ = (r/N_tok)(1/S) sqrt(ν tr T/(ln d + γ)), S = s_p T/(2η). CI: bootstrap over sides.
usage: python results/link_L2/bands.py"""
import math
import numpy as np

C = np.load("/mnt/home/nghosh/lora/results/link_L2/cache.npz")
NU, N_TOK, T_RUN, GAM = 0.0706, 4 * 4 * 2048, 9000, 0.5772156649
BANDS = [(0, 1 / 9), (1 / 9, 1 / 3), (1 / 3, 3), (3, 9), (9, 1e9)]
rng = np.random.default_rng(0)


def theta0(trace, d, s_p, r, eta):
    S = s_p * T_RUN / (2 * eta)
    return (r / N_TOK) / S * math.sqrt(NU * trace / (math.log(d) + GAM))


def side_rows(st):
    keys = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith(st + "|")})
    rows = []
    for k in keys:
        tau, n, s2 = C[k + "|tau"], C[k + "|n"], C[k + "|s2"]
        nb, s2b, d, tr, s_p, r, N, eta, cb = C[k + "|sc"]
        th = theta0(tr, d, s_p, r, eta)
        u = tau / th
        rows.append([(s2[(u >= lo) & (u < hi)].sum(), n[(u >= lo) & (u < hi)].sum(), ((u >= lo) & (u < hi)).sum())
                     for lo, hi in BANDS])
    return np.array(rows)          # sides x bands x (s2, n, count)


if __name__ == "__main__":
    print("pooled SNR = Σ s2 / Σ n over sides in band of u = τ/θ₀ (θ₀ = NM (15)); [95% CI over sides]; dirs/side")
    for st in ["s2000_cand", "s4500_cand", "s7500_cand", "s8500_cand", "s2000_l1", "s4500_l1", "s7500_l1", "s8500_l1"]:
        R = side_rows(st)
        out = []
        for b in range(len(BANDS)):
            s, n, c = R[:, b, 0], R[:, b, 1], R[:, b, 2]
            est = s.sum() / n.sum()
            bs = []
            for _ in range(400):
                i = rng.integers(0, len(s), len(s))
                bs.append(s[i].sum() / n[i].sum())
            out.append(f"{est:+.2e} [{np.quantile(bs, .025):+.1e},{np.quantile(bs, .975):+.1e}] {c.mean():5.0f}")
        print(f"{st:11s} " + " | ".join(out))
    print("bands:", BANDS)
