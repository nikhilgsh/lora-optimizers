"""Effective number of independent rows per gradient block, measured on captured rows.

Blocks: steps after --step.  For a direction u fixed before step s0 and blocks Z_s of later steps, x_s = ||Z_s D^-1/2 u||^2 / r is one block's estimate of
u^T C u.  For r independent Gaussian rows Var(x_s) / E[x_s]^2 = 2 / r.  The measured ratio defines r_eff = 2 E^2 / Var per direction.
The variance is taken from differences of blocks `lag` steps apart, Var = mean (x_{s+lag} - x_s)^2 / 2, which removes slow drift
of the second moment.  The same ratio is reported for the complement, t_s = tr(P M_s), against its Gaussian value
2 tr((P C P)^2) / (r tr(P C)^2), with tr((PCP)^2) estimated from cross-step products.

Usage: python scripts/diag/eigvec_block_noise.py --side 3.q_proj.B
"""
import argparse

import torch

ROWS = "/mnt/ceph/users/nghosh/dside_kl_fit/early_rows_b16_400"
SAVE = "/mnt/ceph/users/nghosh/dside_kl_fit/family_floor"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--step", type=int, default=128, help="member whose directions are used; blocks come from later steps")
    ap.add_argument("--lag", type=int, default=1)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.set_num_threads(4)
    o = torch.load(f"{ROWS}/rows_{a.side}.pt", map_location="cpu", weights_only=False)
    if isinstance(o, dict):
        Z = o["rows"]
    else:
        Z = o
    m = torch.load(f"{SAVE}/{a.side}_step{a.step}.pt", map_location="cpu", weights_only=False)
    U, D = m["alg"]["U"].double(), m["alg"]["D"].double()
    n, r, d = Z.shape
    k = U.shape[1]
    xs, ts, Zw = [], [], []
    for s in range(a.step + 1, n):
        z = Z[s].double() / torch.sqrt(D) / (r * m["tau"]) ** 0.5
        V = z @ U
        xs.append((V * V).sum(0))
        ts.append((z * z).sum() - (V * V).sum())
        Zw.append((z, V))
    x, t = torch.stack(xs), torch.stack(ts)
    lag = a.lag
    var_x = ((x[lag:] - x[:-lag]) ** 2).mean(0) / 2
    reff = 2 * x.mean(0) ** 2 / var_x
    tot = t + x.sum(1)  # block trace; xn removes a scale common to the whole block
    xn = x / tot[:, None] * tot.mean()
    reff_n = 2 * xn.mean(0) ** 2 / (((xn[lag:] - xn[:-lag]) ** 2).mean(0) / 2)
    cv_tot = float((((tot[lag:] - tot[:-lag]) ** 2).mean() / 2).sqrt() / tot.mean())
    var_t = float(((t[lag:] - t[:-lag]) ** 2).mean() / 2)
    b = []
    for s in range(0, len(Zw) - 1, 2):  # tr((PCP)^2) from disjoint consecutive pairs
        (z1, V1), (z2, V2) = Zw[s], Zw[s + 1]
        G = z1 @ z2.T - V1 @ V2.T
        b.append(float((G * G).sum()))
    bmean = sum(b) / len(b)
    gauss_t = 2 * bmean / r
    qs = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], dtype=torch.float64)
    q, qn = torch.quantile(reff, qs), torch.quantile(reff_n, qs)
    order = torch.argsort(m["alg"]["K"], descending=True)
    line = (f"{a.side:14s} d={d} r={r} blocks={len(xs)} (steps {a.step + 1}..{n - 1}, lag {lag}) | r_eff over the {k} retained directions: "
            f"10/25/50/75/90% = {q[0]:.1f}/{q[1]:.1f}/{q[2]:.1f}/{q[3]:.1f}/{q[4]:.1f}; top-8 by weight: "
            + " ".join(f"{float(reff[i]):.1f}" for i in order[:8]) + f" | after dividing each block by its trace: {qn[0]:.1f}/{qn[1]:.1f}/{qn[2]:.1f}/{qn[3]:.1f}/{qn[4]:.1f}; top-8: "
            + " ".join(f"{float(reff_n[i]):.1f}" for i in order[:8]) + f" | coefficient of variation of the block trace = {cv_tot:.2f} (Gaussian rows: {(gauss_t) ** 0.5 / float(t.mean()):.4f})")
    print(line)
    if a.out:
        with open(a.out, "a") as fh:
            fh.write(line + "\n")


if __name__ == "__main__":
    main()
