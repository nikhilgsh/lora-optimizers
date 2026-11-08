"""Per-curvature-mode readout of --diag_modes runs. Curvature modes = Sigma_x eigenvectors q_j (weight-space Hessian
I (x) Sigma), binned by index octave. For each rank and for rates eta*/4, eta*, 4 eta* (nearest grid points), per bin:
lam (mean eigenvalue), ell0 / ellT (loss at BA = 0 / at T), b2 share (fraction of the second-order step cost
1/2 lam ||U q||^2 in the bin), sE share (fraction of step energy ||U q||^2), net = (a1 + b2) / b2 (per-step loss change
over its second-order cost; -1 + ... : 0 = stationary, << 0 = progressing), t*_bin = -a1 / (2 b2), noise share (fraction
of lam-weighted gradient-noise energy), tau/T = relaxation time over T from the bin's stationary balance tau = N / b2 ...
(not used: see valid_mpl.py for the model). Usage: python valid_modes.py <file.json> [rank ...]"""
import json, sys
import numpy as np


def main(f, ranks=None):
    j = json.load(open(f)); lrs = np.array(j["lrs"]); T = j["args"]["steps"]
    for r, rr in j["res"].items():
        if ranks and r not in ranks:
            continue
        v = rr[str(T)]; md = v["modes"]; K = md["keys"]; M = np.array(md["mean"])       # L x keys x nb
        g = {k: M[:, K.index(k)] for k in K}; lam = np.array(md["lam_bin"]); ell0 = np.array(md["ell0"]); ellT = np.array(md["ellT"])
        es = v["eta_star"]; i0 = int(np.argmin(abs(np.log(lrs / es))))
        print(f"== r{r} eta*={es:.3g} S*={v['S_star']:.4g} L0={v['L0']:.4f}")
        for i in sorted({max(i0 - 4, 0), i0, min(i0 + 4, len(lrs) - 1)}):
            b2 = g["b2"][i]; a1 = g["a1"][i]
            print(f"  eta={lrs[i]:.3g} L(T)={v['loss'][i]:.4f}  total: net=(a+b)/b={(a1.sum() + b2.sum()) / b2.sum():+.3f} t*={-a1.sum() / (2 * b2.sum()):.2f}"
                  f" sB/(sB+sA)={g['sB'][i].sum() / (g['sB'][i].sum() + g['sA'][i].sum()):.2f}")
            print("    bin   lam      ell0    ellT    b2%    sE%    net     t*bin  noise%  Aq%")
            Aq = np.array(md["Aq"])[i]
            for k in range(len(lam)):
                print(f"    {k:>3} {lam[k]:8.3g} {ell0[k]:.4f} {ellT[i, k]:.4f} {100 * b2[k] / b2.sum():5.1f} {100 * g['sE'][i][k] / g['sE'][i].sum():5.1f}"
                      f" {(a1[k] + b2[k]) / b2[k]:+7.2f} {-a1[k] / (2 * b2[k]):6.2f} {100 * g['cb'][i][k] / g['cb'][i].sum():5.1f} {100 * Aq[k] / Aq.sum():5.1f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or None)
