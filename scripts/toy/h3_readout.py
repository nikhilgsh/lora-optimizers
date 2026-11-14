"""Readout for `toy.py noise_h3` runs. Gate columns as scripts/toy/valid_gate.py (imported): eta*, S* (loss vertex in
log Sbar), t*(eta) = P/(2Q) from 2nd-half means, t* at eta*/4, eta*, 8 eta*, monotone flag, p = slope of log Q vs log
Sbar over [eta*/2, 8 eta*], kappa at eta*, learned fraction. Also prints the t*(eta) ladder and, with --modes, the
second-half curvature-bin decomposition (fraction of b, of step energy, of gradient-noise energy, of population-gradient
energy per octave of h) at eta*/4, eta*, 4 eta*.
Usage: python h3_readout.py <file.json> [--ladder] [--modes]"""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling script, not a package
from valid_gate import gate, late


def main(f, ladder=False, modes=False):
    rows, R1, R2, rat = gate(f)
    j = json.load(open(f)); lrs = np.array(j["lrs"]); T = j["args"]["steps"]
    for r, rr in j["res"].items():
        v = rr[str(T)]; m = late(rr, T); L = np.array(v["loss"]); ts = m["P"] / (2 * m["Q"]); i = int(np.nanargmin(L))
        if ladder:
            print(f"  r{r} ladder: eta | Sbar | L | t* | -slope/b(=2t*-1) | kappa | cos")
            for k in range(len(lrs)):
                print(f"    {lrs[k]:.2e} {v['Sbar'][k]:.3e} {L[k]:.4f} {ts[k]:8.3f} {2 * ts[k] - 1:8.3f} {m['kappa'][k]:7.3f} {m['cos'][k]:.4f}"
                      f"{'  <- best' if k == i else ''}")
        if modes and "modes" in v:
            M = np.array(v["modes"]["mean"]); K = v["modes"]["keys"]; hb = np.array(v["modes"]["h_bin"]); nb = np.array(v["modes"]["n_bin"])
            keep = nb > 0
            print(f"  r{r} modes (2nd half): h-bin centres " + " ".join(f"{x:.2g}" for x in hb[keep]))
            for k in sorted({max(i - 2, 0), i, min(i + 2, len(lrs) - 1), min(i + 4, len(lrs) - 1)}):
                for key in ("b2", "sE", "nE", "gE", "ell"):
                    x = M[k, K.index(key)][keep]; x = x / x.sum()
                    print(f"    eta={lrs[k]:.2e} {key:>3}: " + " ".join(f"{y:.3f}" for y in x))
                if "a1" in K:
                    # per-bin expected loss change (a1 + b2) in units of the total b: bins near 0 are stationary
                    b = M[k, K.index("b2")][keep]; net = (M[k, K.index("a1")][keep] + b) / b.sum()
                    print(f"    eta={lrs[k]:.2e} net(a1+b2)/b: " + " ".join(f"{y:+.3f}" for y in net) + f" | sum {net.sum():+.3f}")
        if modes and "modes" in v and "marg_keys" in v["modes"]:
            md = v["modes"]; MK = md["marg_keys"]; Mo, Mi = np.array(md["out"]), np.array(md["in"])
            omb, lab = np.array(md["om_bin"]), np.array(md["lam_bin"])
            sh = lambda X, key: X[:, MK.index(key)] / X[:, MK.index(key)].sum(1, keepdims=True)
            # step-direction curvature scalars per rate: omega-weighted share of the B-step column space and of B's own
            # columns; lam-weighted share of the A-step row space and of A's own rows; share of b on Omega octaves k<=16
            Mh = np.array(md["mean"]); hk = md["keys"]; hb_ = np.array(md["h_bin"])
            hC = (Mh[:, hk.index("nE")] @ hb_) / Mh[:, hk.index("nE")].sum(1)       # <h>_C = tr(H C) / tr C (gradient noise in W)
            print(f"  r{r} <h>_C = tr(HC)/trC per rate (W-space gradient noise): " + " ".join(f"{x:.2f}" for x in hC))
            kcB, kcBs = sh(Mo, "colB") @ omb, sh(Mo, "colB_state") @ omb
            krA, krAs = sh(Mi, "rowA") @ lab, sh(Mi, "rowA_state") @ lab
            bo, bi = sh(Mo, "b2"), sh(Mi, "b2"); bsplit = Mo[:, MK.index("sB")].sum(1) / (Mo[:, MK.index("sB")].sum(1) + Mo[:, MK.index("sA")].sum(1))
            print(f"  r{r} step-direction curvature vs eta (2nd half): eta | t* | kappa | om(colB) om(colB_state) | lam(rowA) lam(rowA_state)"
                  f" | b share on Omega k<16 | on Sigma j<16 | |dB A|^2 share")
            for k in range(len(lrs)):
                print(f"    {lrs[k]:.2e} {ts[k]:7.3f} {m['kappa'][k]:7.3f} | {kcB[k]:7.2f} {kcBs[k]:7.2f} | {krA[k]:6.2f} {krAs[k]:6.2f}"
                      f" | {bo[k, :4].sum():.3f} | {bi[k, :4].sum():.3f} | {bsplit[k]:.3f}{'  <- best' if k == i else ''}")
            for k in sorted({max(i - 2, 0), i, min(i + 4, len(lrs) - 1)}):
                for key in ("b2", "colB", "colB_state", "a1"):
                    x = Mo[k, MK.index(key)]; x = x / np.abs(Mo[k, MK.index("b2" if key == "a1" else key)]).sum()
                    print(f"    eta={lrs[k]:.2e} Omega-oct {key:>10}: " + " ".join(f"{y:+.3f}" for y in x))
                for key in ("b2", "rowA", "rowA_state"):
                    x = Mi[k, MK.index(key)]; x = x / x.sum()
                    print(f"    eta={lrs[k]:.2e} Sigma-oct {key:>10}: " + " ".join(f"{y:+.3f}" for y in x))
    return rows, R1, R2, rat


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], "--ladder" in a, "--modes" in a)
