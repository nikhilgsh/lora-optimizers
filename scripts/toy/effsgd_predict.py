"""Effective-SGD prediction of eta*(r), S*(r) for the frozen-A signSGD toy (scripts/toy/toy.py shared_cenorm --opt signsgd
--beta 0 --freeze_A --norm none), with nothing fitted to the lr sweep.

Model (low per-entry SNR sign descent on B, A fixed):
  E[sign(mu + xi)] ~ (k/sigma) mu   ->  mean dynamics = SGD on B with lr eta_eff = (k/sigma) eta
  each of the d_out*r entries jitters by +-eta per step  ->  stationary excess loss per curvature direction
  eta^2 / (4 eta_eff) = eta sigma / (4k), summed: floor(eta) = d_out r eta sigma / (4k)
  quadratic basin at B = 0 with Kronecker curvature H_B = (A Sigma A^T) (x) M, M = V^T (diag pbar - E[p p^T]) V:
  direction (i, j) has curvature lam_ij = alpha_i beta_j and reducible loss e_ij = mu_ij^2 / (2 lam_ij), mu = G_pop(B=0) A^T
  L(eta, T) = L(0) - sum_ij e_ij (1 - exp(-2 eta_eff lam_ij T)) + floor(eta)
k/sigma is read from the measured run (signal_noise: <mu, sign G_B> / ||mu||^2 at eta*), per rank.
Usage: python scripts/toy/effsgd_predict.py results/toy/c13_signsgd_nomom_freezeA_r{r}.json ..."""
import json, math, sys
import numpy as np
import torch

sys.path.insert(0, "scripts/toy")      # bootstrap: the toy modules live in scripts/toy, not an installed package


def setup(args, rank):
    """Rebuild the toy's population and A with the same RNG sequence as lora_playground.toy.shared_cenorm.run (CPU, float64)."""
    DEV, DT = "cpu", torch.float64
    g = torch.Generator(device=DEV).manual_seed(args["seed"])
    d, K = args["d"], args["K"]
    rn = lambda *s: torch.randn(*s, generator=g, dtype=DT, device=DEV)
    W0 = rn(d, d) / math.sqrt(d)
    V = args["vscale"] * rn(K, d) / math.sqrt(d)
    s = torch.arange(1, d + 1, dtype=DT) ** (-args["alpha"]); s = args["dnorm"] * s / s.norm()
    Q1, _ = torch.linalg.qr(rn(d, d)); Q2, _ = torch.linalg.qr(rn(d, d))
    Dst = (Q1 * s) @ Q2.T
    lam = torch.arange(1, d + 1, dtype=DT) ** (-args["xalpha"]); lam = lam / lam.mean()
    Qx, _ = torch.linalg.qr(rn(d, d))
    Lx = Qx @ torch.diag(lam.sqrt())
    Xe = Lx @ rn(d, args["n_eval"])
    Pe = torch.softmax(V @ ((W0 + Dst) @ Xe), dim=0)
    A = rn(rank, d) / math.sqrt(d)
    return W0, V, Xe, Pe, A


def predict(path):
    J = json.load(open(path)); args = J["args"]; lrs = np.array(J["lrs"])
    (rk, res), = J["res"].items(); rank = int(rk)
    assert args["norm"] == "none" and args.get("freeze_A") and args["opt"] == "signsgd" and args["beta"] == 0
    W0, V, Xe, Pe, A = setup(args, rank)
    n = Xe.shape[1]
    P = torch.softmax(V @ (W0 @ Xe), dim=0)                                   # student at B = 0
    Gp = V.T @ ((P - Pe) / n) @ Xe.T                                          # population gradient on W
    mu = Gp @ A.T                                                             # d_out x r
    Sig = Xe @ Xe.T / n
    M = V.T @ (torch.diag(P.mean(1)) - P @ P.T / n) @ V                       # output-side curvature
    al, Ua = torch.linalg.eigh(A @ Sig @ A.T); be, Ub = torch.linalg.eigh(M)
    mur = Ub.T @ mu @ Ua                                                      # mu in the Kronecker eigenbasis
    lamij = be[:, None].clamp_min(1e-12) * al[None, :].clamp_min(1e-12)
    e = (mur.square() / (2 * lamij)).numpy(); lamij = lamij.numpy()
    L0 = (-(Pe * torch.log_softmax(V @ (W0 @ Xe), dim=0)).sum(0).mean() + (Pe * torch.log(Pe.clamp_min(1e-300))).sum(0).mean()).item()
    # k/sigma from the run at its measured eta* (window means over evals >= 1000)
    E = [t for t in ("1000", "2000", "2500", "2800", "3000") if t in res]
    i = int(np.nanargmin(res["3000"]["loss"]))
    sn = np.mean([np.array(res[t]["signal_noise"])[i] for t in E], axis=0)
    k_over_sig = sn[3] / sn[0]
    sig = math.sqrt(sn[2]); k = k_over_sig * sig
    T = args["steps"]; d_out = args["d"]
    grid = np.exp(np.linspace(np.log(lrs[0]), np.log(lrs[-1]), 400))
    Lp = []
    for eta in grid:
        eff = k_over_sig * eta
        Lp.append(L0 - (e * (1 - np.exp(-2 * eff * lamij * T))).sum() + d_out * rank * eta * sig / (4 * k))
    Lp = np.array(Lp); j = int(np.argmin(Lp))
    eta_p = grid[j]; S_p = eta_p * math.sqrt(d_out * rank) * float(np.sqrt(np.mean([res[t]["g_decomp"][i][4] for t in E])) / (lrs[i] * math.sqrt(d_out * rank)))
    # measured
    Lm = np.array(res["3000"]["loss"]); im = int(np.nanargmin(Lm))
    return dict(r=rank, eta_pred=eta_p, S_pred=S_p, L_pred=Lp[j], eta_meas=lrs[im], S_meas=res["3000"]["Sbar"][im], L_meas=Lm[im],
                reducible_pred=float(e.sum()), L0=L0, k_over_sig=k_over_sig, sigma=sig)


if __name__ == "__main__":
    out = [predict(p) for p in sys.argv[1:]]
    for o in out:
        print(f"r{o['r']:4d} eta* pred {o['eta_pred']:.3g} meas {o['eta_meas']:.3g} | S* pred {o['S_pred']:.4g} meas {o['S_meas']:.4g} | "
              f"Lmin pred {o['L_pred']:.4f} meas {o['L_meas']:.4f} | L0 {o['L0']:.4f} reducible(quad) {o['reducible_pred']:.4f} k/sig {o['k_over_sig']:.3g} sig {o['sigma']:.3g}")
    if len(out) >= 3:
        x = np.log([o["r"] for o in out])
        for key in ("eta_pred", "eta_meas", "S_pred", "S_meas"):
            print(f"exponent {key}: {np.polyfit(x, np.log([o[key] for o in out]), 1)[0]:+.3f}")
