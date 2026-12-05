"""Parameter-free prediction of the final population excess loss L(eta) of the frozen-A signSGD linear toy
(scripts/toy/toy.py linear --opt signsgd, no --train_A), and hence eta*, S*.

Linearised sign descent (per-entry SNR << 1): E[sign(g + xi)] = sqrt(2/pi) g / sigma_k, Var = 1, entries independent.
  G = (B A - D*) Sigma A^T                                   (population gradient on B, d_out x r)
  sigma_k^2 = (noise_std^2 + 2 L_t / d) (A Sigma A^T)_kk / batch   (batch-noise variance of column k of G_B)
  mean:  B <- B - c G Dinv,   c = eta sqrt(2/pi),  Dinv = diag(1/sigma_k)
  row covariance of B (each output row identical, independent):  C <- (I - c K)^T C (I - c K) + eta^2 I,  K = A Sigma A^T Dinv
  L = 1/2 tr(E Sigma E^T) + 1/2 d_out tr(C A Sigma A^T),  E = mean(B) A - D*
  S = eta * ||sign-matrix A||_F ~ eta sqrt(d_out) ||A||_F   (rank-one terms orthogonal; checked in the CE toy)
sigma_k uses the running L_t. Everything comes from (A, Sigma, D*, noise_std, batch, T): nothing is fitted to a sweep.
Usage: python scripts/toy/mse_signsgd_theory.py <m*.json from toy.py linear --opt signsgd>"""
import json, math, sys
import numpy as np
import torch


def build(a, rank, dev):
    """Same RNG sequence as lora_playground.toy.linear.run (population.linear_instance, then A) up to A."""
    g = torch.Generator(device=dev).manual_seed(a["seed"])
    d = a["d"]
    rn = lambda *s: torch.randn(*s, generator=g, device=dev)
    s = torch.arange(1, d + 1, device=dev, dtype=torch.float32) ** (-a["alpha"]); s = a["dnorm"] * s / s.norm()
    Q1, _ = torch.linalg.qr(rn(d, d)); Q2, _ = torch.linalg.qr(rn(d, d))
    Dst = (Q1 * s) @ Q2.T
    lam = torch.arange(1, d + 1, device=dev, dtype=torch.float32) ** (-a["xalpha"]); lam = lam / lam.mean()
    Qx, _ = torch.linalg.qr(rn(d, d))
    Sig = (Qx * lam) @ Qx.T
    A = rn(rank, d) / math.sqrt(d)
    return Dst.double(), Sig.double(), A.double()


def predict(a, rank, lrs, dev):
    Dst, Sig, A = build(a, rank, dev)
    d, T, b, ns = a["d"], a["steps"], a["batch"], a["noise_std"]
    ASA = A @ Sig @ A.T
    DSA = Dst @ Sig @ A.T                                       # d_out x r
    L = len(lrs)
    eta = torch.tensor(lrs, device=dev, dtype=torch.float64).view(L, 1, 1)
    c = eta * math.sqrt(2 / math.pi)
    B = torch.zeros(L, d, rank, device=dev, dtype=torch.float64)
    C = torch.zeros(L, rank, rank, device=dev, dtype=torch.float64)
    I = torch.eye(rank, device=dev, dtype=torch.float64)
    # jitter covariance of one row of sign(G_B): label noise makes column noises xi_k = eps . (a_k^T x) correlated with
    # rho = normalised A Sigma A^T; for Gaussian noise E[sign xi_k sign xi_k'] = (2/pi) arcsin(rho_kk')  (arcsine law).
    dg = torch.diagonal(ASA).sqrt()
    rho = (ASA / dg[:, None] / dg[None, :]).clamp(-1, 1)
    Jit = (2 / math.pi) * torch.arcsin(rho) if CORRELATED else I
    def loss(B, C):
        E = B @ A - Dst
        return 0.5 * ((E @ Sig) * E).sum((1, 2)) + 0.5 * d * (C * ASA).sum((1, 2))
    Lt = loss(B, C)
    for t in range(T):
        sig = ((ns ** 2 + 2 * Lt / d).view(L, 1) * torch.diagonal(ASA).view(1, rank) / b).sqrt()      # L x r
        Dinv = 1 / sig
        G = B @ ASA - DSA
        B = B - c * G * Dinv.unsqueeze(1)
        M = I - c * ASA.unsqueeze(0) * Dinv.unsqueeze(1)                                              # I - c K, K = ASA Dinv
        C = M.transpose(1, 2) @ C @ M + eta ** 2 * Jit
        Lt = loss(B, C)
    # S = eta ||sign(G_B) A||_F: E||s_i A||^2 = sum_kk' (A A^T)_kk' E[s_k s_k'] per row, with the same sign correlation Jit
    # (= I without --correlated, giving eta sqrt(d) ||A||_F). Refinement from lora-85.
    S = (eta.view(-1) * math.sqrt(d * ((A @ A.T) * Jit).sum().item())).cpu().numpy()
    return Lt.cpu().numpy(), S


def vertex(x, y, i):
    if not 0 < i < len(x) - 1:
        return x[i]
    cc = np.polyfit(np.log(x[i - 1:i + 2]), y[i - 1:i + 2], 2)
    return float(np.exp(-cc[1] / (2 * cc[0]))) if cc[0] > 0 else x[i]


CORRELATED = False

if __name__ == "__main__":
    CORRELATED = "--correlated" in sys.argv
    J = json.load(open(sys.argv[1])); a = J["args"]; lrs = np.array(J["lrs"])
    # build() redraws (D*, Sigma, A) from the seed, and CPU and CUDA generators give different streams: the theory must
    # run on the device type the sim used, or it describes a different instance (CPU run of a CUDA sim: L offset ~ -0.04).
    dev = a["device"]
    if dev.startswith("cuda") and not torch.cuda.is_available():
        sys.exit(f"sim ran on {dev}; run the theory on a CUDA device so build() reproduces the same instance")
    rows = []
    for rk, res in J["res"].items():
        r = int(rk)
        Lm0 = np.array(res[str(a["steps"])]["loss"]); i0 = int(np.nanargmin(Lm0))
        sl = slice(max(0, i0 - 6), min(len(lrs), i0 + 7))          # predict only near the measured optimum (cost)
        Lp, Sp = predict(a, r, list(lrs[sl]), dev)
        Lm = Lm0[sl]; Sm = np.array(res[str(a["steps"])]["Sbar"])[sl]
        ip, im = int(np.nanargmin(Lp)), int(np.nanargmin(Lm))
        rows.append((r, vertex(lrs[sl], Lp, ip), vertex(lrs[sl], Lm, im), vertex(Sp, Lp, ip), vertex(Sm, Lm, im), Lp[ip], Lm[im]))
        print(f"r{r:4d} eta* pred {rows[-1][1]:.3g} meas {rows[-1][2]:.3g} | S* pred {rows[-1][3]:.4g} meas {rows[-1][4]:.4g} | "
              f"Lmin pred {Lp[ip]:.4f} meas {Lm[im]:.4f}", flush=True)
        print("      L(eta) pred/meas at grid: " + " ".join(f"{lp:.3f}/{lm:.3f}" for lp, lm in zip(Lp[max(0, im - 4):im + 5], Lm[max(0, im - 4):im + 5])))
    if len(rows) >= 3:
        x = np.log([r[0] for r in rows])
        for k, nm in ((1, "eta_pred"), (2, "eta_meas"), (3, "S_pred"), (4, "S_meas")):
            print(f"exponent {nm}: {np.polyfit(x, np.log([r[k] for r in rows]), 1)[0]:+.3f}")
