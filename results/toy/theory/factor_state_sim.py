"""Factor-state readout for the aligned-Kronecker toy, written in H's eigenbasis.

The dynamics follow the H3 toy N4 (results/toy/valid_h3): PoLoRA, beta1 = 0.9, d = 1024, H = Omega (x) Sigma with Omega and
Sigma both ~ k^-1 and normalised to mean 1, and a teacher with ||D*||_F = 1 and spectrum ~ i^-0.5 in random orientation.
The top input mode is removed from D*. The minibatch gradient is replaced by synthetic Gaussian noise with covariance
s Omega (x) Sigma, s = 16/1024 (label noise std 4, batch 1024; this is the toy's N5 synth c = 1 form).

At the end of each run it records:
  kappa     = <U,HU>/|U|^2 for the merged step U = dB A + B dA (mean over the last half of the run)
  kin_A     = tr(A Sigma A^T)/|A|_F^2    (input-side curvature of the dB A term)
  kout_P    = tr(P_col Omega)/r          (output-side curvature of polar(m_B)'s column space)
  kout_B    = tr(B^T Omega B)/|B|_F^2    (output-side curvature of the B dA term)
  share_dBA = |dB A|^2/(|dB A|^2 + |B dA|^2)
  b, Sbar, and the final loss.
Usage: python factor_state_sim.py --rank 16 --lrs 3e-4,1e-3,3e-3,1e-2 [--T 2000] [--threads 16]"""
import argparse, json, math
import torch

NS = (3.4445, -4.7750, 2.0315)


def polar_tall(X):
    X = X / (torch.linalg.matrix_norm(X, keepdim=True) + 1e-30)
    a, b, c = NS
    for _ in range(5):
        G = X.transpose(1, 2) @ X
        X = a * X + X @ (b * G + c * G @ G)
    return X


def polar(X):
    return polar_tall(X) if X.shape[-2] >= X.shape[-1] else polar_tall(X.transpose(1, 2)).transpose(1, 2)


def smax(M, it=20):
    G = M.transpose(1, 2) @ M if M.shape[-2] >= M.shape[-1] else M @ M.transpose(1, 2)
    v = torch.ones(G.shape[0], G.shape[-1], 1)
    for _ in range(it):
        v = G @ v; v = v / (v.norm(dim=1, keepdim=True) + 1e-30)
    lam = (v * (G @ v)).sum((1, 2))
    return torch.maximum(lam.clamp_min(0).sqrt(), torch.diagonal(G, dim1=1, dim2=2).max(-1).values.clamp_min(0).sqrt())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--lrs", default="3e-4,1e-3,3e-3,1e-2")
    ap.add_argument("--T", type=int, default=2000); ap.add_argument("--d", type=int, default=1024)
    ap.add_argument("--omega_alpha", type=float, default=1.0); ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--s", type=float, default=16 / 1024); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--freeze_A", action="store_true", help="hold A at init (removes the input-side state channel)")
    ap.add_argument("--threads", type=int, default=16); ap.add_argument("--out", default=None)
    a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    d, r = a.d, a.rank; lrs = torch.tensor([float(x) for x in a.lrs.split(",")]); L = len(lrs)
    k = torch.arange(1, d + 1, dtype=torch.float32)
    lam = k ** -1.0; lam = lam / lam.mean()
    om = k ** -a.omega_alpha; om = om / om.mean() if a.omega_alpha else torch.ones(d)
    s = k ** -0.5; s = s / s.norm()
    Q1, _ = torch.linalg.qr(torch.randn(d, d)); Q2, _ = torch.linalg.qr(torch.randn(d, d))
    Dst = (Q1 * s) @ Q2.T; Dst[:, 0] = 0.0                        # eigenbasis coords; top input mode uninformative
    Hm = lambda M: om.view(1, d, 1) * M * lam.view(1, 1, d)
    sq_o, sq_i = om.sqrt().view(1, d, 1), lam.sqrt().view(1, 1, d)
    A = (torch.randn(r, d) / math.sqrt(d)).expand(L, r, d).clone(); B = torch.zeros(L, d, r); A0 = A[0].clone()
    acc = {k_: torch.zeros(L) for k_ in ("kappa", "kout_P", "share_dBA", "b", "S")}; n = 0
    for t in range(1, a.T + 1):
        E = B @ A - Dst
        GW = Hm(E) + math.sqrt(a.s) * sq_o * torch.randn(L, d, d) * sq_i
        GB, GA = GW @ A.transpose(1, 2), B.transpose(1, 2) @ GW
        mB = GB.clone() if t == 1 else a.beta1 * mB + (1 - a.beta1) * GB
        rho = (lrs / (smax(A) + smax(B) + 1e-30)).view(-1, 1, 1)
        WB = polar(mB); dB = -rho * WB / (smax(WB).view(-1, 1, 1) + 1e-30)
        if t > 1 and not a.freeze_A:
            mA = GA.clone() if t == 2 else a.beta1 * mA + (1 - a.beta1) * GA
            WA = polar(mA); dA = -rho * WA / (smax(WA).view(-1, 1, 1) + 1e-30)
        else:
            dA = torch.zeros_like(A)
        if t > a.T // 2:
            U1, U2 = dB @ A, B @ dA; U = U1 + U2
            S2 = U.square().sum((1, 2)); bq = 0.5 * (Hm(U) * U).sum((1, 2))
            acc["kappa"] += 2 * bq / S2; acc["b"] += bq; acc["S"] += S2.sqrt()
            acc["share_dBA"] += U1.square().sum((1, 2)) / (U1.square().sum((1, 2)) + U2.square().sum((1, 2)))
            acc["kout_P"] += (WB.square() * om.view(1, d, 1)).sum((1, 2)) / WB.square().sum((1, 2)); n += 1
        A, B = A + dA, B + dB
    E = B @ A - Dst
    res = {k_: (v / n).tolist() for k_, v in acc.items()}
    res["loss"] = (0.5 * (Hm(E) * E).sum((1, 2))).tolist()
    res["kin_A"] = ((A.square() * lam.view(1, 1, d)).sum((1, 2)) / A.square().sum((1, 2))).tolist()
    res["kout_B"] = ((B.square() * om.view(1, d, 1)).sum((1, 2)) / (B.square().sum((1, 2)) + 1e-30)).tolist()
    res["normA"] = A.square().sum((1, 2)).sqrt().tolist(); res["normB"] = B.square().sum((1, 2)).sqrt().tolist()
    res["lrs"] = lrs.tolist(); res["args"] = vars(a)
    # input-mode profile of A: column energy per octave of lambda, for A_T, A_0 and dA_T = A_T - A_0
    ob = torch.floor(torch.log2(lam)).long(); ob = ob - ob.min(); nb = int(ob.max()) + 1
    oh = torch.zeros(d, nb); oh[torch.arange(d), ob] = 1.0
    res["lam_bin"] = ((lam @ oh) / oh.sum(0)).tolist()
    res["A_bin"] = (A.square().sum(1) @ oh).tolist(); res["A0_bin"] = (A0.square().sum(0) @ oh).tolist()
    res["dA_bin"] = ((A - A0).square().sum(1) @ oh).tolist()
    res["cross_bin"] = ((2 * (A - A0) * A0).sum(1) @ oh).tolist()
    for i in range(L):
        print(" ".join(f"{k_}={res[k_][i]:.4g}" for k_ in ("lrs", "loss", "S", "b", "kappa", "kin_A", "kout_P", "kout_B",
                                                            "share_dBA", "normA", "normB")), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
