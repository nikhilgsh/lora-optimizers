"""Head-rank × estimator-damping sweep, step-error setup of estep_check.py (err, cos, g, α as there).

Targets P*_t = (T_1 + c_t τ̄_1 I)⁻¹, c_t ∈ {0.03, 0.1}; estimators at θ_e = c_e τ̄_1, c_e ∈ {0.01, 0.03, 0.1, 0.3, 1},
head rank k ∈ {64, 128, 256, 512, 1024} with k ≤ d/2, all from T_1 (no stored state; ℓ = k + 64):
  emu   polon refresh emulation + θ_e, cold start (random orthonormal basis) and 3 refreshes on fixed T_1, no tail refit
  fa20  warm one-step-per-refresh FA + θ_e: Ψ_0 = diag(T_1) + θ_e, 20 refreshes (basis carried), floor θ_e
Also the tail mass fraction f_k = tr(T_1 − T_1,k)/tr T_1 (T_1,k = best rank-k part).
usage: python estep_ksweep.py <side.pt> <out.json>
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling script, not a package (results/ dir)
from estimator_fa import f64, polon_refresh, t_at_batch, warm_basis  # noqa: E402

C_T = (0.03, 0.1)
C_E = (0.01, 0.03, 0.1, 0.3, 1.0)
KS = tuple(int(x) for x in os.environ.get("KSWEEP_KS", "64,128,256,512,1024").split(","))
K_CAP = float(os.environ.get("KSWEEP_KCAP", "0.5"))   # k <= K_CAP * d (1 for the k = d known-answer check)
N_EMU, N_FA = 3, 20


def main(side_path, out_path):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    z = torch.load(side_path, map_location="cpu", weights_only=False)
    n = z["n"]
    T1, _ = t_at_batch(z["S0"].to(f64), z["m0"].to(f64), n)
    G = (z["m1"].to(f64) / n).T
    del z
    d = T1.shape[0]
    tb = T1.trace().item() / d
    I = torch.eye(d, dtype=f64)
    dT = T1.diagonal().clone()
    ev = torch.linalg.eigvalsh(T1).flip(0).clamp_min(0)
    Ystar = {ct: torch.cholesky_solve(G, torch.linalg.cholesky(T1 + ct * tb * I)) for ct in C_T}

    def score(Y):
        out = {}
        for ct, Ys in Ystar.items():
            if Y is None:
                out[str(ct)] = {"err": float("nan"), "cos": float("nan")}
                continue
            a = (Y * Ys).sum() / (Y * Y).sum()
            out[str(ct)] = {"err": ((a * Y - Ys).norm(dim=0) / Ys.norm(dim=0)).median().item(),
                            "cos": ((Y * Ys).sum(0) / (Y.norm(dim=0) * Ys.norm(dim=0))).median().item()}
        return out

    def solve(C):
        L, info = torch.linalg.cholesky_ex(0.5 * (C + C.T))
        return None if int(info) != 0 else torch.cholesky_solve(G, L)

    name = os.path.basename(side_path)[:-3]
    res = {"side": name, "d": d, "rows": [], "tail_frac": {}}
    for k in [k for k in KS if k <= K_CAP * d]:
        res["tail_frac"][str(k)] = (ev[k:].sum() / ev.sum()).item()
        U0 = torch.linalg.qr(torch.randn(d, k, generator=torch.Generator().manual_seed(7), dtype=f64))[0]
        for ce in C_E:
            th = ce * tb
            Sig = T1 + th * I
            Psi = dT + th
            sq = Psi.sqrt()
            U, K, _ = polon_refresh(Sig / (sq[:, None] * sq[None, :]), U0, k, n_ref=N_EMU)
            Y = solve(sq[:, None] * (I + (U * (K - 1)) @ U.T) * sq[None, :])
            res["rows"].append({"est": "emu", "k": k, "c_e": ce, "pd": Y is not None, "scores": score(Y)})
            Ub = U                                    # FA starts from the emulated basis in diag(T_1)+θ coordinates
            for t in range(1, N_FA + 1):
                sq = Psi.sqrt()
                U, K, _ = polon_refresh(Sig / (sq[:, None] * sq[None, :]), Ub, k, seed=t)
                W = sq[:, None] * U
                pre = dT + th - (W * W * (K - 1)).sum(1)
                Psi_new = pre.clamp_min(th)
                Ub = warm_basis(U, Psi, Psi_new)
                Psi = Psi_new
            Y = solve(torch.diag(Psi) + (W * (K - 1)) @ W.T)
            res["rows"].append({"est": "fa20", "k": k, "c_e": ce, "pd": Y is not None, "scores": score(Y),
                                "frac_floor": (pre <= th).double().mean().item()})
        json.dump(res, open(out_path, "w"), indent=1)
        print(f"k {k} done", flush=True)
    print("KSWEEP_OK", name)


if __name__ == "__main__":
    main(*sys.argv[1:3])
