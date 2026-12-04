"""Estimator damping sweep, same step-error setup as estep_check.py (read its docstring for err / cos / g / α).

Targets P*_t = (T_1 + c_t τ̄_1 I)⁻¹, c_t ∈ {0.03, 0.1}. Estimators at their own damping θ_e = c_e τ̄_1,
c_e ∈ {0.01, 0.03, 0.1, 0.3, 1}:
  emu   polon emulated + θ_e (one refresh, no tail refit), as estep_check "polon_emu_θ"
  fa20  warm one-step-per-refresh FA + θ_e after 20 refreshes, floor θ_e, as estep_check "fa_θ_20"
Per (estimator, c_e): err and cos against each target, PD of the deployed C, and for fa20 the fraction of
coordinates with pre-floor Ψ ≤ θ_e at refresh 20.
usage: python estep_sweep.py <side.pt> <polon_state.pt> <out.json>
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling script, not a package (results/ dir)
from estimator_fa import f64, polon_refresh, polon_stored_C, t_at_batch, warm_basis  # noqa: E402

C_T = (0.03, 0.1)
C_E = (0.01, 0.03, 0.1, 0.3, 1.0)
N_REF = 20


def main(side_path, state_path, out_path):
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

    Z = torch.load(state_path, map_location="cpu", weights_only=False)
    name = os.path.basename(side_path)[:-3]
    s = name[-1]
    pair = [i for i, nm in Z["names"].items() if nm == name[:-2]][0]
    st = Z["pair_state"][pair]
    _, info = polon_stored_C(st, s, d, Z["delta"])
    k = info["k"]
    U_st, Dw = info["U"], st[f"lrDw_{s}"].to(f64)
    qt = info["q"] * (dT.mean() / info["q"].mean())
    res = {"side": name, "d": d, "k": k, "rows": []}
    for ce in C_E:
        th = ce * tb
        Sig = T1 + th * I
        Psi = dT + th
        Psi = Psi + Z["delta"] * Psi.amax()
        sq = Psi.sqrt()
        U, K, _ = polon_refresh(Sig / (sq[:, None] * sq[None, :]), warm_basis(U_st, Dw, Psi), k)
        Y = solve(sq[:, None] * (I + (U * (K - 1)) @ U.T) * sq[None, :])
        res["rows"].append({"est": "emu", "c_e": ce, "pd": Y is not None, "scores": score(Y)})
        Psi = (qt + th).clamp_min(th)
        Ub = warm_basis(U_st, Dw, Psi)
        for t in range(1, N_REF + 1):
            sq = Psi.sqrt()
            U, K, _ = polon_refresh(Sig / (sq[:, None] * sq[None, :]), Ub, k, seed=t)
            W = sq[:, None] * U
            pre = dT + th - (W * W * (K - 1)).sum(1)
            Psi_new = pre.clamp_min(th)
            Ub = warm_basis(U, Psi, Psi_new)
            Psi = Psi_new
        Y = solve(torch.diag(Psi) + (W * (K - 1)) @ W.T)
        res["rows"].append({"est": "fa20", "c_e": ce, "pd": Y is not None, "scores": score(Y),
                            "frac_floor": (pre <= th).double().mean().item()})
    json.dump(res, open(out_path, "w"), indent=1)
    print("SWEEP_OK", name)


if __name__ == "__main__":
    main(*sys.argv[1:4])
