"""Applied d-side step of four estimators vs the dense target step, and the stability of a warm one-step FA refit.

Per side (step 562, T_1 = B128 second moment of half 1, estimator_fa.t_at_batch), θ = 0.1 τ̄_1, Σ* = T_1 + θI,
target P* = Σ*⁻¹. Test vectors g: the r = 256 held-out mean-gradient rows x̄_2 = m_1 / n of half 2 (per-batch rows
are not stored). For an estimator P: Y = P G, Y* = P* G, one global scale α = ⟨Y, Y*⟩ / ‖Y‖² per side (the step's
magnitude is set by the merged-Frobenius rule), err_i = ‖α Y_i − Y*_i‖ / ‖Y*_i‖, cos_i = cos(Y_i, Y*_i); medians
over the r rows.
Estimators:
  polon_stored  the checkpoint's applied metric (estimator_fa.polon_stored_C).
  polon_emu_θ   one polon refresh (estimator_fa.polon_refresh, warm basis = stored U re-based) of
                R = Ψ^-½ Σ* Ψ^-½, Ψ = diag(T_1) + θ (no tail refit); C = Ψ^½ (I + U(K − I)Uᵀ) Ψ^½.
  fa_θ_t        warm one-step-per-refresh FA: Ψ_0 = q̃ + θ (q̃ = polon's stored diagonal rescaled to mean diag T_1);
                refresh t: (U, K) = polon_refresh of Ψ_{t-1}^-½ Σ* Ψ_{t-1}^-½ (KL selection λ − 1 − log λ, warm basis
                carried and re-based), head H_t = Ψ_{t-1}^½ U (K − I) Uᵀ Ψ_{t-1}^½,
                pre_t = diag(T_1) + θ − diag(H_t), Ψ_t = max(pre_t, θ); deployed C_t = diag(Ψ_t) + H_t. t = 1, 2, 5, 20.
  fa0_t         the same with θ = 0 in Σ*, Ψ_0 and the floor (floor 1e-12 · mean diag T_1 only to keep Ψ > 0).
Stability per refresh: min_i pre_t / θ (fa0: / τ̄_1), fraction of coordinates with pre_t below the floor θ
(fa0: ≤ 0), ‖Ψ_t − Ψ_{t-1}‖ / ‖Ψ_t‖; non-PD C_t is reported (Cholesky failure), not repaired.
usage: python estep_check.py <side.pt> <polon_state.pt> <out.json>
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling script, not a package (results/ dir)
from estimator_fa import f64, polon_refresh, polon_stored_C, t_at_batch, warm_basis  # noqa: E402

C_TH = 0.1
T_REPORT = (1, 2, 5, 20)


def main(side_path, state_path, out_path):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    z = torch.load(side_path, map_location="cpu", weights_only=False)
    n = z["n"]
    T1, _ = t_at_batch(z["S0"].to(f64), z["m0"].to(f64), n)
    G = (z["m1"].to(f64) / n).T                                   # d x r held-out mean-gradient rows
    del z
    d = T1.shape[0]
    tb = T1.trace().item() / d
    th = C_TH * tb
    I = torch.eye(d, dtype=f64)
    dT = T1.diagonal().clone()
    Ystar = torch.cholesky_solve(G, torch.linalg.cholesky(T1 + th * I))

    def score(Y):
        if Y is None:
            return {"err": float("nan"), "cos": float("nan"), "pd": False}
        a = (Y * Ystar).sum() / (Y * Y).sum()
        err = ((a * Y - Ystar).norm(dim=0) / Ystar.norm(dim=0)).median().item()
        cos = ((Y * Ystar).sum(0) / (Y.norm(dim=0) * Ystar.norm(dim=0))).median().item()
        return {"err": err, "cos": cos, "pd": True}

    def solve(C):
        L, info = torch.linalg.cholesky_ex(0.5 * (C + C.T))
        return None if int(info) != 0 else torch.cholesky_solve(G, L)

    Z = torch.load(state_path, map_location="cpu", weights_only=False)
    name = os.path.basename(side_path)[:-3]
    s = name[-1]
    pair = [i for i, nm in Z["names"].items() if nm == name[:-2]][0]
    st = Z["pair_state"][pair]
    P, info = polon_stored_C(st, s, d, Z["delta"])
    k = info["k"]
    U_st, Dw = info["U"], st[f"lrDw_{s}"].to(f64)
    out = {"side": name, "d": d, "k": k, "theta_over_tbar": C_TH, "est": {}, "stab": {}}
    out["est"]["polon_stored"] = score(P @ G)
    del P
    # polon emulated + θ, no tail refit
    Psi = dT + th
    Psi = Psi + Z["delta"] * Psi.amax()
    sq = Psi.sqrt()
    U, K, _ = polon_refresh((T1 + th * I) / (sq[:, None] * sq[None, :]), warm_basis(U_st, Dw, Psi), k)
    out["est"]["polon_emu_θ"] = score(solve(sq[:, None] * (I + (U * (K - 1)) @ U.T) * sq[None, :]))
    out["polon_emu_n_lt1"] = int((K < 1).sum())
    qt = info["q"] * (dT.mean() / info["q"].mean())
    for tag, thx in (("fa_θ", th), ("fa0", 0.0)):
        Sig = T1 + thx * I
        floor = thx if thx > 0 else 1e-12 * tb
        Psi = (qt + thx).clamp_min(floor)
        Ub = warm_basis(U_st, Dw, Psi)
        rows = []
        for t in range(1, max(T_REPORT) + 1):
            sq = Psi.sqrt()
            U, K, _ = polon_refresh(Sig / (sq[:, None] * sq[None, :]), Ub, k, seed=t)
            W = sq[:, None] * U
            dH = (W * W * (K - 1)).sum(1)
            pre = dT + thx - dH
            Psi_new = pre.clamp_min(floor)
            row = {"t": t, "min_pre_over": (pre.min() / (thx if thx > 0 else tb)).item(),
                   "frac_floor": (pre <= floor).double().mean().item(),
                   "rel_change": ((Psi_new - Psi).norm() / Psi_new.norm()).item(), "n_lt1": int((K < 1).sum())}
            if t in T_REPORT:
                C = torch.diag(Psi_new) + (W * (K - 1)) @ W.T
                row.update(score(solve(C)))
                out["est"][f"{tag}_{t}"] = {kk: row[kk] for kk in ("err", "cos", "pd")}
            rows.append(row)
            Ub = warm_basis(U, Psi, Psi_new)
            Psi = Psi_new
        out["stab"][tag] = rows
    json.dump(out, open(out_path, "w"), indent=1)
    print("ESTEP_OK", name, {kk: round(v["err"], 3) for kk, v in out["est"].items()})


if __name__ == "__main__":
    main(*sys.argv[1:4])
