"""Composed final-loss model evaluated on the toy (toy.py output) vs the toy's exact loss-gap trajectory.

Per arm (δ) and cell, at the captured state t_c (spectrum held FIXED over the whole run, as results/delta_traj/traj.py):
  L      = blockdiag(L_A, L_B), L_X = √s_X Kᵀ Wop^1/2 (precond_sharpness mean map; Y = L Lᵀ = P_eff, s from the realized step)
  H      = exact population Gauss-Newton at (A, B) of the capture state
  M'     = Lᵀ H L (same nonzero spectrum as Y^1/2 H Y^1/2), eigenpairs (μ_i, v_i)
  Cn_ii  = v_iᵀ Lᵀ C L v_i, C = σ² H / b (Fisher identity, exact here) or C from per-sample grads ("meas")
  ε_t    = realized ‖ΔW_t‖ / ‖ΔW_tc‖ (S from realized step norms)
  per mode: g = μ x + ζ, m' = β m + (1-β) g, x' = x − ε_t (β m' + (1-β) g)  (EMA-Nesterov, exact mean + covariance)
  x(0)   = v_iᵀ L⁻¹ (θ0 − θ*)  (signal; 0 for init "opt"),  L_model(t) = ½ Σ μ_i (E[x_i]² + Var x_i)
Variants: own (each arm's own state/metric), cf (polon state, D^-1/2 = rdinv(q, 1e-8), same X, merged-Fro s: the real
model's polon_d8 construction).
# SPLIT: n/a, H exact and noise from fresh population samples; nothing selected on per-sample data
usage: python compose_model.py <toy.pt> [cell_index ...]
"""
import sys, math
import numpy as np
import torch

BETA = 0.9


def L_of(parts, K, r, d_in, d_out):
    (VcA, VtA, sWA, trA), (VcB, VtB, sWB, trB) = parts
    Ka, Kb = K
    VcA, VtA, sWA, VcB, VtB, sWB, Ka, Kb = [x.double().contiguous() for x in (VcA, VtA, sWA, VcB, VtB, sWB, Ka, Kb)]
    LA = torch.kron(VcA, Ka @ VtA) * sWA.reshape(-1)[None, :]
    LB = torch.kron(Kb.T @ VtB, VcB) * sWB.T.contiguous().reshape(-1)[None, :]
    return torch.block_diag(LA, LB)


def gn(A, B, pb):
    Sig, Lam = pb["Sig"], pb["Lam"]
    r, d_in = A.shape; d_out = B.shape[0]
    BtLB = B.T @ (Lam[:, None] * B)
    HAA = torch.kron(BtLB, Sig)
    HBB = torch.kron(torch.diag(Lam), A @ Sig @ A.T)
    HAB = torch.einsum("ao,ib->aiob", B.T * Lam[None, :], Sig @ A.T).reshape(r * d_in, d_out * r)
    return torch.cat([torch.cat([HAA, HAB], 1), torch.cat([HAB.T, HBB], 1)], 0)


def recursion(mu, cn, x0, eps):
    """mean/cov recursion per mode; returns L(t) for t = 1..T (after step t)."""
    # g = μ x + ζ (Var ζ = cn), m' = β m + (1-β) g, x' = x − ε (β m' + (1-β) g); m carried in g units
    mu = mu.astype(np.float64); n = cn
    b = BETA
    mx, mm = x0.copy(), np.zeros_like(x0)
    Cxx = np.zeros_like(mu); Cxm = np.zeros_like(mu); Cmm = np.zeros_like(mu)
    out = np.zeros(len(eps))
    for t, e in enumerate(eps):
        q = e * mu
        a, bm, bx, c_ = 1 - q * (1 - b * b), -e * b * b, -e * (1 - b * b), (1 - b) * mu
        nCxx = a * a * Cxx + 2 * a * bm * Cxm + bm * bm * Cmm + bx * bx * n
        nCxm = a * c_ * Cxx + (a * b + bm * c_) * Cxm + bm * b * Cmm + bx * (1 - b) * n
        nCmm = c_ * c_ * Cxx + 2 * c_ * b * Cxm + b * b * Cmm + (1 - b) ** 2 * n
        Cxx, Cxm, Cmm = nCxx, nCxm, nCmm
        mx, mm = a * mx + bm * mm, c_ * mx + b * mm
        out[t] = 0.5 * float((mu * (mx * mx + Cxx)).sum())
    return out


def model_traj(rec_parts, K, A, B, theta0, pb, sig, b, eps, Cmeas=None):
    r, d_in = A.shape; d_out = B.shape[0]
    L = L_of(rec_parts, K, r, d_in, d_out)
    H = gn(A, B, pb)
    Mp = L.T @ H @ L
    mu, V = torch.linalg.eigh(0.5 * (Mp + Mp.T))
    mu = mu.clamp_min(0)
    LV = L @ V
    cn_f = (sig ** 2 / b) * torch.einsum("pi,pq,qi->i", LV, H, LV)
    th = torch.cat([pb_flat(pb)])
    x0 = torch.linalg.solve(L, theta0 - th) if theta0 is not None else torch.zeros_like(mu)
    x0 = V.T @ x0
    res = dict(trM=float(mu.sum()), mu=mu.numpy())
    res["fisher"] = recursion(mu.numpy(), cn_f.numpy(), x0.numpy(), eps)
    res["noise_only"] = recursion(mu.numpy(), cn_f.numpy(), np.zeros(len(mu)), eps)
    if Cmeas is not None:
        cn_m = torch.einsum("pi,pq,qi->i", LV, Cmeas, LV)
        res["meas"] = recursion(mu.numpy(), cn_m.numpy(), x0.numpy(), eps)
    return res


def pb_flat(pb):
    return torch.cat([pb["Astar"].reshape(-1), pb["Bstar"].reshape(-1)])


def cmeas(A, B, pb, sig, b, n=20000, seed=5):
    import importlib.util, os
    sp = importlib.util.spec_from_file_location("toy", os.path.join(os.path.dirname(os.path.abspath(__file__)), "toy.py"))
    toy = importlib.util.module_from_spec(sp); sp.loader.exec_module(toy)
    g = torch.Generator().manual_seed(seed)
    x, e = toy.draw(pb, n, g, sig)
    gA, gB = toy.per_sample_grads(A, B, pb, x, e)
    G = torch.cat([gA.reshape(n, -1), gB.reshape(n, -1)], 1)
    G = G - G.mean(0)
    return G.T @ G / (n - 1) / b


def main():
    d = torch.load(sys.argv[1], weights_only=False)
    k = d["meta"]["k"]; pb = d["problem"]; sig, b = k["sigma"], k["b"]
    T = k["T"]; cells = d["meta"]["cells"]
    sn = d["step_norm"]                                   # (arms, T, cells)
    caps = {c["arm"]: c for c in d["caps"]}
    tc = caps[0]["step"]
    steps = np.array([s for s, _ in d["loss"][0]])
    meas = {ai: np.array([v for _, v in d["loss"][ai]]) for ai in d["loss"]}
    sel = [int(x) for x in sys.argv[2:]] or range(len(cells))
    init0 = d["init_loss"]
    out = {}
    for ci in sel:
        init = cells[ci][1]
        res = {}
        for ai in (0, 1):
            c = caps[ai]
            A, B = c["A"][ci], c["B"][ci]
            eps = sn[ai, :, ci] / sn[ai, tc, ci]
            th0 = None
            if init.startswith("pert"):
                rho = float(init[4:]) if len(init) > 4 else k["rho"]
                g = torch.Generator().manual_seed(777 + cells[ci][0])
                As, Bs = pb["Astar"], pb["Bstar"]
                A0 = As + rho * As.pow(2).mean().sqrt() * torch.randn(As.shape, generator=g, dtype=torch.float64)
                B0 = Bs + rho * Bs.pow(2).mean().sqrt() * torch.randn(Bs.shape, generator=g, dtype=torch.float64)
                th0 = torch.cat([A0.float().double().reshape(-1), B0.float().double().reshape(-1)])
            parts = [c["parts"][2 * ci], c["parts"][2 * ci + 1]]
            res[ai] = model_traj(parts, c["K"][ci], A, B, th0, pb, sig, b, eps, cmeas(A, B, pb, sig, b))
            if ai == 0 and "cf" in c:
                cf = c["cf"]
                res["cf"] = model_traj([cf["parts"][2 * ci], cf["parts"][2 * ci + 1]], cf["K"][ci], A, B, th0, pb,
                                       sig, b, eps)
        out[ci] = res
        idx = steps - 1
        print(f"\n=== cell {cells[ci]} (capture step {tc}; init loss {init0[ci]:.3e}) ===")
        print(f"tr M': polon {res[0]['trM']:.4e}  d8 {res[1]['trM']:.4e}  cf-d8 {res['cf']['trM']:.4e}")
        print("columns: step | toy L_polon | toy gap (d8 − polon) | model L_polon (Fisher C) | model gap own-state "
              "[Fisher C / measured C / noise-only] | model gap cf (polon state, d8 D)")
        for j, t in enumerate(steps):
            if t % max(1, T // 20) and t != steps[-1]:
                continue
            ti = t - 1
            mg = res[1]["fisher"][ti] - res[0]["fisher"][ti]
            mgm = res[1]["meas"][ti] - res[0]["meas"][ti]
            mgn = res[1]["noise_only"][ti] - res[0]["noise_only"][ti]
            cg = res["cf"]["fisher"][ti] - res[0]["fisher"][ti]
            print(f"{t:5d} | {meas[0][j, ci]:.4e} | {meas[1][j, ci] - meas[0][j, ci]:+.3e} | "
                  f"{res[0]['fisher'][ti]:.4e} | {mg:+.3e} / {mgm:+.3e} / {mgn:+.3e} | {cg:+.3e}")
    torch.save(out, sys.argv[1].replace(".pt", "_model%s.pt" % "_".join(sys.argv[2:])))
    print("MODEL_OK")


if __name__ == "__main__":
    main()
