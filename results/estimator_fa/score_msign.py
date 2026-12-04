"""Post-msign gate: score each trained arm's APPLIED update, not its metric.

Map G ↦ ΔW (kl-lowrank-polar-lora, --precond one-sided, --cw_merged_fro, power 1; `_cw_apply_grouped` non-fold
branch as documented in lora_playground/applied_metric.py, `merged_fro_step` at optim.py:1620):
  side X ∈ {A, B}, rows M_X (A: Bᵀ G, r x d_in; B: A Gᵀ, r x d_out; in training the momentum, here one B128 batch),
  metric P_X = S_X S_Xᵀ:   W_X = msign(M_X S_X) S_Xᵀ        (depends on P_X only: S = P^½ O, msign(M P^½ O) Oᵀ = msign(M P^½))
  Ŵ_X = W_X / ‖W_X‖_F,  dA = −s Ŵ_A,  dB = −s Ŵ_Bᵀ,  ΔW = scale (B dA + dB A),  s = lr / ‖scale (B Ŵ_A + Ŵ_Bᵀ A)‖_F
  (LoRA+ multiplier 1, scale = α/r = 1). The direction of ΔW is ∝ −(B Ŵ_A + Ŵ_Bᵀ A); s cancels in a cosine.
Arms (metric from T_1 of the n = 512 capture, B128): dense_c S = (T_1 + c τ̄_1 I)^-½, c ∈ {0.1125, 0.45, 1.8};
pow½ S = (T_1 + 0.45 τ̄_1 I)^-¼; polon S = D^-½ X from the checkpoint state (estimator_fa.polon_stored_C).
Scores per pair, per B128 batch j (8 consecutive B16 batches of gpu_rows.py, seed 21, disjoint from the T capture):
  dist  = 1 − cos(ΔW_arm, ΔW_target), target = dense_0.1125                       (lower is better)
  dec   = ⟨g, u⟩ / sqrt(Σ_X tr(Ŵ_X T_2,X Ŵ_Xᵀ)),  u = (Ŵ_A, Ŵ_B), g = (x̄_2,A, x̄_2,B) the held-out half-2 mean rows
          of the n = 512 capture, T_2 its B128 second moment: the quadratic model's decrease at the best common s
          with d-side curvature T_2 (identity on the r side), as the merged rule moves both factors by one s.
          (higher is better)
Per pair: median over batches. usage: python score_msign.py <pair name> <rows_dir> <tdir_n512> <out.json>
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling script, not a package (results/ dir)
from estimator_fa import f64, t_at_batch  # noqa: E402

QB = 64
ARMS = ("dense_0.1125", "dense_0.45", "pow½_0.45", "polon", "dense_1.8")


def msign(Z):
    U, _, Vh = torch.linalg.svd(Z, full_matrices=False)
    return U @ Vh


def side_roots(name, s, tdir, st, delta):
    z = torch.load(os.path.join(tdir, f"{name}_{s}.pt"), map_location="cpu", weights_only=False)
    n = z["n"]
    T1, _ = t_at_batch(z["S0"].to(f64), z["m0"].to(f64), n)
    T2, _ = t_at_batch(z["S1"].to(f64), z["m1"].to(f64), n)
    g = z["m1"].to(f64) / n
    d = T1.shape[0]
    tb = T1.trace().item() / d
    lam, V = torch.linalg.eigh(T1)
    lam = lam.clamp_min(0)
    S = {f"dense_{c}": (V * (lam + c * tb).rsqrt()) @ V.T for c in (0.1125, 0.45, 1.8)}
    S["pow½_0.45"] = (V * (lam + 0.45 * tb).pow(-0.25)) @ V.T
    qq, sc = st[f"lrUq_{s}"], st[f"lrUs_{s}"]
    k = qq.shape[-1]
    U = (qq.reshape(-1, QB, k).float() * sc.float()[:, None, :]).reshape(-1, k)[:d].to(f64)
    K = st[f"lrK_{s}"].to(f64)
    q = st["Q" if s == "A" else "P"].to(f64)
    dm12 = ((q + delta * q.amax()) / q.amax()).rsqrt()
    S["polon"] = dm12[:, None] * (torch.eye(d, dtype=f64) + (U * (K.rsqrt() - 1.0)) @ U.T)
    return S, T2, g


def main(name, rows_dir, tdir, out_path):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    Z = torch.load(os.path.join(tdir, "polon_state.pt"), map_location="cpu", weights_only=False)
    pair = [i for i, nm in Z["names"].items() if nm == name][0]
    st, delta = Z["pair_state"][pair], Z["delta"]
    F = torch.load(os.path.join(rows_dir, "factors.pt"), map_location="cpu", weights_only=False)[name]
    Bf, Af = F["B"].to(f64), F["A"].to(f64)
    roots, T2, g, X = {}, {}, {}, {}
    for s in "AB":
        roots[s], T2[s], g[s] = side_roots(name, s, tdir, st, delta)
        Xs = torch.load(os.path.join(rows_dir, f"{name}_{s}.pt"), map_location="cpu", weights_only=False)["X"]
        nb = Xs.shape[0] // 8
        X[s] = Xs[:nb * 8].to(f64).reshape(nb, 8, *Xs.shape[1:]).mean(1)      # B128 batches
    nb = X["A"].shape[0]
    res = {a: {"dist": [], "dec": []} for a in ARMS}
    for j in range(nb):
        dW, What = {}, {}
        for a in ARMS:
            Wh = {}
            for s in "AB":
                Sx = roots[s][a]
                W = msign(X[s][j] @ Sx) @ Sx.T
                Wh[s] = W / W.norm()
            What[a] = Wh
            dW[a] = Bf @ Wh["A"] + Wh["B"].T @ Af
            num = sum((g[s] * Wh[s]).sum() for s in "AB")
            den = sum(((Wh[s] @ T2[s]) * Wh[s]).sum() for s in "AB")
            res[a]["dec"].append((num / den.sqrt()).item())
        t = dW["dense_0.1125"]
        for a in ARMS:
            res[a]["dist"].append(1.0 - ((dW[a] * t).sum() / (dW[a].norm() * t.norm())).item())
    out = {"pair": name, "d": {s: X[s].shape[-1] for s in "AB"}, "nb": nb,
           "median": {a: {kk: float(torch.tensor(v).median()) for kk, v in res[a].items()} for a in ARMS},
           "per_batch": res}
    json.dump(out, open(out_path, "w"), indent=1)
    print("MSIGN_OK", name, {a: round(out["median"][a]["dist"], 4) for a in ARMS})


if __name__ == "__main__":
    main(*sys.argv[1:5])
