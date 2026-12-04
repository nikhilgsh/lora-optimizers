"""Step errors on the 512 held-out real rows (batches 112-119, 120-127 as two B128 means).

Per (side, step t): Y = Σ̂⁻¹G rows, scored as e(Ŷ, Y_ref) = ‖α Ŷ − Y_ref‖_F / ‖Y_ref‖_F with one α = ⟨Ŷ, Y_ref⟩/‖Ŷ‖²
(the merged-Frobenius rule sets the step's magnitude; results/estimator_fa/estep_check.py convention).
References:
  fp32 cand + θ (cand_real.py, UDT fp32);
  dense (T_t + θ_t I)⁻¹: T_t = debiased EMA (cb = 0.99) of the same blocks ZᵀZ, Z = (mean of the step's 8 B16 batches)/√r,
  replayed from fa_real.py's stream (Generator(5), randperm(112)[:8] per step); θ_t = c·tr T_t/d, c = 0.1.
FA + θ fp32: the factors fa_real.py saved for the same stream (Σ̂ = Dw^½ (I + U (K − 1) Uᵀ) Dw^½, Woodbury inverse):
/mnt/ceph/users/nghosh/polon_fa_lowbit/real (steps 20-80) and real12 (d = 512, steps 20-240).
Known-answer check (fp32 cand only): the saved deployed Y against an explicit fp64 inverse of
D^½ (I + U (K/ℓ − 1) Uᵀ) D^½ + θ̃ I, D = q/max q + δ, from the saved state.
usage: score.py SIDE [SIDE ...]  -> one JSON line per (side, step, arm)."""
import json, os, sys
import torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
C, CB, R, DELTA = 0.1, 0.99, 256, 1e-4
CAND = "/mnt/ceph/users/nghosh/lowbit_estimator/cand"
DREF = "/mnt/ceph/users/nghosh/lowbit_estimator/dense"
FA = {80: "/mnt/ceph/users/nghosh/polon_fa_lowbit/real", 240: "/mnt/ceph/users/nghosh/polon_fa_lowbit/real12"}
os.makedirs(DREF, exist_ok=True)


def err(Yh, Yr):
    Yh, Yr = Yh.double(), Yr.double()
    a = (Yh * Yr).sum() / (Yh * Yh).sum()
    return ((a * Yh - Yr).norm() / Yr.norm()).item(), a.item()


def fa_apply(f, G):
    U, K, Dw = f["U"].double(), f["K"].double(), f["Dw"].double()
    Dm = torch.diag(K - 1); W = G / Dw.sqrt()
    Mid = torch.linalg.solve(torch.eye(len(K), dtype=torch.float64) + (U.T @ U) @ Dm, U.T @ W.T)
    return (W.T - U @ (Dm @ Mid)).T / Dw.sqrt()


for side in sys.argv[1:]:
    X = torch.load(f"/mnt/ceph/users/nghosh/estimator_fa_T/rows562_seed21/{side}.pt", map_location="cpu",
                   weights_only=False, mmap=True)["X"]
    d = X.shape[-1]
    G = torch.cat([X[112:120].double().mean(0), X[120:128].double().mean(0)])
    nstep = 240 if d == 512 else 80
    steps = list(range(20, nstep + 1, 20))
    dense = {}
    if all(os.path.exists(f"{DREF}/{side}_s{t}.pt") for t in steps):
        dense = {t: torch.load(f"{DREF}/{side}_s{t}.pt") for t in steps}
    else:
        gsel = torch.Generator().manual_seed(5)
        T = torch.zeros(d, d, dtype=torch.float64)
        for t in range(1, nstep + 1):
            b = torch.randperm(112, generator=gsel)[:8]
            Z = X[b].double().mean(0) / R ** 0.5
            T.mul_(CB).addmm_(Z.T, Z, alpha=1 - CB)
            if t % 20 == 0:
                Tt = T / (1 - CB ** t)
                th = C * Tt.diagonal().mean()
                L = torch.linalg.cholesky(Tt + th * torch.eye(d, dtype=torch.float64))
                Y = torch.cholesky_solve(G.T, L).T
                dense[t] = Y.float()
                torch.save(dense[t], f"{DREF}/{side}_s{t}.pt")
    for t in steps:
        Yd = dense[t]
        cand = {u: torch.load(f"{CAND}/cand_{u}_{side}_s{t}.pt") for u in ("fp32", "bf16", "int8", "int4sr")
                if os.path.exists(f"{CAND}/cand_{u}_{side}_s{t}.pt")}
        fdir = FA[80] if t <= 80 and d != 512 else FA[240] if d == 512 else None
        ffa = f"{fdir}/fp32_{side}_p0_s{t}.pt" if fdir else None
        Yfa = fa_apply(torch.load(ffa), G) if ffa and os.path.exists(ffa) else None
        out = []
        if "fp32" in cand:
            s0 = cand["fp32"]
            q = s0["q"].double(); Dd = q / q.max() + DELTA
            U = s0["U"].double(); lam = (s0["K"] / s0["l"]).double()
            Sig = Dd.sqrt()[:, None] * (torch.eye(d, dtype=torch.float64) + (U * (lam - 1)) @ U.T) * Dd.sqrt()[None, :]
            Sig += s0["Xth"].double() * torch.eye(d, dtype=torch.float64)
            Yx = torch.linalg.solve(Sig, G.T).T
            e, a = err(s0["Y"], Yx)
            out.append(dict(arm="known_answer_deployed_vs_explicit", ref="explicit", err=e, alpha=a))
        for u, s in cand.items():
            if u != "fp32" and "fp32" in cand:
                e, a = err(s["Y"], cand["fp32"]["Y"])
                out.append(dict(arm=f"cand_{u}", ref="cand_fp32", err=e, alpha=a))
            e, a = err(s["Y"], Yd)
            out.append(dict(arm=f"cand_{u}", ref="dense", err=e, alpha=a))
        if Yfa is not None:
            e, a = err(Yfa, Yd)
            out.append(dict(arm="fa_fp32", ref="dense", err=e, alpha=a))
            if "fp32" in cand:
                e, a = err(cand["fp32"]["Y"], Yfa)
                out.append(dict(arm="cand_fp32", ref="fa_fp32", err=e, alpha=a))
        for r in out:
            print(json.dumps(dict(side=side, d=d, step=t, **r)), flush=True)
