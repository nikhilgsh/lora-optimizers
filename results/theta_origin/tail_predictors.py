"""Which predictor of a tail direction's HELD-OUT curvature is best? (shrinkage-to-diagonal justification test)
Per side (polon s4500, d <= 2048, 22 sides): eigvecs v_j, τ_j of T1 (batches 0..47); tail = ranks > k (k = sketch rank).
Target c_j = v_jᵀ T2 v_j (disjoint batches 48..95).
Predictors: (a) in-sample τ_j; (b) diagonal model v_jᵀ diag(T1) v_j; (b_q) same with polon's EMA diagonal q
rescaled to T units (AM(q) -> τ̄); (c) PPCA constant = mean tail τ of T1.
Error: rms over tail directions of log(pred / c_j); also median log bias.
PREDICTION (written before running): (b) lowest rms on most sides. KILL: (a) or (c) beats (b) on most sides."""
import glob, numpy as np, torch
G = torch.load("/mnt/ceph/users/nghosh/theta_origin_T/gpu_pass.pt", map_location="cpu", weights_only=False)["sides"]
torch.set_num_threads(16)
rows = []
for name, s in G.items():
    d, k = int(s["d"]), int(s["k"])
    if d > 2048 or k >= d: continue
    f = "/mnt/ceph/users/nghosh/theta_origin_T/" + name.replace("|", "_") + ".pt"
    TT = torch.load(f, map_location="cpu", weights_only=False)
    T1, T2 = TT["T1"].double(), TT["T2"].double()
    w, V = torch.linalg.eigh(T1); w, V = w.flip(0), V.flip(1)
    Vt = V[:, k:]; tau = w[k:].numpy()
    c = torch.einsum("ij,ik,kj->j", Vt, T2, Vt).numpy()
    dg = torch.diagonal(T1); pb = (Vt * Vt * dg[:, None]).sum(0).numpy()
    q = np.asarray(s["qt"], dtype=np.float64); qT = q * (dg.mean().item() / np.asarray(s["q"], dtype=np.float64).mean())
    pbq = (Vt * Vt * torch.from_numpy(qT)[:, None]).sum(0).numpy()
    pc = np.full_like(tau, tau.mean())
    ok = (c > 0) & (tau > 0)
    err = lambda p: (np.sqrt(np.mean(np.log(p[ok] / c[ok]) ** 2)), np.median(np.log10(p[ok] / c[ok])))
    rows.append([d] + [x for p in (tau, pb, pbq, pc) for x in err(p)])
R = np.array(rows); names = ["(a) in-sample τ", "(b) diag(T1)", "(b_q) polon q", "(c) PPCA const"]
print(f"{len(R)} sides (d<=2048). Columns: predictor | rms log error, median [q10,q90] | median log10 bias (pred/held-out) | sides where best")
best = np.argmin(R[:, [1, 3, 5, 7]], axis=1)
for i, n in enumerate(names):
    e, b = R[:, 1 + 2 * i], R[:, 2 + 2 * i]
    print(f"  {n:18s} | {np.median(e):.3f} [{np.quantile(e,.1):.3f}, {np.quantile(e,.9):.3f}] | {np.median(b):+.3f} | {np.mean(best==i):.0%}")
wb = np.mean(best == 1) + np.mean(best == 2)
print("VERDICT:", "SUPPORTED (diagonal predictors best on most sides)" if wb > 0.5 else "KILLED")
