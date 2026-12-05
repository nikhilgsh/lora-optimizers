"""Which part of the tracked correlation moves: per side, per rule (phi = sh, cand = main), steps 100-150 of the
precond_noise dumps, consecutive pairs (t, t+1), the same momentum m_t (analyze.py's u = m Y / ||m Y||_F, dYv = ||Δu||).
Y(diag, U, K, l) = diag^-1/2 Ñ^-1 diag^-1/2, Ñ = Λ^-1/2 N Λ^-1/2, N = l(I - UUᵀ) + U K Uᵀ, Λ = diag N;
in code Y ∝ S Sᵀ with S = Dinv_eff X, Dinv_eff = diag^-1/2 Λ^1/2, X = I + U((K/l)^-1/2 - 1)Uᵀ.
(1) split, diag held at q_t (cand's applied diagonal; the 2x3 grid showed the diagonal carries no excess):
    tot = Ñ(U1,K1,l1) vs Ñ(U0,K0,l0);  U part = Ñ(U1,K0,l0);  K part = Ñ(U0,K1,l1)
(2) principal angles of U_t vs U_{t+1}: ||sin θ||_F; out-of-span motion of each tracked column i,
    ||(I - Π_{t+1}) u_i||², ranked by K_i (desc), share in the bottom 10% ("edge") and top 10%.
(3) Pearson over pairs of ||sin θ||_F with rms_j |Δ (log D - mean log D)| of the rule's own D.
(4) phi counterfactual "rebased": its t+1 state re-expressed (`_oi_reexpress`, s = (D_t / D_{t+1})^1/2) and used
    with D_{t+1}, vs the actual phi metric at t (raw form Y = D^-1/2 N^-1 D^-1/2); also "D held": D_t with N_{t+1},
    and "D only": D_{t+1} with N_t.
(5) spectrum K_i / l: max, min (edge gap), median adjacent ratio K_(i+1)/K_(i) over the bottom 10%, n at the floor.
(6) per-coordinate projector motion ||ΔΠ e_j||², leverage h_j = ||U_t e_j||²: share of the total from the top 1% /
    10% of coordinates by h, and Spearman corr(motion_j, h_j).
usage: python ntilde_parts.py <dump dir> <out json> [tag ...]"""
import glob, json, os, re, sys, time
import torch

torch.set_default_dtype(torch.float64)
dd, outp = sys.argv[1], sys.argv[2]
files = glob.glob(os.path.join(dd, "step*_*.pt"))
tags = sys.argv[3:] or sorted({re.match(r"step\d+_(.*)\.pt", os.path.basename(f)).group(1) for f in files})


def ndiag(U, K, l):
    U2 = U.square()
    return l * (1 - U2.sum(1)).clamp_min(0) + (U2 * K).sum(1)


def u_of(m, Dinv, U, K, l):            # m Y / ||m Y||, Y = (Dinv X)(Dinv X)ᵀ, X = I + U(kp - 1)Uᵀ
    kp = (K / l).rsqrt()
    z = m * Dinv
    z = z + ((z @ U) * (kp - 1)) @ U.T
    o = z + ((z @ U) * (kp - 1)) @ U.T
    o = o * Dinv
    return o / o.norm()


def u_nt(m, q, U, K, l):               # diag q, normalized correlation of (U, K, l)
    return u_of(m, q.rsqrt() * ndiag(U, K, l).sqrt(), U, K, l)


def cholqr2(X):
    for _ in range(2):
        L = torch.linalg.cholesky(X.T @ X)
        X = torch.linalg.solve_triangular(L, X.T, upper=False).T
    return X


def reexpress(U, K, l, sc):            # `_oi_reexpress` (optim.py), one member
    d, k = U.shape
    SU = sc[:, None] * U
    Un = cholqr2(SU)
    B = Un.T @ SU
    s2, dk = sc.square(), K - l
    Kn = l * (s2[:, None] * Un.square()).sum(0) + (B.square() * dk[None, :]).sum(1)
    ln = (l * s2.sum() + (dk * SU.square().sum(0)).sum() - Kn.sum()) / (d - k)
    return Un, Kn, ln


def pearson(a, b):
    a, b = torch.tensor(a), torch.tensor(b)
    a, b = a - a.mean(), b - b.mean()
    return ((a * b).sum() / (a.norm() * b.norm())).item()


def spearman(a, b):
    ra = a.argsort().argsort().double(); rb = b.argsort().argsort().double()
    return pearson(ra.tolist(), rb.tolist())


def detrend(a):
    y = torch.tensor(a); t = torch.arange(len(a), dtype=y.dtype)
    X = torch.stack([torch.ones_like(t), t], 1)
    return (y - X @ torch.linalg.lstsq(X, y[:, None]).solution[:, 0]).tolist()


def load(rec, rn):
    R = rec[rn]
    return {x: R[x].double() for x in ("U", "K", "l", "Dinv")}


res = {}
for tag in tags:
    t0 = time.time()
    steps = sorted(int(re.match(rf"step(\d+)_{re.escape(tag)}\.pt", os.path.basename(f)).group(1))
                   for f in files if f.endswith(f"_{tag}.pt"))
    acc = {rn: {} for rn in ("phi", "cand")}
    spec = {rn: [] for rn in ("phi", "cand")}
    prev = None
    for s in steps:
        rec = torch.load(os.path.join(dd, f"step{s}_{tag}.pt"))
        cur = {"s": s, "m": rec["m"].double(), "phi": load(rec, "sh"), "cand": load(rec, "main")}
        for rn in ("phi", "cand"):
            K, l = cur[rn]["K"], cur[rn]["l"]
            kr = (K / l).sort(descending=True).values
            k = kr.numel(); nb = max(2, k // 10)
            bot = kr[-nb:]
            spec[rn].append([kr[0].item(), kr[-1].item(), (bot[1:] / bot[:-1]).median().item(),
                             int((kr <= 1 + 1e-6).sum())])
        if prev is not None and s == prev["s"] + 1:
            m = prev["m"]
            q0 = prev["cand"]["Dinv"] ** -2
            for rn in ("phi", "cand"):
                a, b = prev[rn], cur[rn]
                A = acc[rn]
                u0 = u_nt(m, q0, a["U"], a["K"], a["l"])
                A.setdefault("tot", []).append((u_nt(m, q0, b["U"], b["K"], b["l"]) - u0).norm().item())
                A.setdefault("Upart", []).append((u_nt(m, q0, b["U"], a["K"], a["l"]) - u0).norm().item())
                A.setdefault("Kpart", []).append((u_nt(m, q0, a["U"], b["K"], b["l"]) - u0).norm().item())
                ua = u_of(m, a["Dinv"], a["U"], a["K"], a["l"])
                A.setdefault("actual", []).append((u_of(m, b["Dinv"], b["U"], b["K"], b["l"]) - ua).norm().item())
                # (2) principal angles and per-column out-of-span motion ranked by K
                U0, U1 = a["U"], b["U"]
                M = U1.T @ U0
                sv = torch.linalg.svdvals(M).clamp(max=1.0)
                A.setdefault("sin", []).append((1 - sv.square()).sum().sqrt().item())
                col = (1 - M.square().sum(0)).clamp_min(0)            # ||(I - Π1) u0_i||²
                order = a["K"].argsort(descending=True)
                c = col[order]; k = c.numel(); nb = max(1, k // 10)
                tot = c.sum().clamp_min(1e-30)
                A.setdefault("edge_share", []).append((c[-nb:].sum() / tot).item())
                A.setdefault("top_share", []).append((c[:nb].sum() / tot).item())
                # (3) rule's own log-D increment
                lD0, lD1 = -2 * a["Dinv"].log(), -2 * b["Dinv"].log()
                x = (lD1 - lD1.mean()) - (lD0 - lD0.mean())
                A.setdefault("dlogD", []).append(x.square().mean().sqrt().item())
                # (6) projector motion per coordinate vs leverage
                h0, h1 = U0.square().sum(1), U1.square().sum(1)
                cross = ((U1 @ M) * U0).sum(1)
                mot = (h0 + h1 - 2 * cross).clamp_min(0)
                o = h0.argsort(descending=True); d = h0.numel()
                mt = mot.sum().clamp_min(1e-30)
                A.setdefault("lev_top1", []).append((mot[o[:max(1, d // 100)]].sum() / mt).item())
                A.setdefault("lev_top10", []).append((mot[o[:d // 10]].sum() / mt).item())
                A.setdefault("lev_spear", []).append(spearman(mot, h0))
                A.setdefault("hmax", []).append(h0.max().item())
            # (4) phi counterfactuals, raw form Y = D^-1/2 N^-1 D^-1/2 (Dinv = D^-1/2)
            a, b = prev["phi"], cur["phi"]
            ua = u_of(m, a["Dinv"], a["U"], a["K"], a["l"])
            sc = b["Dinv"] / a["Dinv"]            # = (D_t / D_{t+1})^1/2, the code's wh / oiW
            Ur, Kr, lr = reexpress(b["U"], b["K"], b["l"], sc)
            P = acc["phi"]
            P.setdefault("cf_rebased", []).append((u_of(m, b["Dinv"], Ur, Kr, lr) - ua).norm().item())
            P.setdefault("cf_Dheld", []).append((u_of(m, a["Dinv"], b["U"], b["K"], b["l"]) - ua).norm().item())
            P.setdefault("cf_Donly", []).append((u_of(m, b["Dinv"], a["U"], a["K"], a["l"]) - ua).norm().item())
            # the rebase's own rotation of U (how far re-expression alone would move the basis)
            sv = torch.linalg.svdvals(Ur.T @ b["U"]).clamp(max=1.0)
            P.setdefault("rebase_sin", []).append((1 - sv.square()).sum().sqrt().item())
        prev = cur
    out = {}
    for rn in ("phi", "cand"):
        A = acc[rn]
        o = {k: sum(v) / len(v) for k, v in A.items()}
        o["corr_sin_dlogD"] = pearson(A["sin"], A["dlogD"])
        o["corr_sin_dlogD_detr"] = pearson(detrend(A["sin"]), detrend(A["dlogD"]))   # linear trend in t removed
        sp = torch.tensor(spec[rn])
        o["K_over_l_max"], o["K_over_l_min"], o["bot10_adj_ratio_med"], o["n_floor"] = sp.mean(0).tolist()
        o["n_pairs"] = len(A["tot"])
        out[rn] = o
    out["seconds"] = time.time() - t0
    res[tag] = out
    print(tag, f"{out['seconds']:.0f}s", json.dumps({rn: {k: round(v, 5) for k, v in out[rn].items()} for rn in ("phi", "cand")}), flush=True)
json.dump(res, open(outp, "w"), indent=1)
