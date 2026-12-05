"""Population fixed points of the two d-side rules for a given second moment T, against the tracker's state.
  full-Φ: D_j = T_jj / N_jj,  N = PPCA_k(C(D)) (top-k eigenpairs K, ℓ = mean of the rest, clip K >= ℓ),
          C(D) = D^-1/2 T D^-1/2; iterated (one orthogonal-iteration step + Rayleigh-Ritz per iteration, warm-started
          from the tracker's (D, U)); gauge fixed each iteration by mean log D = mean log T_jj; δ guard D >= 1e-8 max D.
  cand:   D = diag T, N = PPCA_k(corr T) (eigh for d <= 2048, else orthogonal iteration from the tracker's U).
Statistics per (rule, source in {fp, tracker}): K/ℓ max and min, ψ_j = ℓ / N_jj (uniqueness share of coordinate j's
model variance; Heywood -> 0): min and count below 1e-3, δ-guard hits; overlap with the tracker: mean cos² of the
top-k subspaces in physical coordinates (orth(D^1/2 U)) and in whitened coordinates; Φ: corr of centred log D.
modes:  dump <dump dir> <steps comma> <out json> [tag ...]      (precond_noise dumps: T_step{s}.pt, step{s}_<tag>.pt)
        ckpt <ckpt dir> <T_share dirs comma> <out json> [stem ...]  (t_vs_gn step-400 checkpoint, T_emp of the shares)"""
import glob, json, os, re, sys, time
import torch

DEV = os.environ.get("FA_DEV", "cpu")
DT = torch.float32 if DEV == "cuda" else torch.float64      # GPU: fp32 throughout (A6000 fp64 is slow)
torch.set_default_dtype(DT)
DELTA = 1e-8
ORDER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def ndiag(U, K, l):
    U2 = U.square()
    return l * (1 - U2.sum(1)).clamp_min(0) + (U2 * K).sum(1)


def clip(K, l, d):                     # `_oi_clip`, one member
    k = K.numel()
    c = K.sort().values
    cs = torch.cat([K.new_zeros(1), c.cumsum(0)])
    lev = ((d - k) * l + cs) / (d - k + torch.arange(k + 1, dtype=K.dtype, device=K.device))
    nxt = torch.cat([c, c.new_full((1,), float("inf"))])
    m = int((nxt >= lev).double().argmax())
    ls = l if m == 0 else lev[m]
    return torch.maximum(K, torch.as_tensor(ls)), torch.as_tensor(ls)


def ritz(C, U):
    CU = C @ U
    ev, V = torch.linalg.eigh(0.5 * ((U.T @ CU) + (U.T @ CU).T))
    ev, V = ev.flip(0), V.flip(1)
    return U @ V, ev, CU @ V


def ppca_exact(C, k):
    ev, V = torch.linalg.eigh(C)
    ev, V = ev.flip(0), V.flip(1)
    return V[:, :k].contiguous(), ev[:k].clone(), ev[k:].mean()


def ppca_iter(C, U, iters, tol=1e-7):
    d, k = U.shape
    trC = C.diagonal().double().sum()
    for it in range(iters):
        U, K, CU = ritz32(C, U)
        res = ((CU - U * K).norm() / CU.norm()).item()
        if res < tol:
            break
        U = torch.linalg.qr(CU)[0]
    l = (trC - K.sum()) / (d - k)
    return U, K, l, res, it + 1


F32 = os.environ.get("FA_F32", "0") == "1"


def Cof(T, D, b):
    w = D.rsqrt()
    C = (1 - b) * (w[:, None] * T * w[None, :])
    if b > 0:
        C.diagonal().add_(b)
    return C.float() if F32 else C


def ritz32(C, U):
    if C.dtype != U.dtype:          # CPU FA_F32: fp32 matmul, fp64 Ritz
        U32 = U.float()
        CU = (C @ U32).double()
        H = U.T @ CU
        ev, V = torch.linalg.eigh(0.5 * (H + H.T))
        ev, V = ev.flip(0), V.flip(1)
        return U @ V, ev, CU @ V
    return ritz(C, U)


def fa_fixed(T, D0, U0, iters, tol, b=0.0):
    d, k = U0.shape
    dT = T.diagonal().clone()
    D, U = D0.clone(), U0.clone()
    hist = []
    for it in range(iters):
        C = Cof(T, D, b)
        U, K, CU = ritz32(C, U)
        l = (C.diagonal().double().sum() - K.sum()) / (d - k)
        K, l = clip(K, l, d)
        Dn = (1 - b) * dT / (ndiag(U, K, l) - b).clamp_min(1e-30)
        Dn = Dn * torch.exp(dT.log().mean() - Dn.log().mean())          # gauge
        guard = Dn < DELTA * Dn.max()
        Dn = torch.maximum(Dn, DELTA * Dn.max())
        x = Dn.log() - D.log()
        step = (x - x.mean()).square().mean().sqrt().item()
        sres = ((CU - U * K).norm() / CU.norm()).item()
        D = Dn
        U = torch.linalg.qr(CU)[0]
        hist.append(step)
        if step < tol and sres < 1e-6:
            break
    C = Cof(T, D, b)
    U, K, CU = ritz32(C, U)
    l = (C.diagonal().double().sum() - K.sum()) / (d - k)
    K, l = clip(K, l, d)
    sres = ((CU - U * K).norm() / CU.norm()).item()
    fa_res = (D * (ndiag(U, K, l) - b) / ((1 - b) * dT)).log().abs().max().item()   # max_j |log(model diag / data diag)|
    return D, U, K, l, {"iters": it + 1, "last_dlogD_rms": hist[-1], "dlogD_rms_hist": hist[::max(1, len(hist) // 20)],
                        "fa_residual_maxlog": fa_res, "ritz_residual": sres, "n_guard": int(guard.sum())}


def stats(D, U, K, l):
    psi = l / ndiag(U, K, l)
    r = K / l
    return {"K_over_l_max": r.max().item(), "K_over_l_min": r.min().item(), "psi_min": psi.min().item(),
            "n_psi_lt_1e-3": int((psi < 1e-3).sum()), "n_guard": int((D < DELTA * 1.0001 * D.max()).sum())}


def overlap(D1, U1, D2, U2):
    k = U1.shape[1]
    P1 = torch.linalg.qr(D1.sqrt()[:, None] * U1)[0]
    P2 = torch.linalg.qr(D2.sqrt()[:, None] * U2)[0]
    return {"cos2_phys": ((P1.T @ P2).square().sum() / k).item(), "cos2_whitened": ((U1.T @ U2).square().sum() / k).item()}


def corr_logD(D1, D2):
    a, b = D1.log(), D2.log()
    a, b = a - a.mean(), b - b.mean()
    return ((a * b).sum() / (a.norm() * b.norm())).item()


def one(T, tr, k_iters, b=0.0):
    """tr: {"phi": (D, U, K, l), "cand": (D, U, K, l) or None}."""
    d = T.shape[0]
    out = {"d": d}
    t0 = time.time()
    Dp, Up, Kp, lp = tr["phi"]
    D, U, K, l, info = fa_fixed(T, Dp, Up, k_iters, 1e-7, b)
    out["prior_weight"] = b
    out["phi"] = {"fp": stats(D, U, K, l), "tracker": stats(Dp, Up, Kp, lp), "fp_info": info,
                  "overlap_fp_tracker": overlap(D, U, Dp, Up), "corr_logD_fp_tracker": corr_logD(D, Dp)}
    phi_fp = (D, U, K, l)
    out["phi"]["seconds"] = time.time() - t0
    # cand fixed point
    t0 = time.time()
    dT = T.diagonal().clone()
    w = dT.rsqrt()
    C = w[:, None] * T * w[None, :]
    if b > 0:       # the cand tracker's target with its prior N0 = I at weight b (whitening by debiased q ≈ diag T)
        C = (1 - b) * C
        C.diagonal().add_(b)
    k = Up.shape[1]
    if d <= 2048:
        Uc, Kc, lc = ppca_exact(C, k); cinfo = {"method": "eigh"}
    else:
        U0 = tr["cand"][1] if tr["cand"] is not None else Up
        Uc, Kc, lc, res, it = ppca_iter(C.float() if F32 else C, torch.linalg.qr(U0)[0], 400)
        cinfo = {"method": "orth_iter", "ritz_residual": res, "iters": it}
    Kc, lc = clip(Kc, lc, d)
    out["cand"] = {"fp": stats(dT, Uc, Kc, lc), "fp_info": cinfo}
    if tr["cand"] is not None:
        Dc_t, Uc_t, Kc_t, lc_t = tr["cand"]
        out["cand"]["tracker"] = stats(Dc_t, Uc_t, Kc_t, lc_t)
        out["cand"]["overlap_fp_tracker"] = overlap(dT, Uc, Dc_t, Uc_t)
    out["fp_phi_vs_fp_cand"] = overlap(phi_fp[0], phi_fp[1], dT, Uc)
    out["cand"]["seconds"] = time.time() - t0
    return out


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    mode = sys.argv[1]
    res = {}
    if mode == "dump":
        dd, steps, outp = sys.argv[2], [int(s) for s in sys.argv[3].split(",")], sys.argv[4]
        tags = sys.argv[5:]
        for s in steps:
            Ts = torch.load(os.path.join(dd, f"T_step{s}.pt"))
            for tag in (tags or sorted(Ts)):
                rec = torch.load(os.path.join(dd, f"step{s}_{tag}.pt"))
                tr = {}
                for rn, key in (("phi", "sh"), ("cand", "main")):
                    R = rec[key]
                    tr[rn] = (R["Dinv"].to(DEV, DT) ** -2, R["U"].to(DEV, DT), R["K"].to(DEV, DT), R["l"].to(DEV, DT))
                b = 0.99 ** s if os.environ.get("FA_PRIOR", "0") == "1" else 0.0
                o = one(Ts[tag].to(DEV, DT), tr, int(os.environ.get("FA_ITERS", "3000")), b)
                res[f"{tag}@{s}" + ("_prior" if b > 0 else "")] = o
                print(tag, s, json.dumps({rn: {"fp": o[rn]["fp"], "tr": o[rn].get("tracker")} for rn in ("phi", "cand")}),
                      json.dumps(o["phi"]["fp_info"])[:300], f"{o['phi']['seconds']:.0f}s", flush=True)
                json.dump(res, open(outp, "w"), indent=1)
    else:
        from lora_playground.checkpoint import read_checkpoint
        ck, tdirs, outp = sys.argv[2], sys.argv[3].split(","), sys.argv[4]
        stems = sys.argv[5:] or sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(tdirs[0], "L*.pt")))
        pstate = read_checkpoint(ck)["payload"]["pair_state"]
        for stem in stems:
            parts = [torch.load(os.path.join(td, stem + ".pt"), weights_only=False) for td in tdirs]
            n = sum(sum(q["n_half"]) for q in parts)
            T = sum(q["emp_h0"].to(DEV, DT) * q["n_half"][0] + q["emp_h1"].to(DEV, DT) * q["n_half"][1] for q in parts) / n
            name, side = parts[0]["name"], parts[0]["side"]
            del parts
            L = int(re.search(r"layers\.(\d+)", name).group(1)); st = pstate[7 * L + ORDER.index(name.split(".")[-1])]
            tr = {"phi": (st[f"lroiD_{side}"].to(DEV, DT), st[f"lroiU_{side}"].to(DEV, DT), st[f"lroiK_{side}"].to(DEV, DT),
                          st[f"lroil_{side}"].to(DEV, DT)), "cand": None}
            o = one(T, tr, int(os.environ.get("FA_ITERS", "3000")))
            o["n_batches"] = n
            res[stem] = o
            print(stem, json.dumps({rn: {"fp": o[rn]["fp"], "tr": o[rn].get("tracker")} for rn in ("phi", "cand")}),
                  json.dumps(o["phi"]["fp_info"])[:300], f"{o['phi']['seconds']:.0f}s", flush=True)
            json.dump(res, open(outp, "w"), indent=1)


if __name__ == "__main__":
    main()
