"""2 x 3 grid of d-side metrics on the precond_noise dumps (analyze.py's dYv and dcos, same momenta m_t).
Every cell is Y = Dinv_eff X X Dinv_eff with X = I + U (kp - 1) Uᵀ (∝ N^-1/2 of the cell's tracker):
  diagonal  m = D_Φ ∘ diag N_Φ (Φ's raw EMA, reconstructed: the D-step sets D = m / diag N; oim is not dumped)
            q = Dinv_main^-2 (polon's diagonal as cand applies it)
  corr part Ñ_Φ / Ñ_cand: N normalized to unit diagonal, so Ñ^-1 = Λ^1/2 N^-1 Λ^1/2, Λ = diag N
            N_cand: unnormalized
  => Dinv_eff = diag^-1/2 · Λ^1/2 (normalized) or diag^-1/2 (unnormalized).
Polar of z (r x d) as (z zᵀ)^-1/2 z (r x r eigh, float64), = U Vᵀ of the SVD for full row rank z.
usage: python hybrid_grid.py <dump dir> <out json> [tag ...]"""
import glob, json, os, re, sys, time
import torch

torch.set_default_dtype(torch.float64)
dd, outp = sys.argv[1], sys.argv[2]
files = glob.glob(os.path.join(dd, "step*_*.pt"))
tags = sys.argv[3:] or sorted({re.match(r"step\d+_(.*)\.pt", os.path.basename(f)).group(1) for f in files})


def ndiag(U, K, l):
    U2 = U.square()
    return l * (1 - U2.sum(1)).clamp_min(0) + (U2 * K).sum(1)


def S_apply(m, Dinv, U, kp):          # m S = (m Dinv) X
    z = m * Dinv
    return z + ((z @ U) * (kp - 1.0)) @ U.T


def St_apply(o, Dinv, U, kp):         # o Sᵀ = (o X) Dinv
    return (o + ((o @ U) * (kp - 1.0)) @ U.T) * Dinv


def polar(z):
    G = z @ z.T
    ev, V = torch.linalg.eigh(0.5 * (G + G.T))
    return (V * ev.clamp_min(ev.max() * 1e-12).rsqrt()) @ V.T @ z


def W_of(m, st):
    W = St_apply(polar(S_apply(m, *st)), *st)
    return W / W.norm()


def Yact(m, st):
    u = St_apply(S_apply(m, *st), *st)
    return u / u.norm()


def cells(rec):
    P, C = rec["sh"], rec["main"]
    tr = {}
    for nm, R in (("phi", P), ("cand", C)):
        U, K, l, kp, Dinv = (R[x].double() for x in ("U", "K", "l", "kp", "Dinv"))
        tr[nm] = (U, kp, ndiag(U, K, l), Dinv)
    m = tr["phi"][3] ** -2 * tr["phi"][2]          # m = D_Φ diag N_Φ
    q = tr["cand"][3] ** -2
    out = {}
    for dn, dg in (("m", m), ("q", q)):
        for cn, (t, norm) in (("Nt_phi", ("phi", True)), ("Nt_cand", ("cand", True)), ("N_cand", ("cand", False))):
            U, kp, Lam, _ = tr[t]
            Dinv = dg.rsqrt() * (Lam.sqrt() if norm else 1.0)
            out[f"{dn}|{cn}"] = (Dinv, U, kp)
    out["ref_phi"] = (tr["phi"][3], tr["phi"][0], tr["phi"][1])     # the dumped Φ metric as analyze.py reads it
    out["ref_cand"] = (tr["cand"][3], tr["cand"][0], tr["cand"][1])
    return out


res = {}
for tag in tags:
    t0 = time.time()
    steps = sorted(int(re.match(rf"step(\d+)_{re.escape(tag)}\.pt", os.path.basename(f)).group(1))
                   for f in files if f.endswith(f"_{tag}.pt"))
    prev, acc = None, {}
    for s in steps:
        rec = torch.load(os.path.join(dd, f"step{s}_{tag}.pt"))
        cur = (s, rec["m"].double(), cells(rec))
        if prev is not None and s == prev[0] + 1:
            m = prev[1]
            for name in cur[2]:
                st0, st1 = prev[2][name], cur[2][name]
                dY = (Yact(m, st1) - Yact(m, st0)).norm().item()
                W0, W1 = W_of(m, st0), W_of(m, st1)
                a = acc.setdefault(name, {"dYv": [], "dcos": []})
                a["dYv"].append(dY); a["dcos"].append(1.0 - (W0 * W1).sum().item())
        prev = cur
    out = {n: {k: sum(v) / len(v) for k, v in a.items()} for n, a in acc.items()}
    out["n_pairs"] = len(acc["ref_phi"]["dYv"])
    base = out["q|N_cand"]
    out["ratio_to_cand"] = {n: {k: out[n][k] / base[k] for k in ("dYv", "dcos")} for n in acc}
    out["seconds"] = time.time() - t0
    res[tag] = out
    print(tag, f"{out['seconds']:.1f}s", json.dumps({n: round(v["dYv"], 5) for n, v in out.items() if isinstance(v, dict) and "dYv" in v}), flush=True)
json.dump(res, open(outp, "w"), indent=1)
