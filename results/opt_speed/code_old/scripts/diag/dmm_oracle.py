"""Ceiling of any eigenvalue / weight correction on the SAMPLE basis, from five interleaved step streams.

Streams s = t mod 5 of the captured rows, each with its own dense EMA at decay β^5 per update (the production time
constant in steps). Stream 0 gives the basis (exact top-256 of its reference C0 in its damped diagonal D0, and polon's
sketch run on stream 0); streams 1, 2 fit the oracle weights; streams 3, 4 score them. Family, on a basis U:
  Q̂^-1 = w0 (I - U Uᵀ) + U N Uᵀ.   Against two independent references Ca, Cb (D0's coordinates):
  lin = w0 a + tr(N S̄),  quad = w0² b + 2 w0 tr(N E) + tr(N Sa N Sb),  J× = 1 - lin / sqrt(d quad),
  S = UᵀCU, S̄ = (Sa + Sb) / 2, a = tr C̄ - tr S̄, b = tr(P Ca P Cb), E = sym(UᵀCa P Cb U)   (all quadratic terms are
  cross products of the two streams: no 1/n noise term).
Oracles (J×-optimal on the fit streams, closed form / linear solves):
  level   N = diag(1 / λ_i) (the sample eigenvalues, as polon uses them), w0 free
  diag    N = diag(n), w0:  (Sa∘Sb) n + w0 e = s,  eᵀn + w0 b = a        (s = diag S̄, e = diag E)
  core    N full, w0:  ½ (Sa N Sb + Sb N Sa) + w0 E = S̄,  tr(N E) + w0 b = a   (two conjugate-gradient solves)
Reported: J× on the fit streams (1, 2) (fit and score share data: an upper bound) and on streams (3, 4) (honest),
beside the sample weights at level 1 and at the in-sample level z = S2/S1, and dense C0. A core that is not positive
definite is flagged (!): its J× is then not the score of a valid metric.
--curves_at: per direction i of the exact sample basis: λ_i, the population Rayleigh quotient s_i (mean of streams
1-4), λ_i / s_i, the oracle diagonal weight 1 / n_i, and the leakage e_i = u_iᵀCa P Cb u_i (cross form).
n_eff: with whitened stream EMAs W_s (common scale), noise = mean_s tr(W_s²) - mean_{s≠s'} tr(W_s W_s') and the
Wishart identity E tr(W²) - tr(T²) = (tr(T)² + tr(T²)) / n give n_eff = (tr(W̄)² + cross) / noise rows, beside the
nominal r (Σw)² / Σw²; per step, the stable rank (tr H)² / tr(H²) of H = Zw Zwᵀ (the effective independent rows of
one step) and the share of the EMA's trace carried by its 5 heaviest steps.

    python scripts/diag/dmm_oracle.py --side 3.up_proj.B --out <json>
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dmm_cross import dense_cross  # noqa: E402
from dmm_heldout import metric, whiten  # noqa: E402
from dmm_leftover import eig_desc  # noqa: E402
from dmm_replay import ROWS, Sim, due, parse  # noqa: E402
from lora_playground.warm_sketch import probe_columns  # noqa: E402

NS = 5


def sym(X):
    return 0.5 * (X + X.T)


def pair_stats(Ca, Cb, U):
    Ud = U.double()
    Xa, Xb = (Ca @ U).double(), (Cb @ U).double()
    Sa, Sb = sym(Ud.T @ Xa), sym(Ud.T @ Xb)
    Sm = 0.5 * (Sa + Sb)
    tr = 0.5 * (Ca.diagonal().sum() + Cb.diagonal().sum()).double()
    trab = (Ca.double() * Cb.double()).sum()
    XX = Xa.T @ Xb
    return dict(Sa=Sa, Sb=Sb, S=Sm, a=tr - Sm.diagonal().sum(), b=trab - 2.0 * XX.diagonal().sum() + (Sa * Sb).sum(),
                E=sym(XX) - sym(Sa @ Sb), d=Ca.shape[0])


def jx(st, N, w0):
    lin = w0 * st["a"] + (N * st["S"]).sum()
    quad = w0 * w0 * st["b"] + 2.0 * w0 * (N * st["E"]).sum() + ((N @ st["Sa"]) * (N @ st["Sb"]).T).sum()   # tr(N Sa N Sb)
    return (1.0 - lin / (st["d"] * quad.clamp_min(1e-300)).sqrt()).item()


def best_level(st, N):
    c1, c2 = (N * st["S"]).sum(), (N * st["E"]).sum()
    c3 = ((N @ st["Sa"]) * (N @ st["Sb"]).T).sum()
    w = ((st["a"] * c3 - c1 * c2) / (st["b"] * c1 - st["a"] * c2)).item()
    if not (w > 0 and math.isfinite(w)):
        w = min((jx(st, N, w_), w_) for w_ in (2.0 ** (j / 4.0) for j in range(-24, 25)))[1]
    return w


def fit_diag(st):
    k = st["S"].shape[0]
    A = torch.zeros(k + 1, k + 1, dtype=torch.float64, device=st["S"].device)
    A[:k, :k] = st["Sa"] * st["Sb"]
    A[:k, k] = A[k, :k] = st["E"].diagonal()
    A[k, k] = st["b"]
    rhs = torch.cat([st["S"].diagonal(), st["a"].reshape(1)])
    x = torch.linalg.solve(A, rhs)
    return x[:k], x[k].item()


def fit_core(st, iters=200):
    Sa, Sb, Si = st["Sa"], st["Sb"], torch.linalg.inv(st["S"])
    L = lambda N: 0.5 * (Sa @ N @ Sb + Sb @ N @ Sa)
    Pc = lambda R: Si @ R @ Si

    def cg(B):
        X = Pc(B)
        R = B - L(X)
        Zr = Pc(R)
        Pd = Zr.clone()
        rz = (R * Zr).sum()
        b0 = B.norm()
        for _ in range(iters):
            LP = L(Pd)
            al = rz / (Pd * LP).sum()
            X = X + al * Pd
            R = R - al * LP
            if R.norm() < 1e-9 * b0:
                break
            Zr = Pc(R)
            rz_new = (R * Zr).sum()
            Pd = Zr + (rz_new / rz) * Pd
            rz = rz_new
        return sym(X), (R.norm() / b0).item()

    N1, r1 = cg(st["S"])
    N2, r2 = cg(st["E"])
    w0 = ((st["a"] - (N1 * st["E"]).sum()) / (st["b"] - (N2 * st["E"]).sum())).item()
    return N1 - w0 * N2, w0, max(r1, r2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--steps", default="65,130,200,250")
    ap.add_argument("--curves_at", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws = f["rows"].to(dev), f["raw"].to(dev)
    n, r, d = rows.shape
    cb, every, warm = f["curvature_beta"], f["refresh_every"], f["refresh_warmup"]
    delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
    p, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** NS
    steps = sorted(int(x) for x in a.steps.split(","))
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    sim = Sim(parse("rule=none"), d, k, p, torch.Generator(device=dev).manual_seed(a.seed + 1), dev, U0,
              probe_columns(d, p, gen, "rademacher", torch.float32, dev))
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    seen, last_ref, upd0 = False, None, []
    out = dict(side=a.side, d=d, k=k, r=r, rows=[], curves=None)
    for t in range(1, n + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if s == 0:
            sim.observe(Z, b)
            seen = True
            upd0.append(t)
        if due(t, every, warm) and seen:
            sim.refresh(raws[t - 1], t, T[0], 1.0, False)
            last_ref = t
        if t not in steps:
            continue
        D0 = metric(T[0], delta).diagonal().clone()
        C = [whiten(metric(x, delta), D0) for x in T]
        lam, V = eig_desc(C[0])
        Vk, lk = V[:, :k].clone(), lam[:k].double()
        l64 = lam.double()
        zown = ((l64[k:] ** 2).sum() / l64[k:].sum()).item()
        del V
        row = dict(step=t, polon_fit_step=last_ref, own_z=zown)
        for name, U, kv in (("exact", Vk, lk), ("polon", sim.U, sim.K.double())):
            fit, sc = pair_stats(C[1], C[2], U), pair_stats(C[3], C[4], U)
            Ns = torch.diag(1.0 / kv)
            cands = {"sample_1": (Ns, 1.0, False), "sample_z": (Ns, 1.0 / zown, False),
                     "level": (Ns, best_level(fit, Ns), False)}
            nd, wd = fit_diag(fit)
            cands["diag"] = (torch.diag(nd), wd, bool(nd.min() <= 0) or wd <= 0)
            Nc, wc, res = fit_core(fit)
            cands["core"] = (Nc, wc, bool(torch.linalg.eigvalsh(Nc)[0] <= 0) or wc <= 0)
            row[name] = {c: dict(J_fit=jx(fit, N, w), J_score=jx(sc, N, w), z=1.0 / w if w != 0 else None, bad=bad)
                         for c, (N, w, bad) in cands.items()}
            row[name]["cg_res"] = res
            row[name]["pop_level"] = dict(fit=(fit["b"] / fit["a"]).item(), score=(sc["b"] / sc["a"]).item())
            if name == "exact" and t == a.curves_at:
                al = pair_stats(0.5 * (C[1] + C[3]), 0.5 * (C[2] + C[4]), U)       # all four held-out streams
                na, _ = fit_diag(al)
                idx = sorted(set([0, 1, 3, 7] + list(range(15, k, 16)) + [k - 1]))
                out["curves"] = dict(step=t, i=idx, lam=[kv[i].item() for i in idx],
                                     s=[al["S"][i, i].item() for i in idx],
                                     wopt=[(1.0 / na[i]).item() for i in idx],
                                     leak=[al["E"][i, i].item() for i in idx],
                                     level_in=zown, level_pop=(al["b"] / al["a"]).item(),
                                     s_offdiag_share=(1.0 - al["S"].diagonal().square().sum() / al["S"].square().sum()).item())
        row["dense"] = dict(J_fit=dense_cross(C[0], C[1], C[2]), J_score=dense_cross(C[0], C[3], C[4]))
        row["diag_only"] = dict(J_score=(1.0 - 0.5 * (C[3].diagonal().sum() + C[4].diagonal().sum()).double()
                                         / (d * (C[3].double() * C[4].double()).sum()).sqrt()).item())
        # n_eff: raw EMAs on a common scale, whitened by D0
        tau = T[0].diagonal().amax()
        Wm = [whiten(x / tau, D0) for x in T]
        self2 = sum(x.double().square().sum() for x in Wm) / NS
        cross = sum((Wm[i].double() * Wm[j].double()).sum() for i in range(NS) for j in range(i + 1, NS)) / (NS * (NS - 1) / 2)
        trm = sum(x.diagonal().sum().double() for x in Wm) / NS
        wts = [(1.0 - b) * b ** j for j in range(len(upd0))]                      # newest first
        nom = sum(wts) ** 2 / sum(w * w for w in wts)
        isq = D0.rsqrt()
        en, srank = [], []
        for w, s_ in zip(wts, reversed(upd0)):
            Zw = rows[s_ - 1].float() / math.sqrt(r) * isq
            H = Zw @ Zw.T
            en.append(w * H.diagonal().sum().item())
            srank.append((H.diagonal().sum() ** 2 / H.square().sum()).item())
        en_t = torch.tensor(en)
        top = torch.topk(en_t, min(5, len(en)))
        row["neff"] = dict(rows=((trm * trm + cross) / (self2 - cross)).item(), nominal_updates=nom, nominal_rows=nom * r,
                           noise_share_of_tr2=((self2 - cross) / self2).item(),
                           stable_rank_med=float(torch.tensor(srank).median()), stable_rank_min=min(srank),
                           top5_share=(top.values.sum() / en_t.sum()).item(),
                           top5_steps=[list(reversed(upd0))[i] for i in top.indices.tolist()])
        out["rows"].append(row)
        del C, Wm
    out["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    F = lambda v: "    -" if v is None else f"{v:5.3f}"
    print(f"## {a.side} d={d} k={k}   J× on fit streams (1,2) / on held-out streams (3,4); ! = not a positive definite metric")
    print("step basis | sample weights lvl 1 | sample weights own z | oracle level (z) | oracle diag weights + level (z) | oracle full core + level (z) | dense C0 | diag only")
    for x in out["rows"]:
        for name in ("exact", "polon"):
            h = x[name]
            cell = lambda c: f"{F(h[c]['J_fit'])}/{F(h[c]['J_score'])}{'!' if h[c]['bad'] else ''}"
            print(f"  {x['step']:4d} {name:>5}{'*' if name == 'polon' and x['polon_fit_step'] != x['step'] else ' '}| {cell('sample_1')} | {cell('sample_z')} | "
                  f"{cell('level')} ({h['level']['z']:.2f}) | {cell('diag')} ({h['diag']['z']:.2f}) | {cell('core')} ({h['core']['z']:.2f}) | "
                  f"{F(x['dense']['J_fit'])}/{F(x['dense']['J_score'])} | {F(x['diag_only']['J_score'])}   [pop level {h['pop_level']['fit']:.2f}/{h['pop_level']['score']:.2f}, in-sample z {x['own_z']:.2f}]")
        ne = x["neff"]
        print(f"        n_eff {ne['rows']:.0f} rows (nominal {ne['nominal_updates']:.1f} updates x {r} = {ne['nominal_rows']:.0f}); noise share of tr(W²) {ne['noise_share_of_tr2']:.3f}; "
              f"stable rank of one step: median {ne['stable_rank_med']:.1f}, min {ne['stable_rank_min']:.1f}; top-5 steps' share of the EMA trace {ne['top5_share']:.3f} {ne['top5_steps']}")
    c = out["curves"]
    if c:
        print(f"curves at step {c['step']} (exact sample basis): i | λ_i sample | s_i population | λ/s | oracle weight 1/n_i | leakage e_i")
        for j, i in enumerate(c["i"]):
            print(f"  {i:4d} | {c['lam'][j]:9.3f} | {c['s'][j]:9.3f} | {c['lam'][j] / c['s'][j]:6.2f} | {c['wopt'][j]:9.3f} | {c['leak'][j]:9.4f}")
        print(f"  complement level: in-sample S2/S1 {c['level_in']:.2f}, population (cross) {c['level_pop']:.2f}; off-diagonal share of ‖S‖² {c['s_offdiag_share']:.3f}")
    print(f"DMM_ORACLE_OK {a.side} wall {out['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
