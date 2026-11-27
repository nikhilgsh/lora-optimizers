"""What is left after exact top-k on the dense d-side reference, on captured early-training rows (one side).

Same inputs and replay as scripts/diag/dmm_replay.py (dense EMA Td, the dense reference C of `_dense_refresh` in the
coordinates of polon's damped diagonal, a plain polon sketch refreshed on the production schedule). All scores are
J_T,w (metric_oracle.surrogate_jt) of a candidate metric Q̂ against C, both in the whitened coordinates:
J = 1 - tr(X) / sqrt(d tr(X²)), X = Q̂^-1 C.  For a metric "exact core on span(W), level z off it",
Q̂^-1 = w P⊥ + W N Wᵀ (W orthonormal, N = core^-1, w = 1/z), the J-optimal (N, w) is closed form (`best_core`):
  G = WᵀCW, E = WᵀC P⊥ C W, a = tr(P⊥C), b = tr((P⊥C)²),
  w = (a - tr(G^-1 E)) / (b - tr(G^-1 E G^-1 E)),  N = G^-1 - w G^-1 E G^-1
(for W = eigenvectors of C: N = Λ^-1, w = S1/S2, J = L = 1 - sqrt((k + S1²/S2) / d)). If N is not positive definite it
is clamped and w refitted (flag "clamped").

At each of --steps (eigendecomposition of C; fp64 for d <= 2048, fp32 above):
  rank     L_k (optimal level) and J1_k (level 1) of exact top-k, k in --ks; best eigen-subset at k = 256 (m smallest and
           k - m largest eigen-directions corrected, level optimal, m scanned); leftover after top-256: participation
           S1²/S2 / (d - k), eigenvalue quantiles (in units of the leftover mean), z = S2/S1.
  time     n = 1, 2, 4, 8 most recent sketch updates: share of the leftover's tr(H) and of its tr(H²) removed when those
           rows are taken out of the EMA (H = P C P off exact top-256), and J of the best core + level on
           span[exact top-256, those n r rows] and span[polon's U, those rows] (an upper bound for "rank-k history model
           + exact recent rows"), beside exact top-(256 + n r) at the same rank.
  space    share of the leftover's off-diagonal energy inside a band |i - j| <= B and inside diagonal blocks of size B
           (with the share of entries, i.e. the value for an unstructured H), and J of exact top-256 + the block
           diagonal of H (B = 64, 512).
  persist  (--prev steps earlier) overlap of the eigen-subspaces ranks 1-256, 257-512, 257-1024 between the two
           steps (the earlier one re-based to the later coordinates), and J of the best core + level on
           span[exact top-256 now, ranks 257..256+m of the EARLIER step] for m = 256, 768, 1792, beside fresh exact
           top-(256 + m).
At each refresh from --retro_from on, and at --steps (deployment interval: fitted at the previous refresh n, scored
on C now):
  retro    (last column: the dense reference C_n itself, frozen at the fit step and re-based, scored on C now: what
           the dense arm deploys at the end of its interval)
           polon as deployed (U_n, K_n) | best core + level on U_n | on U_{n-1} (the basis the probe carried at fit n,
           re-based) | exact top-256 of C_n with best core + level | exact top-256 of C now at level z (= L) | best
           eigen-subset now.

    python scripts/diag/dmm_leftover.py --side 3.up_proj.B --out <json>
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dmm_replay import ROWS, Sim, dense_c, due, lowrank_j, parse  # noqa: E402
from lora_playground.warm_sketch import probe_columns  # noqa: E402


def eig_desc(C):
    dt = torch.float64 if C.shape[0] <= 2048 else torch.float32
    lam, V = torch.linalg.eigh(C.to(dt))
    return lam.flip(0).float(), V.flip(1).float()


def L_of(S1, S2, k, d):
    return 1 - math.sqrt((k + (S1 * S1 / S2).item()) / d)


def best_core(C, trC2, W):
    """J of the J-optimal (core, level) on span(W) (see the module docstring). Returns (J, z, clamped)."""
    d = C.shape[0]
    CW = C @ W
    G = W.T @ CW
    G = 0.5 * (G + G.T)
    a = d - G.diagonal().sum()
    b = trC2 - 2.0 * CW.square().sum() + G.square().sum()
    E = CW.T @ CW - G @ G
    Gi = torch.linalg.inv(G.double())
    GE = Gi @ E.double()
    w = (a.double() - GE.diagonal().sum()) / (b.double() - (GE * GE.T).sum())
    N = Gi - w * GE @ Gi
    N = 0.5 * (N + N.T)
    ev, Q = torch.linalg.eigh(N)
    clamped = bool(ev[0] <= 0) or bool(w <= 0)
    Gd, Ed = G.double(), E.double()
    if clamped:      # clamp the core's inverse, then the level given it (one pass; not the constrained optimum)
        N = (Q * ev.clamp_min(ev[-1] * 1e-8)) @ Q.T
        c1, c2, NG = (N * Gd).sum(), (N * Ed).sum(), N @ Gd
        c3 = (NG * NG.T).sum()
        w = ((a * c3 - c1 * c2) / (b * c1 - a * c2)).clamp_min(1e-12)
    NG = N @ Gd
    f = w * a + NG.diagonal().sum()
    q = w * w * b + 2.0 * w * (N * Ed).sum() + (NG * NG.T).sum()
    return (1.0 - f / (d * q).sqrt()).item(), (1.0 / w).item(), clamped


def jt_dense(Qh, C):
    X = torch.linalg.solve(Qh, C)
    return (1.0 - X.diagonal().sum() / (C.shape[0] * (X * X.T).sum()).sqrt()).item()


def orth(X):
    return torch.linalg.qr(X).Q


def best_subset(lam, k, d, grid=16):
    best = (2.0, 0)
    c1 = torch.cat([lam.new_zeros(1), lam.double().cumsum(0)])
    c2 = torch.cat([lam.new_zeros(1), lam.double().square().cumsum(0)])
    for m in range(0, k + 1, grid):
        lo, hi = k - m, d - m                     # leftover = sorted positions lo .. hi-1
        S1, S2 = c1[hi] - c1[lo], c2[hi] - c2[lo]
        J = 1 - math.sqrt((k + (S1 * S1 / S2).item()) / d)
        if J < best[0]:
            best = (J, m)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--steps", default="16,64,200,300")
    ap.add_argument("--prev", type=int, default=100, help="persistence lag in steps")
    ap.add_argument("--ks", default="64,128,256,512,1024,2048")
    ap.add_argument("--retro_from", type=int, default=64)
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
    cb, stride, every, warm = f["curvature_beta"], f["sketch_stride"], f["refresh_every"], f["refresh_warmup"]
    delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
    p, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** stride
    steps = sorted(int(x) for x in a.steps.split(","))
    aux = {s - a.prev for s in steps if s - a.prev >= 16}
    ks = [x for x in (int(y) for y in a.ks.split(",")) if x <= d // 2]
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    sim = Sim(parse("rule=none"), d, k, p, torch.Generator(device=dev).manual_seed(a.seed + 1), dev, U0,
              probe_columns(d, p, gen, "rademacher", torch.float32, dev))
    Td = torch.zeros(d, d, device=dev)
    W0 = torch.zeros(1, 1, device=dev)
    seen = False
    out = dict(side=a.side, d=d, k=k, steps=steps, rank=[], time=[], space=[], persist=[], retro=[])
    fit = None            # previous refresh: step, polon U, K, Dw; the probe's U re-based; exact top-k of C, its D
    keepV = {}            # step -> (V[:, :kmax], D) for the persistence block
    kmax = min(2048, d // 2)

    def dvec():
        dg = Td.diagonal()
        return dg / dg.amax() + delta

    for t in range(1, n + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        raw = raws[t - 1]
        if t % stride == 0:
            Td.mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
            sim.observe(Z, b)
            seen = True
        is_due = due(t, every, warm) and seen
        want = t in steps
        if not (is_due or want or t in aux):
            continue
        need_eig = want or t in aux or (is_due and t >= a.retro_from) or (is_due and due_next_needed(t, a.retro_from))
        C = dense_c(Td, delta)
        trC2 = C.square().sum()
        Dn = dvec().clone()
        lam = V = None
        if need_eig:
            lam, V = eig_desc(C)
        # ── retro: the metric fitted at the previous refresh, scored now ────────────────────────────────
        if fit is not None and fit.get("V") is not None and (want or (is_due and t >= a.retro_from)):
            lb = lam[k:].double()
            Ve = orth((fit["D"] / Dn).sqrt().unsqueeze(1) * fit["V"])
            row = dict(step=t, fit=fit["step"], refresh=bool(is_due),
                       deployed=lowrank_j(C, trC2, fit["U"], fit["K"]),
                       core_Un=best_core(C, trC2, fit["U"])[0],
                       core_Uprev=best_core(C, trC2, fit["Up"])[0] if fit["Up"] is not None else None,
                       exact_n_asis=lowrank_j(C, trC2, Ve, fit["lam"]),
                       exact_n_core=best_core(C, trC2, Ve)[0],
                       exact_now_L=L_of(lb.sum(), lb.square().sum(), k, d),
                       dense_stale=jt_dense(fit["C"] * (fit["D"] / Dn).sqrt().unsqueeze(1)
                                            * (fit["D"] / Dn).sqrt().unsqueeze(0), C),
                       subset_now=best_subset(lam, k, d)[0])
            out["retro"].append(row)
        if is_due:
            U_old, Dw_old, had = sim.U, sim.Dw, sim.nref > 0
            sim.refresh(raw, t, W0, 1.0, False)
            Up = orth((Dw_old / sim.Dw).sqrt().unsqueeze(1) * U_old) if had else None
            fit = dict(step=t, U=sim.U.clone(), K=sim.K.clone(), Up=Up, V=None if V is None else V[:, :k].clone(),
                       lam=None if lam is None else lam[:k].clone(), D=Dn, C=None if V is None else C.clone())
        if t in aux or want:
            keepV[t] = (V[:, :kmax].clone(), Dn)
        if not want:
            del C, V
            continue
        # ── rank ──────────────────────────────────────────────────────────────────────────────────────────
        l64 = lam.double()
        rk = dict(step=t, J_diag=(1.0 - (d / trC2).sqrt()).item(), J_P=lowrank_j(C, trC2, sim.U, sim.K), ks=ks, L=[],
                  J1=[])
        for kk in ks:
            lb = l64[kk:]
            S1, S2 = lb.sum(), lb.square().sum()
            rk["L"].append(L_of(S1, S2, kk, d))
            rk["J1"].append(1 - ((kk + S1) / math.sqrt(d * (kk + S2))).item())
        rk["subset_J"], rk["subset_m"] = best_subset(lam, k, d)
        lb = l64[k:]
        S1, S2 = lb.sum(), lb.square().sum()
        mean = S1 / (d - k)
        qs = torch.tensor([0.0, 0.1, 0.5, 0.9, 0.99, 1.0], dtype=torch.float64, device=dev)
        rk.update(part=(S1 * S1 / S2 / (d - k)).item(), z=(S2 / S1).item(), left_mean=mean.item(),
                  left_q=(torch.quantile(lb, qs) / mean).tolist(), lam_k=l64[k - 1].item(), lam_1=l64[0].item(),
                  top_share_trace=(l64[:k].sum() / l64.sum()).item())
        out["rank"].append(rk)
        # ── time ──────────────────────────────────────────────────────────────────────────────────────────
        Vk = V[:, :k]
        isq, tau = Dn.rsqrt(), Td.diagonal().amax()
        H = C - (Vk * lam[:k]) @ Vk.T
        trH, trH2 = lb.sum().item(), lb.square().sum().item()
        tm = dict(step=t, n=[], share_tr=[], share_S2=[], J_exact_span=[], J_polon_span=[], L_same_rank=[],
                  weight=[])
        upd = [s for s in range(t - (t % stride), 0, -stride)]         # sketch-update steps, newest first
        for nn in (1, 2, 4, 8):
            if nn > len(upd) or k + nn * r > d // 2:
                break
            Zs = torch.cat([rows[s - 1].float() / math.sqrt(r) * math.sqrt((1.0 - b) * b ** j / tau.item())
                            for j, s in enumerate(upd[:nn])]) * isq                         # (n r, d): ZsᵀZs = C_rec
            Y = Zs - (Zs @ Vk) @ Vk.T                                                       # rows off the top-k
            HY = Y @ H
            g2 = Y @ Y.T
            tm["n"].append(nn)
            tm["weight"].append(1.0 - b ** nn)
            tm["share_tr"].append(Y.square().sum().item() / trH)
            tm["share_S2"].append(((2.0 * (HY * Y).sum() - g2.square().sum()) / trH2).item())
            tm["J_exact_span"].append(best_core(C, trC2, orth(torch.cat([Vk, Zs.T], 1)))[0])
            tm["J_polon_span"].append(best_core(C, trC2, orth(torch.cat([sim.U, Zs.T], 1)))[0])
            lr_ = l64[k + nn * r:]
            tm["L_same_rank"].append(L_of(lr_.sum(), lr_.square().sum(), k + nn * r, d))
            del Zs, Y, HY, g2
        out["time"].append(tm)
        # ── space ─────────────────────────────────────────────────────────────────────────────────────────
        H2 = H.square()
        off = H2.sum() - H2.diagonal().sum()
        idx = torch.arange(d, device=dev)
        sp = dict(step=t, B=[], band=[], band_area=[], block=[], block_area=[], J_block={},
                  diag_share=(H2.diagonal().sum() / H2.sum()).item())
        dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs()
        for B in (16, 64, 256, 1024):
            if B >= d // 2:
                break
            mb = (dist <= B) & (dist > 0)
            mk = (idx.unsqueeze(1) // B == idx.unsqueeze(0) // B) & (dist > 0)
            sp["B"].append(B)
            sp["band"].append(((H2 * mb).sum() / off).item())
            sp["band_area"].append(mb.float().mean().item() * d / (d - 1))
            sp["block"].append(((H2 * mk).sum() / off).item())
            sp["block_area"].append(mk.float().mean().item() * d / (d - 1))
            del mb, mk
        del dist, H2
        for B in (64, 512):
            if B >= d // 2:
                break
            mk = idx.unsqueeze(1) // B == idx.unsqueeze(0) // B
            sp["J_block"][B] = jt_dense((Vk * lam[:k]) @ Vk.T + H * mk, C)
            del mk
        out["space"].append(sp)
        del H
        # ── persist ───────────────────────────────────────────────────────────────────────────────────────
        if t - a.prev in keepV:
            Vp, Dp = keepV[t - a.prev]
            Vp = (Dp / Dn).sqrt().unsqueeze(1) * Vp
            ov = lambda A, Bm: ((orth(A).T @ Bm).square().sum() / Bm.shape[1]).item()
            ps = dict(step=t, prev=t - a.prev, ov_top=ov(Vp[:, :k], V[:, :k]),
                      ov_next=ov(Vp[:, k:2 * k], V[:, k:2 * k]) if 2 * k <= kmax else None,
                      ov_next_in_big=ov(Vp[:, :kmax], V[:, k:2 * k]) if 2 * k <= kmax else None,
                      ov_wide=ov(Vp[:, k:4 * k], V[:, k:4 * k]) if 4 * k <= kmax else None, m=[], J_stale=[],
                      L_fresh=[], J_all_stale=[])
            for m in (256, 768, 1792):
                if k + m > kmax:
                    break
                ps["m"].append(m)
                ps["J_stale"].append(best_core(C, trC2, orth(torch.cat([Vk, Vp[:, k:k + m]], 1)))[0])
                ps["J_all_stale"].append(best_core(C, trC2, orth(Vp[:, :k + m]))[0])
                lr_ = l64[k + m:]
                ps["L_fresh"].append(L_of(lr_.sum(), lr_.square().sum(), k + m, d))
            out["persist"].append(ps)
        del C, V
    out["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    F = lambda v: "    -" if v is None else f"{v:5.3f}"
    print(f"## {a.side} d={d} k={k}")
    print("rank: step | J_diag J_P | L_k (level z) for k=" + ",".join(map(str, ks)) + " | J1_k (level 1) | best subset J (m from bottom) | leftover: part z q0/q10/q50/q90/q99/max (x mean)")
    for x in out["rank"]:
        print(f"  {x['step']:4d} | {F(x['J_diag'])} {F(x['J_P'])} | " + " ".join(F(v) for v in x["L"]) + " | "
              + " ".join(F(v) for v in x["J1"]) + f" | {F(x['subset_J'])} ({x['subset_m']}) | {x['part']:.3f} {x['z']:.2f} "
              + "/".join(f"{v:.2f}" for v in x["left_q"]))
    print("time: step | n: EMA weight, share of leftover tr(H), of tr(H²), J best core on span[top-256, rows], on span[polon U, rows], L exact top-(256+nr)")
    for x in out["time"]:
        print(f"  {x['step']:4d} | " + "  ".join(f"n={nn}: {wt:.3f} {a_:.3f} {b_:.3f} {F(c)} {F(e)} {F(g)}" for nn, wt, a_, b_, c, e, g in
                                                  zip(x["n"], x["weight"], x["share_tr"], x["share_S2"], x["J_exact_span"], x["J_polon_span"], x["L_same_rank"])))
    print("space: step | diag share of ‖H‖² | B: band share (area), block share (area) of off-diagonal energy | J top-256 + block-diag(H)")
    for x in out["space"]:
        print(f"  {x['step']:4d} | {x['diag_share']:.3f} | " + "  ".join(f"B={B}: {u:.3f} ({ua:.3f}) {v:.3f} ({va:.3f})" for B, u, ua, v, va in
                                                                         zip(x["B"], x["band"], x["band_area"], x["block"], x["block_area"]))
              + " | " + " ".join(f"B={B}: {F(v)}" for B, v in x["J_block"].items()))
    print("persist: step vs prev | overlap ranks 1-256, 257-512, 257-512 inside prev top-2048, 257-1024 | m: J span[top-256 now, prev ranks 257..256+m], J prev top-(256+m) alone, L fresh top-(256+m)")
    for x in out["persist"]:
        print(f"  {x['step']:4d} vs {x['prev']:4d} | {F(x['ov_top'])} {F(x['ov_next'])} {F(x['ov_next_in_big'])} {F(x['ov_wide'])} | "
              + "  ".join(f"m={m}: {F(u)} {F(w_)} {F(v)}" for m, u, w_, v in zip(x["m"], x["J_stale"], x["J_all_stale"], x["L_fresh"])))
    print("retro: step (fit) | polon deployed | best core on U_n | on U_{n-1} | exact top-k of fit step as-is, best core | exact top-k now (L) | best subset now | the DENSE reference of the fit step, as the dense arm deploys it")
    for x in out["retro"]:
        print(f"  {x['step']:4d}{' ' if x['refresh'] else '*'}({x['fit']:3d}) | {F(x['deployed'])} | {F(x['core_Un'])} | {F(x['core_Uprev'])} | "
              f"{F(x['exact_n_asis'])} {F(x['exact_n_core'])} | {F(x['exact_now_L'])} | {F(x['subset_now'])} | {F(x['dense_stale'])}")
    print(f"DMM_LEFTOVER_OK {a.side} wall {out['wall_s']:.0f}s", flush=True)


def due_next_needed(t, retro_from):
    """A refresh whose fit is scored at the next refresh >= retro_from needs its own eigendecomposition."""
    return t * 2 >= retro_from


if __name__ == "__main__":
    main()
