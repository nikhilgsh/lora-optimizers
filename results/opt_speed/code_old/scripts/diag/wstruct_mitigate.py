"""Mitigations of the late-layer losses of the up_B weight-structured metric u_wB (wstruct_closure, commit 647fdc46),
each a uniform rule, every coefficient selected by J on fit-half data only, scored on the held-out undamped truth.

Symbols (layer L, step 1125 of mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128 task_1; see wstruct_closure):
  T_f = undamped up_B truth from depth blocks d0-d2 (fit half), T_h = from d3-d5 (held out);
  inner split of the fit half: T_a = d0-d1, T_b = d2.
  S = u_wB = picked(corr) of [picked(K ⊙ (μμᵀ + Diag r)) + rank-256 correction fit on damp(T_src, δc)];
  N = the checkpoint's applied Nystrom metric, picked (options of wstruct_closure: as_is / D / R_δ by J on T_src).
  Both are normalised to mean diag = d̄ = mean diag(T_src) before mixing, so ρ and s are in truth units.
  Mixed arm:  M(ρ, s) = (1−ρ) S + ρ N + s d̄ I        (ρ = 1, s = 0 is matched Nystrom; s d̄ = the absolute ridge c)
  Geometric:  G(ρ) = S^½ (S^-½ N S^-½)^ρ S^½.
  Gate statistics μ, r from 12 draws (rows 320000-321535, gather_p0) or 24 draws (+ rows 321536-323071, gather_p1).
  δc ∈ DCS: the damping of the truth the rank-256 correction is fit to (closure: fixed 1e-4).
SCORE J(M; T) = log det M + m log(tr(M⁻¹T)/m) (wstruct_closure.J, global scale optimised).
SELECTION  naive: argmin J on T_f of arms built from T_f (the correction is fit on T_f, so this favours S);
           honest: arms built from T_a, argmin J on T_b, the chosen coefficients re-applied to the arms built from T_f.
ΔJ = J(arm; T_h) − J(reference; T_h), nats (< 0 = arm better); ½ΔJ = KL nats.

Subcommands: score (GPU, one or more layers) -> results/wstruct_closure/mitigate_L{L}.json; table (CPU) ->
results/wstruct_closure/mitigate_summary.txt, mitigate_table.json.
"""
import argparse
import glob
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers

OUT = "results/wstruct_closure"
GD = "/mnt/ceph/users/nghosh/wstruct_closure"
DEPTH = "/mnt/ceph/users/nghosh/mlp_wide_structure/depth_d{}_step1125.pt"
RHOS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 1.0)
SS = (0.0, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 1e-2, 1e-1)
GEO_RHOS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
DCS = (1e-6, 1e-5, 1e-4, 1e-3)
DC0 = 1e-4
INF = float("inf")


def log(**k):
    print(json.dumps(k), flush=True)


def jmulti(M, Ts):
    """{name: J(M; T)} for every T, one Cholesky + inverse."""
    m = M.shape[0]
    try:
        Lc = torch.linalg.cholesky(0.5 * (M + M.T))
    except (torch.linalg.LinAlgError, RuntimeError):
        return {k: INF for k in Ts}
    ld = 2 * Lc.diagonal().log().sum()
    Mi = torch.cholesky_inverse(Lc)
    out = {}
    for k, T in Ts.items():
        v = (ld + m * torch.log((Mi * T).sum() / m)).item()
        out[k] = v if v == v else INF
    return out


def pick(M, Ts, key):
    """wstruct_closure option pick (as_is / D / R_δ) by J on Ts[key]; returns (name, matrix scaled to mean diag d̄)."""
    from wstruct_closure import options
    best = None
    for h, f in options(M, Ts[key].diagonal()).items():
        X = f()
        j = jmulti(X, {key: Ts[key]})[key]
        if best is None or j < best[0]:
            best = (j, h, X)
        else:
            del X
    _, h, X = best
    dbar = Ts[key].diagonal().mean()
    return h, X * (dbar / X.diagonal().mean())


def grid(S, N, Ts, dbar):
    """J of M(ρ, s) for ρ in RHOS, s in SS: {T name: [[J]]}."""
    eye = torch.eye(S.shape[0], dtype=S.dtype, device=S.device)
    g = {k: [[None] * len(SS) for _ in RHOS] for k in Ts}
    for i, r in enumerate(RHOS):
        B = (1 - r) * S + r * N
        for j, s in enumerate(SS):
            for k, v in jmulti(B + (s * dbar) * eye, Ts).items():
                g[k][i][j] = v
        del B
    return g


def geo(S, N, Ts):
    """J of G(ρ) for ρ in GEO_RHOS, via one eigh of S^-½ N S^-½ (Cholesky whitening)."""
    m = S.shape[0]
    Lc = torch.linalg.cholesky(0.5 * (S + S.T))
    W = torch.linalg.solve_triangular(Lc, torch.linalg.solve_triangular(Lc, N, upper=False).T, upper=False)
    lam, V = torch.linalg.eigh(0.5 * (W + W.T))
    lam = lam.clamp_min(1e-300)
    ld0 = 2 * Lc.diagonal().log().sum()
    out = {}
    for k, T in Ts.items():
        Y = torch.linalg.solve_triangular(Lc, torch.linalg.solve_triangular(Lc, T, upper=False).T, upper=False)
        q = ((V.T @ Y) * V.T).sum(1)          # diag(Vᵀ L⁻¹ T L⁻ᵀ V)
        out[k] = [(ld0 + r * lam.log().sum() + m * torch.log((lam.pow(-r) * q).sum() / m)).item() for r in GEO_RHOS]
        del Y
    return out


def gate(L, parts, dev):
    P = [torch.load(f, weights_only=False) for f in parts]
    s = sorted((p["meta"]["data_start"], p["meta"]["rows"]) for p in P)
    assert all(s[i][0] + s[i][1] == s[i + 1][0] for i in range(len(s) - 1)), s
    m1 = sum(p["acc"][f"{L}|m1|B"] for p in P).to(dev)
    m2 = sum(p["acc"][f"{L}|m2|B"] for p in P).to(dev)
    sw = sum(p["acc"][f"{L}|sw|B"] for p in P)
    mu, s2 = m1 / sw, m2 / sw
    return mu, (s2 - mu.square()).clamp_min(0), [s[0][0], s[-1][0] + s[-1][1]]


def wait_for(path, limit_s=2400):
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > limit_s:
            raise FileNotFoundError(path)
        time.sleep(20)


def stage(Ts, key, N0, K, gates, dcs_by_gate, dev, tag, geo_on=("12", DC0)):
    """Build N and the u_wB variants from T_src = Ts[key]; return J grids for every T in Ts and the δc scan."""
    from structure_kl import damp
    from wstruct_closure import correct
    t0 = time.time()
    dbar = Ts[key].diagonal().mean()
    npick, N = pick(N0, Ts, key)
    out = dict(nys_pick=npick, var={}, dscan={})
    for gname, (mu, r, rows) in gates.items():
        X = mu[:, None] * K * mu[None, :] + torch.diag(r * K.diagonal())
        xpick, Xp = pick(0.5 * (X + X.T), Ts, key)
        del X
        for dc in dcs_by_gate[gname]:
            U = correct(Xp, damp(Ts[key], dc))
            upick, U = pick(U, Ts, key)
            nm = f"u{gname}_d{dc:g}"
            out["dscan"].setdefault(gname, {})[f"{dc:g}"] = jmulti(U, Ts)
            if dc in dcs_by_gate.get(f"grid{gname}", ()):
                v = dict(gate_rows=rows, base_pick=xpick, u_pick=upick, grid=grid(U, N, Ts, dbar))
                if (gname, dc) == geo_on:
                    v["geo"] = geo(U, N, Ts)
                out["var"][nm] = v
                log(stage=tag, var=nm, sec=round(time.time() - t0, 1),
                    dJ00={k: round(v["grid"][k][0][0] - v["grid"][k][-1][0], 1) for k in Ts})
            del U
            torch.cuda.empty_cache()
        del Xp
    return out


def cmd_score(a):
    from mlp_wide_structure import _depth_T
    from wstruct_closure import DS_STORED, stored_dense
    dev = torch.device("cuda")
    bl = [torch.load(DEPTH.format(i), weights_only=False, mmap=True) for i in range(6)]
    assert bl[0]["meta"]["delta"] == DS_STORED
    w0 = next(b for b in bl if b["extra"])["extra"]
    p0 = sorted(glob.glob(f"{GD}/gather_p*.pt"))
    p1 = f"{GD}/mitigate/gather_p1.pt"
    for L in [int(x) for x in a.layers.split(",")]:
        t0 = time.time()
        Wd = w0[f"{L}|W_down"].to(dev).double()
        Sd = stored_dense(w0[f"{L}|used_down_proj_B"], dev)
        K = Wd.T @ Sd @ Wd
        del Sd, Wd
        N0 = stored_dense(w0[f"{L}|used_up_proj_B"], dev)
        Ta, Tb = _depth_T(bl[:2], L, dev)[0], _depth_T(bl[2:3], L, dev)[0]
        res = dict(layer=L, rhos=RHOS, ss=SS, geo_rhos=GEO_RHOS, dcs=DCS)
        gates = {"12": gate(L, p0, dev)}
        # inner stage, 12-draw gates: δc scan, grids at DC0 and at the scan's pick
        TsI = {"a": Ta, "b": Tb}
        inner = stage(TsI, "a", N0, K, gates, {"12": DCS, "grid12": (DC0,)}, dev, f"L{L} inner g12")
        dsel = {"12": min(DCS, key=lambda d: inner["dscan"]["12"][f"{d:g}"]["b"])}
        if dsel["12"] != DC0:
            more = stage(TsI, "a", N0, K, gates, {"12": (dsel["12"],), "grid12": (dsel["12"],)}, dev,
                         f"L{L} inner g12 dsel")
            inner["var"].update(more["var"])
        wait_for(p1)
        gates24 = {"24": gate(L, p0 + [p1], dev)}
        in24 = stage(TsI, "a", N0, K, gates24, {"24": DCS, "grid24": (DC0,)}, dev, f"L{L} inner g24")
        dsel["24"] = min(DCS, key=lambda d: in24["dscan"]["24"][f"{d:g}"]["b"])
        if dsel["24"] != DC0:
            more = stage(TsI, "a", N0, K, gates24, {"24": (dsel["24"],), "grid24": (dsel["24"],)}, dev,
                         f"L{L} inner g24 dsel")
            in24["var"].update(more["var"])
        inner["var"].update(in24["var"])
        inner["dscan"].update(in24["dscan"])
        res.update(inner=inner, dsel={k: f"{v:g}" for k, v in dsel.items()})
        del Ta, Tb, TsI
        torch.cuda.empty_cache()
        # final stage on T_f, scored on T_h
        Tf, Th = _depth_T(bl[:3], L, dev)[0], _depth_T(bl[3:], L, dev)[0]
        TsF = {"f": Tf, "h": Th}
        dset = {g: tuple(sorted({DC0, dsel[g]})) for g in ("12", "24")}
        fin = stage(TsF, "f", N0, K, {**gates, **gates24}, {"12": dset["12"], "24": dset["24"], "grid12": dset["12"],
                                                              "grid24": dset["24"]}, dev, f"L{L} final")
        res["final"] = fin
        del Tf, Th, TsF, K, N0
        torch.cuda.empty_cache()
        _dump(f"{a.out_dir}/mitigate_L{L}.json", res)
        log(layer=L, done=True, sec=round(time.time() - t0, 1))


def _dump(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    json.dump(obj, open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)


# ----------------------------------------------------------------------------------------------------------- table
def _argmin2(g, rows=None, cols=None):
    rows = range(len(g)) if rows is None else rows
    cols = range(len(g[0])) if cols is None else cols
    return min(((i, j) for i in rows for j in cols), key=lambda ij: g[ij[0]][ij[1]])


def cmd_table(a):
    files = sorted(glob.glob(f"{OUT}/mitigate_L*.json"), key=lambda f: int(f.split("_L")[-1][:-5]))
    R = [json.load(open(f)) for f in files]
    clos = json.load(open(f"{OUT}/table.json"))["up_B"]["T"]["u_wB"]
    nR, nS = len(RHOS), len(SS)
    r1, s0 = nR - 1, 0
    arms = {}       # arm -> {L: (ΔJ, info)}

    def put(arm, L, v, info=""):
        arms.setdefault(arm, {})[L] = (v, info)

    for res in R:
        L = res["layer"]
        fin, inn = res["final"]["var"], res["inner"]["var"]
        ds = res["dsel"]
        for gname in ("12", "24"):
            for dlab, dc in (("", f"{DC0:g}"), ("d", ds[gname])):
                nm = f"u{gname}_d{dc}"
                if nm not in fin:
                    continue
                F, I = fin[nm]["grid"], inn[nm]["grid"]
                h, f, b = F["h"], F["f"], I["b"]
                nys0 = h[r1][s0]
                pre = f"u{gname}{dlab}"
                put(f"{pre} base", L, h[0][0] - nys0)
                # 1. ridge on both arms (rule: argmin over s on the selection set, per arm)
                for sel, G in (("naive", f), ("honest", b)):
                    ju = min(range(nS), key=lambda j: G[0][j])
                    jn = min(range(nS), key=lambda j: G[r1][j])
                    put(f"{pre} 1 ridge/{sel}", L, h[0][ju] - h[r1][jn], f"s={SS[ju]:g}|{SS[jn]:g}")
                # 2. linear blend at s = 0
                for sel, G in (("naive", f), ("honest", b)):
                    i = min(range(nR), key=lambda i: G[i][0])
                    put(f"{pre} 2 blend/{sel}", L, h[i][0] - nys0, f"ρ={RHOS[i]:g}")
                io = min(range(nR), key=lambda i: h[i][0])
                put(f"{pre} 2 blend/ho-oracle", L, h[io][0] - nys0, f"ρ={RHOS[io]:g}")
                # 2g. geometric blend
                if "geo" in fin[nm] and not dlab:
                    gf, gh, gb = fin[nm]["geo"]["f"], fin[nm]["geo"]["h"], inn[nm]["geo"]["b"]
                    for sel, G in (("naive", gf), ("honest", gb)):
                        i = min(range(len(GEO_RHOS)), key=lambda i: G[i])
                        put(f"{pre} 2g geo/{sel}", L, gh[i] - nys0, f"ρ={GEO_RHOS[i]:g}")
                # 1+2. joint (ρ, s); reference: nys with its own ridge by the same rule, and plain nys
                for sel, G in (("naive", f), ("honest", b)):
                    i, j = _argmin2(G)
                    jn = min(range(nS), key=lambda j: G[r1][j])
                    put(f"{pre} 1+2/{sel} vs nys+ridge", L, h[i][j] - h[r1][jn], f"ρ={RHOS[i]:g},s={SS[j]:g}")
                    put(f"{pre} 1+2/{sel} vs nys", L, h[i][j] - nys0, f"ρ={RHOS[i]:g},s={SS[j]:g}")
        put("nys own ridge (honest) vs nys", L,
            (lambda h, b: h[r1][min(range(nS), key=lambda j: b[r1][j])] - h[r1][0])(
                fin[f"u12_d{DC0:g}"]["grid"]["h"], inn[f"u12_d{DC0:g}"]["grid"]["b"]))
        put("closure u_wB (summary.txt)", L, clos[str(L)])
    Ls = [r["layer"] for r in R]
    lines = [open(__file__).read().split('"""')[1].strip(), "",
             "=== up_B ΔJ (nats, held out on T_h; <0 = better than reference). Reference = matched nys (picked, s=0) unless "
             "the arm says 'vs nys+ridge' or is a ridge arm (then nys with its own ridge by the same selection rule).",
             f"    δc picked (honest, by J on T_b at ρ=0,s=0): 12-draw {[r['dsel']['12'] for r in R]}; "
             f"24-draw {[r['dsel']['24'] for r in R]}", ""]
    hdr = f"{'arm':<34}" + "".join(f"{L:>8}" for L in Ls) + f"{'sum':>9}{'worst':>8}{'L14':>8}{'L15':>8}"
    lines.append(hdr)
    order = sorted(arms, key=lambda k: (k.startswith("closure") is False, k.startswith("nys"), k))
    for k in order:
        d = arms[k]
        vals = [d[L][0] if L in d else float("nan") for L in Ls]
        lines.append(f"{k:<34}" + "".join(f"{v:8.1f}" for v in vals) + f"{sum(vals):9.1f}{max(vals):8.1f}"
                     + f"{d.get(14, (float('nan'),))[0]:8.1f}{d.get(15, (float('nan'),))[0]:8.1f}")
    lines += ["", "=== chosen coefficients per layer (ρ, s = ridge c / mean diag T_src; ridge arms show s_struct|s_nys)"]
    for k in order:
        if any(arms[k][L][1] for L in arms[k]):
            lines.append(f"{k:<34}" + " ".join(f"L{L}:{arms[k][L][1]}" for L in Ls if L in arms[k]))
    txt = "\n".join(lines)
    open(f"{OUT}/mitigate_summary.txt", "w").write(txt + "\n")
    json.dump({k: {str(L): v for L, v in d.items()} for k, d in arms.items()}, open(f"{OUT}/mitigate_table.json", "w"),
              indent=1)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("score")
    p.add_argument("--layers", required=True)
    p.add_argument("--out_dir", default=OUT)
    p.set_defaults(f=cmd_score)
    sp.add_parser("table").set_defaults(f=cmd_table)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
