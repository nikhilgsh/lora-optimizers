"""Does a joint two-layer Kronecker (C⊗S) model fit the TWO-LAYER factor-gradient second moment better than per-layer ones?

Measured directly by the held-out Gaussian log-likelihood of per-microbatch gradients, no rank rotation, no dense
2dr x 2dr matrix. Writer pairs o_B and down_B (d = 2048 residual rows x r = 256), layer pairs (L, L+1) = (3,4), (11,12).
G_X,i (d x r): microbatch i's factor gradient of layer X (cross_block_fit.gpu_pass hooks, keep_store).

MATRIX-NORMAL MODELS (nlalib.matnormal; vec(G) ~ N(0, Q ⊗ P), P: d-side (rows), Q: rank side (columns); flip-flop MLE on
the fit fold, each factor damped F <- F + δ λ_max(F) I, δ = 1e-4 for every model; per-sample log-likelihood in float64 on
the test fold). Per layer X: kron = Q_X ⊗ P_X; dP = Q_X ⊗ diag P_X; dQ = diag Q_X ⊗ P_X; dd = diag ⊗ diag; Ponly = I ⊗ P_X
(the recipe's one-sided form); Qonly = Q_X ⊗ I.
Horizontal stack H_i = [G_L,i | G_H,i] (d x 2r): (a) independent = kron_L + kron_H (log-lik sums); (b) shared S: one P,
Q̃ = blockdiag(Q_L, Q_H); (c) joint C⊗S: one P, full 2r x 2r Q̃ incl. the cross block C.
Vertical stack V_i = [G_L,i; G_H,i] (2d x r): shared Q, (vb) P̃ = blockdiag(P_L, P_H); (vc) full 2d x 2d P̃.
Gains in nats per microbatch (test-sample mean): c-b = value of C; b-a = value of sharing S; c-a total. Within-layer
reference gains summed over the two layers: Kron-vs-dd, P-structure = kron - dP, Q-structure = kron - dQ.

NOISE. Folds: fit on even microbatches, test on odd, and swapped (every microbatch is a test sample once); bootstrap SE
over the M test samples; null: G_H,i replaced by G_H,i+32 (cyclic; the next B128 draw, same fold parity).

DIRECTIONAL d-SIDE TESTS (coordinator addition). P_X = Σ_i G_X,i G_X,iᵀ / (m r) on the eval fold. Directions v fit on the
other fold: eig = top-64 eigvecs of the pooled S = (P_L + P_H)/2; rand = 64 Gaussian unit vectors; mean = top-8 left
singular vectors of the fit-fold mean [Ḡ_L | Ḡ_H] (mean1 = the first). (i) shared geometry: Spearman ρ and log-log OLS
slope of vᵀP_H v against vᵀP_L v across v per family. (ii) co-fluctuation: e_X,i(v) = ‖vᵀG_X,i‖², Pearson corr over
eval-fold microbatches per v; distribution per family. Nulls: shift (H at i+32), far (H replaced by the layer 8 away:
(3,4) -> (3,11), (11,12) -> (12,4)).

Usage: python scripts/diag/two_layer_likelihood.py --ckpt <ckpt> --n_draws 24 --data_offset 300000 \
           --out results/two_layer_likelihood/b1_step1125.json
       python scripts/diag/two_layer_likelihood.py --summarize results/two_layer_likelihood
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from cross_block_fit import gpu_pass  # noqa: E402

from nlalib.matnormal import matnormal_loglik, matnormal_mle  # noqa: E402

PAIRS = ((3, 4), (11, 12))
FAR = {(3, 4): (3, 11), (11, 12): (12, 4)}
MODS = ("o_proj", "down_proj")
SHIFT = 32
DELTA = 1e-4
N_EIG, N_RAND, N_MEAN = 64, 64, 8
SINGLE = {"kron": ("full", "full"), "dP": ("diag", "full"), "dQ": ("full", "diag"), "dd": ("diag", "diag"),
          "Ponly": ("full", "identity"), "Qonly": ("identity", "full")}


# ── likelihood scoring (CPU-testable) ──────────────────────────────────────────

def fit_ll(Gf, Gt, p="full", q="full", pb=None, qb=None, delta=DELTA, iters=100, tol=1e-6):
    P, Q, info = matnormal_mle(Gf, p, q, q_blocks=qb, p_blocks=pb, rel_damp=delta, iters=iters, tol=tol)
    ll = matnormal_loglik(Gt, P, Q)
    assert torch.isfinite(ll).all(), (p, q, info)
    return ll, info


def roll(G, shift):
    return torch.roll(G, -shift, 0) if shift else G


def boot_se(x, n=1000, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randint(0, len(x), (n, len(x)), generator=g).to(x.device)
    return x[idx].mean(1).std().item()


def pair_ll(GL, GH, delta=DELTA, shift=SHIFT, iters=100, vertical=True):
    """Per-sample held-out log-likelihoods (M,) per model; GL, GH (M, d, r) same scale. Test sample i is scored by the
    model fit on the other parity."""
    M, d, r = GL.shape
    ll, its = {}, {}

    def put(name, f, v, info):
        ll.setdefault(name, torch.empty(M, dtype=torch.float64, device=GL.device))[f::2] = v
        its[f"{name}{f}"] = info["iters"]

    for f in (0, 1):
        fi, ti = slice(1 - f, None, 2), slice(f, None, 2)        # test parity f, fit on the other
        for X, G in (("L", GL), ("H", GH)):
            for n, (p, q) in SINGLE.items():
                v, info = fit_ll(G[fi], G[ti], p, q, delta=delta, iters=iters)
                put(f"{n}_{X}", f, v, info)
        for tag, GHs in (("", GH), ("0", roll(GH, shift))):
            Hs = torch.cat([GL, GHs], 2)
            v, info = fit_ll(Hs[fi], Hs[ti], "full", "block", qb=[r, r], delta=delta, iters=iters)
            put("b" + tag, f, v, info)
            v, info = fit_ll(Hs[fi], Hs[ti], delta=delta, iters=iters)
            put("c" + tag, f, v, info)
            del Hs
            if vertical:
                Vs = torch.cat([GL, GHs], 1)
                v, info = fit_ll(Vs[fi], Vs[ti], "block", "full", pb=[d, d], delta=delta, iters=iters)
                put("vb" + tag, f, v, info)
                v, info = fit_ll(Vs[fi], Vs[ti], delta=delta, iters=iters)
                put("vc" + tag, f, v, info)
                del Vs
    a = ll["kron_L"] + ll["kron_H"]
    ll["a"] = a
    ll["a0"] = ll["kron_L"] + roll(ll["kron_H"], shift)      # same total; per-sample pairing of the null
    return ll, its


GAINS = {"c-b": ("c", "b"), "b-a": ("b", "a"), "c-a": ("c", "a"), "c0-b0": ("c0", "b0"), "b0-a0": ("b0", "a0"),
         "vc-vb": ("vc", "vb"), "vb-a": ("vb", "a"), "vc0-vb0": ("vc0", "vb0")}


def gains(ll):
    out = {}
    for k, (x, y) in GAINS.items():
        if x in ll and y in ll:
            dlt = ll[x] - ll[y]
            out[k] = dict(mean=dlt.mean().item(), se=boot_se(dlt), f0=dlt[0::2].mean().item(), f1=dlt[1::2].mean().item())
    for X in ("L", "H"):
        for n in SINGLE:
            if n != "kron":
                dlt = ll[f"kron_{X}"] - ll[f"{n}_{X}"]
                out[f"kron-{n}_{X}"] = dict(mean=dlt.mean().item(), se=boot_se(dlt))
    for n in SINGLE:
        if n != "kron":
            dlt = ll["kron_L"] + ll["kron_H"] - ll[f"{n}_L"] - ll[f"{n}_H"]
            out[f"kron-{n}"] = dict(mean=dlt.mean().item(), se=boot_se(dlt), f0=dlt[0::2].mean().item(),
                                    f1=dlt[1::2].mean().item())
    cb = out["c-b"]["mean"]
    out["frac_P"] = cb / out["kron-dP"]["mean"]
    out["frac_Q"] = cb / out["kron-dQ"]["mean"]
    out["frac_dd"] = cb / out["kron-dd"]["mean"]
    out["ll_per_sample"] = {k: v.mean().item() for k, v in ll.items()}
    return out


# ── directional d-side tests (CPU-testable) ────────────────────────────────────

def rankdata(x):
    r = torch.empty_like(x)
    r[x.argsort()] = torch.arange(len(x), dtype=x.dtype, device=x.device)
    return r


def pearson(x, y):
    x, y = x - x.mean(-1, keepdim=True), y - y.mean(-1, keepdim=True)
    return (x * y).sum(-1) / (x.norm(dim=-1) * y.norm(dim=-1)).clamp_min(1e-300)


def spearman(x, y):
    return pearson(rankdata(x), rankdata(y)).item()


def loglog_slope(x, y):
    lx, ly = x.log(), y.log()
    lx = lx - lx.mean()
    return ((lx * (ly - ly.mean())).sum() / lx.square().sum()).item()


def directions(GLf, GHf, seed=0):
    """Unit directions (d, k) per family, fit on the fit fold."""
    m, d, r = GLf.shape
    S = 0.5 * (second(GLf) + second(GHf))
    eig = torch.linalg.eigh(S.double())[1].flip(-1)[:, :N_EIG].float()
    g = torch.Generator(device="cpu").manual_seed(seed)
    rnd = torch.randn(d, N_RAND, generator=g).to(GLf.device)
    rnd = rnd / rnd.norm(dim=0, keepdim=True)
    Gbar = torch.cat([GLf.mean(0), GHf.mean(0)], 1)
    mean = torch.linalg.svd(Gbar.double(), full_matrices=False)[0][:, :N_MEAN].float()
    return dict(eig=eig, rand=rnd, mean=mean)


def second(G):
    m, d, r = G.shape
    X = G.transpose(0, 1).reshape(d, -1)
    return X @ X.T / (m * r)


def energies(G, V):
    """e_i(v) = ‖vᵀ G_i‖² for every v (columns of V): (k, m)."""
    return (V.T.unsqueeze(0) @ G).square().sum(-1).T


def directional(GL, GH, GF, shift=SHIFT):
    """Shared geometry and co-fluctuation for (L, H), with the far-layer partner GF and the i+32 null; two folds."""
    out = {}
    for f in (0, 1):
        fi, ti = slice(1 - f, None, 2), slice(f, None, 2)
        for tag, Gp in (("adj", GH), ("far", GF)):
            D = directions(GL[fi], Gp[fi], seed=f)
            PL, PH = second(GL[ti]), second(Gp[ti])
            Gs = roll(Gp, shift)[ti]
            for fam, V in list(D.items()) + [("all", torch.cat([D["eig"], D["rand"]], 1))]:
                qL = (V * (PL @ V)).sum(0).double()
                qH = (V * (PH @ V)).sum(0).double()
                o = out.setdefault(f"{tag}|{fam}", {})
                o.setdefault("spearman", []).append(spearman(qL, qH))
                o.setdefault("slope", []).append(loglog_slope(qL, qH))
                if fam == "all":
                    continue
                eL, eH = energies(GL[ti], V).double(), energies(Gp[ti], V).double()
                o.setdefault("corr", []).append(pearson(eL, eH).cpu())
                if tag == "adj":
                    o.setdefault("corr_shift", []).append(pearson(eL, energies(Gs, V).double()).cpu())
        eL = GL[ti].float().square().sum((1, 2)).double()
        for tag, Gp in (("adj", GH), ("far", GF)):
            o = out.setdefault(f"{tag}|tot", {})
            o.setdefault("corr", []).append(pearson(eL, Gp[ti].float().square().sum((1, 2)).double()).reshape(1).cpu())
            if tag == "adj":
                o.setdefault("corr_shift", []).append(
                    pearson(eL, roll(Gp, shift)[ti].float().square().sum((1, 2)).double()).reshape(1).cpu())
    res = {}
    for k, o in out.items():
        r = {}
        for s in ("spearman", "slope"):
            if s in o:
                r[s] = sum(o[s]) / 2
        for s in ("corr", "corr_shift"):
            if s in o:
                c = (o[s][0] + o[s][1]) / 2           # per-v corr averaged over the two folds (v fit per fold)
                r[s] = dict(med=c.median().item(), q90=c.quantile(0.9).item() if len(c) > 1 else c.item(),
                            max=c.max().item(), min=c.min().item(), argmax=int(c.argmax()), vals=c.tolist())
        res[k] = r
    return res


# ── driver ─────────────────────────────────────────────────────────────────────

def gather(a, t0):
    spec = {f"{L}-{H}": [(X, m, "B") for m in MODS for X in (L, H)] for L, H in PAIRS}
    pay = gpu_pass(a, t0, spec=spec, keep_gram=a.n_draws * 32, keep_store=True)
    G = {}
    for gk, mem in pay["meta"]["members"].items():
        o = 0
        for L, mod, side, i, d in mem:
            G[(L, mod)] = pay["store"][gk][:, o:o + d, :]
            o += d
    return pay, G


def run(a, t0):
    pay, G = gather(a, t0)
    meta = pay["meta"]
    print(json.dumps({"event": "gathered", "M": meta["M"], "sec": time.time() - t0}), flush=True)
    rows = []
    for L, H in PAIRS:
        for mod in MODS:
            tq = time.time()
            GL, GH = G[(L, mod)].float(), G[(H, mod)].float()
            sc = (0.5 * (GL.square().mean() + GH.square().mean())).sqrt()
            GL, GH = GL / sc, GH / sc
            M, d, r = GL.shape
            base, far = FAR[(L, H)]           # base layer of the pair and its partner 8 layers away
            GF = G[(far, mod)].float() / sc
            dirr = directional(GL, GH, GF) if base == L else directional(GH, GL, GF)
            torch.cuda.synchronize()
            td = time.time() - tq
            ll, its = pair_ll(GL, GH, delta=DELTA, shift=SHIFT, vertical=not a.no_vertical)
            row = dict(step=meta["step"], pair=f"{L}-{H}", module=mod, M=M, d=d, r=r, scale=sc.item(),
                       mle_iters=its, gains=gains(ll), directional=dirr, sec_dir=round(td, 1),
                       sec=round(time.time() - tq, 1), data_start=meta["data_start"],
                       samples=dict(fit=M // 2, d_side=M // 2 * r, r_side_h=M // 2 * d, dims_P=d, dims_Qh=2 * r,
                                    dims_Pv=2 * d))
            g = row["gains"]
            print(json.dumps({"event": "row", "pair": row["pair"], "module": mod, "sec": row["sec"],
                              **{k: g[k]["mean"] for k in ("c-b", "b-a", "c-a", "c0-b0", "kron-dP", "kron-dQ",
                                                           "kron-dd") if k in g}, "frac_P": g["frac_P"]}), flush=True)
            rows.append(row)
            del GL, GH, GF, ll
            torch.cuda.empty_cache()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    m = {k: v for k, v in meta.items() if k != "command"}
    json.dump(dict(args=vars(a), meta=m, command=meta["command"], git_commit=commit, seconds=time.time() - t0,
                   rows=rows), open(a.out, "w"), indent=1)


# ── summary ────────────────────────────────────────────────────────────────────

def summarize(dd):
    files = sorted(glob.glob(os.path.join(dd, "*.json")))
    R = [json.load(open(f)) for f in files]
    L = []
    w = L.append
    w(__doc__.split("Usage:")[0].strip().replace("\n\n", "\n"))
    w("")
    w("Run: mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128 task_1 (lr 0.20), Llama-3.2-1B r256 OpenMath, "
      "frozen checkpoint; per-microbatch gradients stored bf16 (cross_block_fit.gpu_pass), scored in fp32 (fits) / "
      "fp64 (log-likelihoods); each stack divided by one common RMS (log-lik shifts by a constant shared by all models).")
    for f, r in zip(files, R):
        m = r["meta"]
        w(f"  {os.path.basename(f)}: step {m['step']}, M = {m['M']} microbatches ({m['N']} B128), rows from "
          f"{m['data_start']}, hook-sum vs .grad {m['hook_relerr']:.1e}, git {r['git_commit'][:8]}, {r['seconds']:.0f} s")
    w("Well-posedness: fit fold m = M/2 matrices; the d-side factor sees m·r (horizontal m·2r) d-vectors against d = 2048 "
      "(vertical 2d = 4096) dims, the rank side m·d r-vectors against 2r = 512 dims, so every MLE has >= 48x more "
      "samples than dims; all log-likelihoods finite (asserted).")
    w("")
    w("TABLE 1 (HEADLINE). Held-out log-likelihood gains, nats per microbatch (± bootstrap SE over test microbatches; "
      "f0/f1 = the two folds). frac_P = (c-b)/(kron-dP), frac_Q = (c-b)/(kron-dQ), frac_dd = (c-b)/(kron-dd), "
      "within-layer gains summed over L and L+1. *0 = i <-> i+32 null.")
    hdr = (f"{'file':>17} {'step':>5} {'pair':>6} {'mod':>5} | {'c-b':>16} {'f0/f1':>15} {'c0-b0':>14} | "
           f"{'b-a':>16} {'c-a':>12} | {'kron-dP':>9} {'kron-dQ':>9} {'kron-dd':>9} | {'frac_P':>7} {'frac_Q':>7} "
           f"{'frac_dd':>7}")
    w(hdr)
    for f, r in zip(files, R):
        for x in r["rows"]:
            g = x["gains"]
            w(f"{os.path.basename(f)[:-5]:>17} {x['step']:>5} {x['pair']:>6} {x['module'][:4]:>5} | "
              f"{g['c-b']['mean']:9.1f}±{g['c-b']['se']:6.1f} {g['c-b']['f0']:7.1f}/{g['c-b']['f1']:7.1f} "
              f"{g['c0-b0']['mean']:7.1f}±{g['c0-b0']['se']:5.1f} | {g['b-a']['mean']:9.1f}±{g['b-a']['se']:6.1f} "
              f"{g['c-a']['mean']:12.1f} | {g['kron-dP']['mean']:9.1f} {g['kron-dQ']['mean']:9.1f} "
              f"{g['kron-dd']['mean']:9.1f} | {g['frac_P']:7.4f} {g['frac_Q']:7.4f} {g['frac_dd']:7.4f}")
    w("")
    w("TABLE 2. Within-layer reference, nats per microbatch, per layer (L / L+1): kron minus each restricted model. "
      "Ponly = the recipe's one-sided I ⊗ P.")
    w(f"{'file':>17} {'pair':>6} {'mod':>5} | " + " ".join(f"{'kron-' + n:>17}" for n in SINGLE if n != "kron"))
    for f, r in zip(files, R):
        for x in r["rows"]:
            g = x["gains"]
            w(f"{os.path.basename(f)[:-5]:>17} {x['pair']:>6} {x['module'][:4]:>5} | " + " ".join(
                f"{g['kron-' + n + '_L']['mean']:8.1f}/{g['kron-' + n + '_H']['mean']:8.1f}" for n in SINGLE
                if n != "kron"))
    w("")
    w("TABLE 3. Vertical stack [G_L; G_L+1] (2d x r, shared Q): vc-vb = value of the full 2d x 2d d-side cross block; "
      "vb-a = shared Q vs independent; *0 = null.")
    w(f"{'file':>17} {'pair':>6} {'mod':>5} | {'vc-vb':>16} {'vc0-vb0':>14} | {'vb-a':>16}")
    for f, r in zip(files, R):
        for x in r["rows"]:
            g = x["gains"]
            if "vc-vb" not in g:
                continue
            w(f"{os.path.basename(f)[:-5]:>17} {x['pair']:>6} {x['module'][:4]:>5} | "
              f"{g['vc-vb']['mean']:9.1f}±{g['vc-vb']['se']:6.1f} {g['vc0-vb0']['mean']:7.1f}±{g['vc0-vb0']['se']:5.1f}"
              f" | {g['vb-a']['mean']:9.1f}±{g['vb-a']['se']:6.1f}")
    w("")
    w("TABLE 4 (directional, coordinator addition). Families: eig = top-64 eigvecs of pooled S (fit fold), rand = 64 random "
      "unit vectors, mean = top-8 left singular vectors of the mean [Ḡ_L | Ḡ_H], all = eig+rand; tot = whole-matrix energy "
      "‖G_i‖_F². (i) ρ = Spearman of vᵀP_L v vs vᵀP_H v across v, sl = log-log slope. (ii) corr = Pearson over eval "
      "microbatches of e_L,i(v), e_H,i(v), med/q90/max across v (v averaged over folds); mean1 = the first mean "
      "direction; sh = i+32 null (median); far = layer 8 away.")
    w(f"{'file':>17} {'pair':>6} {'mod':>5} {'fam':>5} | {'ρ adj':>6} {'sl adj':>6} {'ρ far':>6} {'sl far':>6} | "
      f"{'corr med':>8} {'q90':>6} {'max':>6} {'argmax':>6} {'sh med':>7} {'sh max':>7} | {'far med':>7} {'far max':>7}")
    for f, r in zip(files, R):
        for x in r["rows"]:
            D = x["directional"]
            for fam in ("eig", "rand", "mean", "all", "tot"):
                A, F = D[f"adj|{fam}"], D[f"far|{fam}"]
                rho = lambda o, k: f"{o[k]:6.2f}" if k in o else f"{'-':>6}"
                line = (f"{os.path.basename(f)[:-5]:>17} {x['pair']:>6} {x['module'][:4]:>5} {fam:>5} | "
                        f"{rho(A, 'spearman')} {rho(A, 'slope')} {rho(F, 'spearman')} {rho(F, 'slope')} | ")
                if "corr" in A:
                    c, s, fc = A["corr"], A["corr_shift"], F["corr"]
                    line += (f"{c['med']:8.3f} {c['q90']:6.3f} {c['max']:6.3f} {c['argmax']:6d} {s['med']:7.3f} "
                             f"{s['max']:7.3f} | {fc['med']:7.3f} {fc['max']:7.3f}")
                w(line)
            m1 = D["adj|mean"]["corr"]["vals"][0]
            e = D["adj|eig"]["corr"]["vals"]
            w(f"{'':>17} {x['pair']:>6} {x['module'][:4]:>5}  mean1 corr {m1:.3f} (shift "
              f"{D['adj|mean']['corr_shift']['vals'][0]:.3f}, far {D['far|mean']['corr']['vals'][0]:.3f}); eig corr by "
              f"rank: 1 {e[0]:.3f}, 2-8 {sum(e[1:8]) / 7:.3f}, 9-64 {sum(e[8:]) / 56:.3f}")
    notes = os.path.join(dd, "notes.txt")
    if os.path.exists(notes):
        L += ["", "NOTES", open(notes).read()]
    open(os.path.join(dd, "summary.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--n_draws", type=int, default=24)
    ap.add_argument("--data_offset", type=int, default=300_000)
    ap.add_argument("--acc_out", default="")
    ap.add_argument("--no_vertical", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--summarize", default="")
    a = ap.parse_args()
    if a.summarize:
        return summarize(a.summarize)
    run(a, time.time())


if __name__ == "__main__":
    main()
