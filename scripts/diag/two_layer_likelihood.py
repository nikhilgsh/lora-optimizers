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

from metric_vs_truth import used_dense  # noqa: E402

from nlalib.matnormal import matnormal_loglik, matnormal_mle  # noqa: E402

PAIRS = ((3, 4), (11, 12))


def far_of(pairs):
    """Far-layer null partner per pair (a, b), (c, d): (a, b) -> (a, c), (c, d) -> (d, b) (Llama: (3,4)->(3,11),
    (11,12)->(12,4)); both far layers are already in the gathered set."""
    (a, b), (c, d) = pairs
    return {(a, b): (a, c), (c, d): (d, b)}


FAR = far_of(PAIRS)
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


def inv_sqrt(P):
    lam, U = torch.linalg.eigh(0.5 * (P + P.T).double())
    return ((U * lam.clamp_min(lam[-1] * 1e-12).rsqrt()) @ U.T).float()


def pair_ll_whitened(GL, GH, nysL=None, nysH=None, delta=DELTA, shift=SHIFT, iters=100):
    """Two-stage model (coordinator addition): whiten each layer by its own d-side factor, Z_X = W_X G_X with
    W_X = P_X^-1/2, P_X = the damped one-sided MLE (Σ G Gᵀ/(m r), the recipe target) of the fit half ("own") or the
    checkpoint's Nyström metric ("nys"); then on [Z_L | Z_H] fit Q̃ blockdiag (b') or full (c'), with the d side
    I (suffix I) or a refit shared S' (suffix S). The whitening is a fixed linear map per fold, so its Jacobian is the
    same for b' and c' and cancels in c'-b'."""
    M, d, r = GL.shape
    ll = {}

    def put(name, f, v):
        ll.setdefault(name, torch.empty(M, dtype=torch.float64, device=GL.device))[f::2] = v

    whit = {"own": None}
    if nysL is not None:
        whit["nys"] = (inv_sqrt(nysL), inv_sqrt(nysH))
    for f in (0, 1):
        fi, ti = slice(1 - f, None, 2), slice(f, None, 2)
        for wn, W in whit.items():
            if W is None:
                PL, _, _ = matnormal_mle(GL[fi], "full", "identity", rel_damp=delta)
                PH, _, _ = matnormal_mle(GH[fi], "full", "identity", rel_damp=delta)
                W = (inv_sqrt(PL), inv_sqrt(PH))
            ZL, ZH = W[0] @ GL, W[1] @ GH
            sc = (0.5 * (ZL.square().mean() + ZH.square().mean())).sqrt()
            ZL, ZH = ZL / sc, ZH / sc
            for tag, ZHs in (("", ZH), ("0", roll(ZH, shift))):
                Zs = torch.cat([ZL, ZHs], 2)
                for dn, ps in (("I", "identity"), ("S", "full")):
                    v, _ = fit_ll(Zs[fi], Zs[ti], ps, "block", qb=[r, r], delta=delta, iters=iters)
                    put(f"b{dn}_{wn}{tag}", f, v)
                    v, _ = fit_ll(Zs[fi], Zs[ti], ps, "full", delta=delta, iters=iters)
                    put(f"c{dn}_{wn}{tag}", f, v)
                del Zs
            del ZL, ZH
    out = {}
    for k in [k for k in ll if k.startswith("c")]:
        dlt = ll[k] - ll["b" + k[1:]]
        out[k.replace("c", "c'-b'", 1)] = dict(mean=dlt.mean().item(), se=boot_se(dlt), f0=dlt[0::2].mean().item(),
                                               f1=dlt[1::2].mean().item())
    return out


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


# ── scale-normalized gradients (coordinator addition) ───────────────────────────

def norms(G):
    return G.float().square().sum((1, 2)).sqrt()


def normalize_pair(GL, GH, mode):
    """N1: each layer's g_i / ‖g_i‖_F; N2: both layers' g_i / sqrt(‖g_L,i‖² + ‖g_H,i‖²) (shared per-microbatch scale)."""
    nL, nH = norms(GL), norms(GH)
    if mode == "N1":
        return GL / nL[:, None, None], GH / nH[:, None, None]
    s = (nL.square() + nH.square()).sqrt()[:, None, None]
    return GL / s, GH / s


def cka_pair(GL, GH, shift=SHIFT):
    from cross_layer_fit import rv
    from cross_layer_structure import gram_of
    KL, KH = gram_of(GL).cpu().double(), gram_of(GH).cpu().double()
    return dict(cka=rv(KL, KH, offdiag=True), cka_shift=rv(KL, KH, shift, offdiag=True))


def normalized_scores(B, A, F, mode, likelihood=True, nysB=None, nysA=None):
    """B: base layer, A: adjacent partner, F: far partner (M, d, r). Returns CKA (adjacent, i+32 null, far null),
    directional co-fluctuation on normalized gradients (far comparison normalized with its own pair scale) and the
    likelihood gains c-b / kron-dP and the two-stage c'-b' on the normalized adjacent pair (order as in the raw rows)."""
    Ba, Aa = normalize_pair(B, A, mode)
    Bf, Ff = normalize_pair(B, F, mode)
    out = dict(mode=mode)
    ca, cf = cka_pair(Ba, Aa), cka_pair(Bf, Ff)
    out.update(cka=ca["cka"], cka_shift=ca["cka_shift"], cka_far=cf["cka"])
    da, df = directional(Ba, Aa, Aa), directional(Bf, Ff, Ff)
    out["directional"] = {**{k: v for k, v in da.items() if k.startswith("adj")},
                          **{"far" + k[3:]: v for k, v in df.items() if k.startswith("adj")}}
    if likelihood:
        sc = (0.5 * (Ba.square().mean() + Aa.square().mean())).sqrt()
        g = gains(pair_ll(Ba / sc, Aa / sc, vertical=False)[0])
        out["gains"] = {k: g[k] for k in ("c-b", "c0-b0", "b-a", "kron-dP", "kron-dQ", "kron-dd")}
        out["frac_P"] = g["frac_P"]
        out["whitened"] = pair_ll_whitened(Ba / sc, Aa / sc, nysB, nysA)
    return out


# ── consistency with the dense-KL fit (coordinator addition; CPU-testable) ────────

def mean_ll_q_identity(Sbar, M, r, scale=None):
    """Mean per-microbatch log-lik of vec(G_i) ~ N(0, I_r ⊗ c M) given the test per-column second moment
    Sbar = Σ_i G_i G_iᵀ / (m r): -(r/2)[d log 2π + log det(cM) + tr((cM)^-1 Sbar)]. scale None: c = tr(M^-1 Sbar)/d
    (test-optimal; then the gap between two M is exactly -r x the gap in KL(Sbar‖M) at the best scale)."""
    d = M.shape[0]
    L = torch.linalg.cholesky(0.5 * (M + M.T))
    tr = torch.cholesky_solve(Sbar, L).diagonal().sum()
    c = tr / d if scale is None else torch.as_tensor(scale, dtype=M.dtype)
    ld = 2 * L.diagonal().log().sum() + d * torch.log(c)
    return (-0.5 * r * (d * torch.log(torch.tensor(2 * torch.pi, dtype=M.dtype)) + ld + tr / c)).item()


def best_scale(Sbar, M):
    L = torch.linalg.cholesky(0.5 * (M + M.T))
    return (torch.cholesky_solve(Sbar, L).diagonal().sum() / M.shape[0]).item()


def kl_check(files, dside_json, layers=(3, 11), mods=MODS):
    """Within-layer Q = I models on dside_kl_fit accumulators (per block, folds even/odd: fit on one parity, test on the
    other). Models M: diag = diag(T̃_fit), nys = checkpoint Nyström metric, T = T̃_fit (damped B128 truth of the fit
    half, dside_kl_fit.ustat_T), mb = damped microbatch scatter of the fit half (the Ponly MLE). Gains vs diag:
    ll_opt = held-out mean log-lik gap per microbatch at the test-optimal scale (= -r ΔKL(Sbar_test‖·));
    ll_fit = the same with the scale fit on the fit half; klB = -r ΔKL(T̃_test‖·) (B128 damped truth of the test half);
    klD = -r ΔKL from dside_kl_fit's json (T̃ on all M, in-sample, T-self KL = 0)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from dside_kl_fit import ustat_T
    from head_tail import kl_best_scale
    from metric_vs_truth import used_dense
    from structure_kl import damp, logdet
    J = {(x["layer"], x["module"]): x for x in json.load(open(dside_json))["rows"] if x["side"] == "B"}
    pays = [torch.load(f, weights_only=False, mmap=True) for f in files]
    out = []
    for L in layers:
        for mod in mods:
            acc = {}
            for p in pays:
                meta = p["meta"]
                i = [int(k) for k, v in meta["names"].items() if tuple(v) == (L, mod)][0]
                M_, accum, r, delta = meta["M"], meta["accum"], meta["lora_r"], meta["delta"]
                ms = ((M_ + 1) // 2, M_ // 2)
                H = [p["acc"][f"{i}|HB{h}"].double() for h in (0, 1)]
                S = [p["acc"][f"{i}|SB{h}"].double().T for h in (0, 1)]
                nys = used_dense(*(None if x is None else x.double() for x in p["used"][f"{i}|B"][:3]))
                for t in (0, 1):
                    f = 1 - t
                    Tf = damp(ustat_T(H[f], S[f], ms[f], accum, r), delta)
                    Sf = H[f] / (ms[f] * r)
                    mods_ = dict(diag=torch.diag(Tf.diagonal()), nys=nys, T=Tf, mb=damp(Sf, delta))
                    St = H[t] / (ms[t] * r)
                    Tt = damp(ustat_T(H[t], S[t], ms[t], accum, r), delta)
                    ldT = logdet(Tt)
                    for n, Mm in mods_.items():
                        a = acc.setdefault(n, dict(ll_opt=[], ll_fit=[], klB=[]))
                        a["ll_opt"].append(mean_ll_q_identity(St, Mm, r))
                        a["ll_fit"].append(mean_ll_q_identity(St, Mm, r, best_scale(Sf, Mm)))
                        a["klB"].append(-r * kl_best_scale(Tt, Mm, ldT))
            mean = {n: {k: sum(v) / len(v) for k, v in a.items()} for n, a in acc.items()}
            j = J[(L, mod)]
            klD = dict(diag=-r * j["kl_diagT"], nys=-r * j["kl_nys"], T=-r * j["kl_self"])
            row = dict(layer=L, module=mod, r=r, n_blocks=len(pays), M_per_block=M_)
            for n in ("nys", "T", "mb"):
                row[n] = {k: mean[n][k] - mean["diag"][k] for k in ("ll_opt", "ll_fit", "klB")}
                row[n]["klD"] = klD[n] - klD["diag"] if n in klD else float("nan")
            out.append(row)
            print(json.dumps(row), flush=True)
    return out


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
    idx = {(X, mod): i for mem in meta["members"].values() for X, mod, side, i, d in mem}
    for L, H in PAIRS:
        for mod in MODS:
            tq = time.time()
            GL, GH = G[(L, mod)].float(), G[(H, mod)].float()
            sc = (0.5 * (GL.square().mean() + GH.square().mean())).sqrt()
            GL, GH = GL / sc, GH / sc
            M, d, r = GL.shape
            base, far = FAR[(L, H)]           # base layer of the pair and its partner 8 layers away
            GF = G[(far, mod)].float() / sc
            nys = {X: used_dense(*(None if x is None else x.to(GL.device).double() for x in
                                   pay["used"][f"{idx[(X, mod)]}|B"])) for X in (L, H)}
            if a.norm:
                base, far = FAR[(L, H)]
                GF = G[(far, mod)].float() / sc
                raw = cka_pair(GL, GH)
                raw["cka_far"] = cka_pair(GL if base == L else GH, GF)["cka"]
                nrm = {}
                for nm in ("N1", "N2"):
                    o = normalized_scores(GL, GH, GF, nm, nysB=nys[L], nysA=nys[H]) if base == L else \
                        normalized_scores(GH, GL, GF, nm, nysB=nys[H], nysA=nys[L])
                    nrm[nm] = o
                    print(json.dumps({"event": "norm", "pair": f"{L}-{H}", "module": mod, "mode": nm,
                                      "cka": o["cka"], "cka_shift": o["cka_shift"], "cka_far": o["cka_far"],
                                      "raw_cka": raw, "c-b": o["gains"]["c-b"]["mean"],
                                      "c0-b0": o["gains"]["c0-b0"]["mean"], "kron-dP": o["gains"]["kron-dP"]["mean"],
                                      "frac_P": o["frac_P"],
                                      "whit": {k: round(v["mean"], 1) for k, v in o["whitened"].items()}}), flush=True)
                del GF
            whit = pair_ll_whitened(GL, GH, nys[L], nys[H])
            print(json.dumps({"event": "whitened", "pair": f"{L}-{H}", "module": mod,
                              **{k: round(v["mean"], 1) for k, v in whit.items()}}), flush=True)
            if a.whiten_only:
                rows.append(dict(step=meta["step"], pair=f"{L}-{H}", module=mod, M=GL.shape[0], whitened=whit,
                                 data_start=meta["data_start"], sec=round(time.time() - tq, 1),
                                 **(dict(raw_cka=raw, normalized=nrm) if a.norm else {})))
                commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
                json.dump(dict(args=vars(a), git_commit=commit, rows=rows), open(a.out + ".partial", "w"), indent=1)
                del GL, GH
                torch.cuda.empty_cache()
                continue
            dirr = directional(GL, GH, GF) if base == L else directional(GH, GL, GF)
            torch.cuda.synchronize()
            td = time.time() - tq
            ll, its = pair_ll(GL, GH, delta=DELTA, shift=SHIFT, vertical=not a.no_vertical)
            row = dict(step=meta["step"], pair=f"{L}-{H}", module=mod, M=M, d=d, r=r, scale=sc.item(),
                       mle_iters=its, gains=gains(ll), whitened=whit, directional=dirr, sec_dir=round(td, 1),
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
    files = sorted(f for f in glob.glob(os.path.join(dd, "*.json")) if not os.path.basename(f).startswith(("klcheck", "w_", "n_")))
    R = [json.load(open(f)) for f in files]
    L = []
    w = L.append
    w(__doc__.split("Usage:")[0].strip().replace("\n\n", "\n"))
    w("")
    for f in sorted(glob.glob(os.path.join(dd, "klcheck*.json"))):
        K = json.load(open(f))
        w("TABLE 0 (consistency with the dense-KL fit, " + os.path.basename(f) + "). Within-layer Q = I models "
          "Cov(vec G) = I_r ⊗ cM on dside_kl_fit's accumulators (" + ", ".join(os.path.basename(x) for x in
          K["args"]["kl_check"].split(",")) + "; per block, fit on one microbatch parity, test on the other, "
          "averaged over 2 folds x blocks). M: diag = diag T̃_fit, nys = checkpoint Nyström metric, T = T̃_fit (damped "
          "B128 truth of the fit half), mb = damped microbatch scatter of the fit half (the Ponly MLE). Gains over diag, "
          "nats per microbatch: ll_opt = held-out log-lik at the test-optimal scale c (identity: = -r ΔKL(S̄_test‖M), "
          "S̄ = per-column microbatch second moment), ll_fit = scale fit on the fit half, klB = -r ΔKL(T̃_test‖M) "
          "(B128 truth of the test half, damped), klD = -r ΔKL from results/dside_kl_fit (T̃ on all M, in-sample; "
          "T-self KL = 0). ratio = ll_fit / klD.")
        w(f"{'L':>3} {'mod':>5} {'M':>4} | {'ll_opt':>10} {'ll_fit':>10} {'klB':>10} {'klD':>10} | {'ratio':>6}")
        for x in K["rows"]:
            for n in ("nys", "T", "mb"):
                v = x[n]
                rat = v["ll_fit"] / v["klD"] if v["klD"] == v["klD"] and v["klD"] != 0 else float("nan")
                w(f"{x['layer']:>3} {x['module'][:4]:>5} {n:>4} | {v['ll_opt']:10.0f} {v['ll_fit']:10.0f} "
                  f"{v['klB']:10.0f} {v['klD']:10.0f} | {rat:6.2f}")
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
    w("TABLE 1b (two-stage, per-layer whitening first). Z_X = W_X G_X, W_X = P_X^-1/2 with P_X the damped one-sided MLE "
      "of the fit half (own) or the checkpoint's Nyström metric (nys); on [Z_L | Z_L+1]: c'-b' = full Q̃ minus "
      "blockdiag(Q_L, Q_L+1), d side I (I) or a refit shared S' (S). nats per microbatch ± bootstrap SE; frac = "
      "(c'-b')/kron-dP of the same data block (TABLE 1); *0 = i+32 null. Sources: w_*.json (or the whitened field).")
    keys = ("I_own", "S_own", "I_nys", "S_nys")
    w(f"{'file':>17} {'pair':>6} {'mod':>5} | " + " ".join(f"{'c-b ' + k:>15} {'null':>6} {'frac':>6}" for k in keys))
    main = {(os.path.basename(f)[:-5], x["pair"], x["module"]): x for f, r in zip(files, R) for x in r["rows"]}
    wfiles = sorted(glob.glob(os.path.join(dd, "w_*.json")))
    src = [(os.path.basename(f)[2:-5], x) for f in wfiles for x in json.load(open(f))["rows"]]
    have = {(t, x["pair"], x["module"]) for t, x in src}
    src += [(t, x) for (t, p_, m_), x in main.items() if "whitened" in x and (t, p_, m_) not in have]
    for t, x in src:
        W = x["whitened"]
        ref = main.get((t, x["pair"], x["module"]))
        den = ref["gains"]["kron-dP"]["mean"] if ref else float("nan")
        cells = []
        for k in keys:
            g, g0 = W["c'-b'" + k], W["c'-b'" + k + "0"]
            cells.append(f"{g['mean']:8.1f}±{g['se']:5.1f} {g0['mean']:6.1f} {g['mean'] / den:6.4f}")
        w(f"{t:>17} {x['pair']:>6} {x['module'][:4]:>5} | " + " ".join(cells))
    w("")
    nfiles = sorted(glob.glob(os.path.join(dd, "n_*.json")))
    if nfiles:
        w("TABLE 5 (scale-normalized, coordinator addition). N1: g_X,i / ‖g_X,i‖_F per layer; N2: both layers' g_i / "
          "sqrt(‖g_L,i‖² + ‖g_L+1,i‖²) (removes the shared per-microbatch loudness, keeps the relative layer scale); "
          "raw = unnormalized. CKA = unbiased linear CKA of per-microbatch vec(g) (cross_layer_fit.rv, offdiag), sh = i+32 "
          "null, far = layer 8 away (normalized with its own pair scale). c-b, c0-b0 (null), kron-dP, frac_P as TABLE 1 "
          "and c'-b' (own whitening, d side I / S') as TABLE 1b, all recomputed on the normalized data; frac' = "
          "c'-b' I_own / kron-dP. corr = median per-direction energy correlation (TABLE 4 (ii)) on normalized data, "
          "families eig / rand, mean1 = the first static-mean direction, sh = i+32 null (eig median), far = far-layer "
          "median (eig). Whole-matrix energy is constant after normalization and not reported.")
        w(f"{'file':>17} {'pair':>6} {'mod':>5} {'nm':>3} | {'CKA':>6} {'sh':>6} {'far':>6} | {'c-b':>8} {'c0-b0':>7} "
          f"{'kron-dP':>9} {'frac_P':>7} | {'cbI_own':>8} {'cbS_own':>8} {'frac_I':>7} | {'eig':>6} {'rand':>6} "
          f"{'mean1':>6} {'sh':>6} {'far':>6}")
        for f in nfiles:
            for x in json.load(open(f))["rows"]:
                rc = x["raw_cka"]
                w(f"{os.path.basename(f)[2:-5]:>17} {x['pair']:>6} {x['module'][:4]:>5} {'raw':>3} | {rc['cka']:6.3f} "
                  f"{rc['cka_shift']:6.3f} {rc['cka_far']:6.3f} |")
                for nm, o in x["normalized"].items():
                    g, W, D = o["gains"], o["whitened"], o["directional"]
                    wI, wS = W["c'-b'I_own"]["mean"], W["c'-b'S_own"]["mean"]
                    med = lambda k: D[k]["corr"]["med"] if k in D and "corr" in D[k] else float("nan")
                    w(f"{'':>17} {x['pair']:>6} {x['module'][:4]:>5} {nm:>3} | {o['cka']:6.3f} {o['cka_shift']:6.3f} "
                      f"{o['cka_far']:6.3f} | {g['c-b']['mean']:8.1f} {g['c0-b0']['mean']:7.1f} {g['kron-dP']['mean']:9.1f} "
                      f"{o['frac_P']:7.4f} | {wI:8.1f} {wS:8.1f} "
                      f"{wI / g['kron-dP']['mean']:7.4f} | {med('adj|eig'):6.3f} "
                      f"{med('adj|rand'):6.3f} {D['adj|mean']['corr']['vals'][0]:6.3f} "
                      f"{D['adj|eig']['corr_shift']['med']:6.3f} {med('far|eig'):6.3f}")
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
    ap.add_argument("--whiten_only", action="store_true", help="only the two-stage whitened models (pair_ll_whitened)")
    ap.add_argument("--norm", action="store_true", help="also the scale-normalized (N1, N2) CKA / directional / C rows")
    ap.add_argument("--out")
    ap.add_argument("--summarize", default="")
    ap.add_argument("--kl_check", default="", help="comma list of dside_kl_fit accumulators (same step)")
    ap.add_argument("--dside_json", default="results/dside_kl_fit/step1125.json")
    ap.add_argument("--pairs", default="3-4,11-12", help="two adjacent layer pairs L-H (Qwen2.5-1.5B: 3-4,23-24)")
    a = ap.parse_args()
    global PAIRS, FAR
    PAIRS = tuple(tuple(int(x) for x in p.split("-")) for p in a.pairs.split(","))
    assert len(PAIRS) == 2 and all(H == L + 1 for L, H in PAIRS), PAIRS
    FAR = far_of(PAIRS)
    if a.summarize:
        return summarize(a.summarize)
    if a.kl_check:
        rows = kl_check(a.kl_check.split(","), a.dside_json)
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        json.dump(dict(args=vars(a), git_commit=commit, rows=rows), open(a.out, "w"), indent=1)
        return
    run(a, time.time())


if __name__ == "__main__":
    main()
