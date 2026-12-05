"""Does TEON-style joint msign over adjacent layers change the LoRA step along the shared STATIC residual direction?

Context: results/cross_layer_structure (Table 4 D) found the residual-side top singular vectors of reader gradients
(q_A, gate_A) aligned across adjacent layers at 0.78-0.90, equally for unrelated batches: a static shared direction s
(activation mean / outlier dims). TEON (arXiv 2601.23261, Lemma 4.8) says: if the K stacked slices share one singular
vector on the side that is NOT concatenated, per-layer msign pushes it once per layer and joint msign once in total.

ORIENTATION. Each member as M (r x d), d = the residual side (2048): reader A factor M = g_A (r x d_in); writer B factor
M = g_Bᵀ (r x d_out). The shared residual side is the right side, so the TEON stack that shares it is the VERTICAL
stack X = [M_L; M_H] (2r x d) (for writers this is the horizontal stack [g_B,L | g_B,H] in PEFT orientation). Its
right Gram XᵀX = M_LᵀM_L + M_HᵀM_H counts s's energy once, summed; the per-layer msigns normalise it per layer.

INPUTS (pre-msign), per B128 draw:
  raw    Z = M (B128 gradient).
  recipe Z = (M D^-1/2) N, N = I + U (K^-1/2 - I) Uᵀ: the checkpoint's USED d-side metric (diag D + Nystrom U, K;
         metric_vs_truth.used_state), the order of LowRankCurvatureWhitenLoRA's one-sided step (z = lowrank_isqrt(m q),
         q = D^-1/2). Step direction W = (msign(Z) N) D^-1/2 (un-whitened), before the magnitude rule.
  mom    recipe whitening applied to the checkpoint's momentum m (one sample; Nesterov mixing omitted).
  Joint: Φ = msign([Z_L; Z_H]); W^j_L = un-whiten of Φ's block L with layer L's own metric.

MEASURES (s unit, in the residual space; means over draws):
  push = Σ_L ‖W_L s‖ (per-layer) vs Σ_L ‖W^j_L s‖ (joint); ratio rN = push_j / push_pl; rE the same with ‖·‖² (energy).
  Expected (raw, exact msign): rank-one slices sharing s (TEON Lemma 4.8): rE = 1/K = 0.5, rN = 1/√K = 0.71; no shared
  direction (row spaces orthogonal): rE = rN = 1. For full-rank r < d inputs ‖msign(M) s‖² = ‖P_row(M) s‖², so rE = 0.5
  whenever s lies in both layers' row spaces, whatever else the slices share.
  fs = ‖W s‖² / ‖W‖_F²: fraction of the step's energy along s (per-layer, mean over L). Raw exact msign: fs <= 1/r.
  fin = ‖M s‖² / ‖M‖_F²: the gradient's energy fraction along s (what msign flattens).
  After the recipe's per-pair Frobenius rule (cw_merged_fro, dA = W_A/‖W_A‖_F) only the DIRECTION of each pair's step
  survives: cosW = <W_L, W^j_L>/(‖W_L‖‖W^j_L‖) and fs_j / fs_pl.
s definitions: s_g = top right singular vector of [Ḡ_L/‖Ḡ_L‖; Ḡ_H/‖Ḡ_H‖] (Ḡ = mean raw B128 gradient over draws);
s_a = normalised mean over tokens of the residual-side vector (reader: the module input x; writer: δ = ∂L/∂ output),
averaged over the two layers after normalising each; ov = |<s_g, s_a>|; split = |<s_g(even draws), s_g(odd draws)>|.
Baselines: s_r = a fixed random unit vector; a far pair (L, L+8) in place of (L, L+1).

Usage: python scripts/diag/teon_static.py --ckpt <ckpt_stepN> --pairs 3,11 --far 3:11 --n_draws 12 --out results/teon_static/stepN.json
       python scripts/diag/teon_static.py --summarize results/teon_static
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
from nlalib.polar import msign  # noqa: E402

MODULES = (("q_proj", "A"), ("k_proj", "A"), ("v_proj", "A"), ("gate_proj", "A"), ("o_proj", "B"), ("down_proj", "B"))
EPS_REL = 1e-6   # msign Gram-eigenvalue floor (σ below 1e-3 σ_max gets gain σ/σ_floor < 1, as a finite polar iteration)
SHORT = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "gate_proj": "gate", "o_proj": "o", "down_proj": "down"}


# ── math (CPU-testable) ───────────────────────────────────────────────────────

def nmap(X, U, K):
    """X N with N = I + U (K^-1/2 - 1) Uᵀ (symmetric), X (..., r, d)."""
    if U is None:
        return X
    return X + ((X @ U) * (K.rsqrt() - 1.0)) @ U.T


def whiten(M, met):
    if met is None:
        return M
    D, U, K = met
    return nmap(M * D.rsqrt(), U, K)


def unwhiten(P, met):
    if met is None:
        return P
    D, U, K = met
    return nmap(P, U, K) * D.rsqrt()


def teon_measures(Ms, s, mets=None):
    """Ms: list of K member inputs (n, r, d) (n draws); s: (d,) unit; mets: per-member (D, U, K) or None (raw).
    Returns per-draw tensors of the per-layer and joint push along s and the direction measures (module docstring)."""
    K_ = len(Ms)
    mets = mets or [None] * K_
    Zs = [whiten(M, m) for M, m in zip(Ms, mets)]
    r = Zs[0].shape[-2]
    Wpl = [unwhiten(msign(Z, EPS_REL), m) for Z, m in zip(Zs, mets)]
    Phi = msign(torch.cat(Zs, -2), EPS_REL)
    Wj = [unwhiten(Phi[..., k * r:(k + 1) * r, :], m) for k, m in enumerate(mets)]
    nrm = lambda W: (W @ s).norm(dim=-1)                       # ‖W s‖ per draw
    fro2 = lambda W: W.square().sum((-2, -1))
    pl = torch.stack([nrm(W) for W in Wpl])                    # (K, n)
    jj = torch.stack([nrm(W) for W in Wj])
    out = dict(push_pl=pl.sum(0), push_j=jj.sum(0), en_pl=pl.square().sum(0), en_j=jj.square().sum(0),
               fs_pl=torch.stack([pl[k] ** 2 / fro2(W) for k, W in enumerate(Wpl)]).mean(0),
               fs_j=torch.stack([jj[k] ** 2 / fro2(W) for k, W in enumerate(Wj)]).mean(0),
               fin=torch.stack([(M @ s).norm(dim=-1) ** 2 / fro2(M) for M in Ms]).mean(0),
               cosW=torch.stack([(a * b).sum((-2, -1)) / (fro2(a) * fro2(b)).sqrt() for a, b in zip(Wpl, Wj)]).mean(0))
    out["rN"] = out["push_j"] / out["push_pl"]
    out["rE"] = out["en_j"] / out["en_pl"]
    out["rF"] = out["fs_j"] / out["fs_pl"]
    return out


def top_right(Ms):
    """Top right singular vector of the vertical stack of the Frobenius-normalised mean inputs."""
    X = torch.cat([M / M.norm() for M in Ms], 0).double()
    return torch.linalg.svd(X, full_matrices=False)[2][0].float()


def unit(v):
    return v / v.norm()


# ── GPU gather ───────────────────────────────────────────────────────────────

class Collector:
    """draw_cb + tap for cross_block_fit.gpu_pass: per-draw member gradients (r x d, fp32, GPU) and token sums of the
    residual-side vector (reader: input x; writer: δ)."""

    def __init__(self, keys):
        self.keys = keys                     # [(layer, module, side)]
        self.G, self.tok, self.ntok, self.bound, self.pidx = {k: [] for k in keys}, {}, {}, {}, {}

    def bind(self, m):
        for (i, side), (gk, L, mod) in m.items():
            self.bound[(i, side)] = (L, mod, side)
            self.pidx[(L, mod, side)] = i

    def __call__(self, i, side, z, e):
        key = self.bound[(i, side)]
        v = (z if side == "A" else e).sum(0)
        self.tok[key] = self.tok.get(key, 0) + v
        self.ntok[key] = self.ntok.get(key, 0) + z.shape[0]

    def draw_cb(self, n, opt, used):
        for key in self.keys:
            i, side = self.pidx[key], key[2]
            g = opt.pairs[i][0].grad if side == "A" else opt.pairs[i][1].grad.T
            self.G[key].append(g.detach().float().clone())
        if n == 0:
            self.used = {key: used[(self.pidx[key], key[2])] for key in self.keys}
        return None


def score(col, pairs, far, dev, seed=0):
    G = {k: torch.stack(v) for k, v in col.G.items()}
    n = next(iter(G.values())).shape[0]
    rows = []
    gen = torch.Generator().manual_seed(seed)
    s_rand = unit(torch.randn(2048, generator=gen)).to(dev)
    for kind, (L, H) in [("adj", (L, L + 1)) for L in pairs] + [("far", f) for f in far]:
        for mod, side in MODULES:
            kL, kH = (L, mod, side), (H, mod, side)
            if kL not in G or kH not in G:
                continue
            Ms = [G[kL], G[kH]]
            if Ms[0].shape[-1] != 2048:
                continue
            s_g = top_right([M.mean(0) for M in Ms])
            s_g0 = top_right([M[0::2].mean(0) for M in Ms])
            s_g1 = top_right([M[1::2].mean(0) for M in Ms])
            s_a = unit(unit(col.tok[kL].float()) + unit(col.tok[kH].float()) * torch.sign(
                (col.tok[kL].float() * col.tok[kH].float()).sum()))
            mets = []
            for k in (kL, kH):
                D, U, K = col.used[k][:3]
                mets.append((D.to(dev).float(), None if U is None else U.to(dev).float(),
                             None if K is None else K.to(dev).float()))
            mom = [col.used[k][4].to(dev).float() for k in (kL, kH)]
            mom = [m if side == "A" else m.T for m in mom]
            row = dict(kind=kind, L=L, H=H, module=SHORT[mod], side=side, n=n,
                       ov_ga=abs(float(s_g @ s_a)), split=abs(float(s_g0 @ s_g1)),
                       ov_g_rand=abs(float(s_g @ s_rand)))
            for sname, s in (("g", s_g), ("a", s_a), ("r", s_rand)):
                for inp, ms, mt in (("raw", Ms, None), ("rec", Ms, mets), ("mom", [m[None] for m in mom], mets)):
                    o = teon_measures(ms, s, mt)
                    for k, v in o.items():
                        row[f"{inp}_{sname}_{k}"] = float(v.mean())
            rows.append(row)
            print(json.dumps({"event": "row", **{k: row[k] for k in ("kind", "L", "H", "module")},
                              "rec_g_rE": round(row["rec_g_rE"], 3), "rec_g_fs_pl": row["rec_g_fs_pl"]}), flush=True)
    return rows


# ── summary ──────────────────────────────────────────────────────────────────

def summarize(d):
    files = sorted(glob.glob(os.path.join(d, "step*.json")))
    lines = [__doc__.split("Usage:")[0].strip(), "", "Runs:"]
    tabs = []
    for f in files:
        R = json.load(open(f))
        m = R["meta"]
        lines.append(f"  {os.path.basename(f)}: ckpt step {m['step']}, {R['args']['n_draws']} B128 draws from row "
                     f"{m['data_start']}, hook-sum vs .grad {m['hook_relerr']:.1e}, git {R['git_commit'][:8]}, "
                     f"{R['seconds']:.0f} s")
        hdr = (f"{'step':>5} {'kind':>4} {'pair':>6} {'mod':>5} | {'ov_ga':>5} {'split':>5} | "
               f"{'fin_g':>6} | {'raw rE':>6} {'rN':>5} {'fs_pl':>7} | {'rec rE':>6} {'rN':>5} {'fs_pl':>7} {'rF':>5} "
               f"{'cosW':>5} | {'mom rE':>6} {'fs_pl':>7} | {'s_a rec rE':>10} {'fs_pl':>7} | {'s_r rec rE':>10} {'fs_pl':>7}")
        tab = [hdr]
        for r in R["rows"]:
            tab.append(f"{m['step']:>5} {r['kind']:>4} {r['L']:>2},{r['H']:<3} {r['module']:>5} | {r['ov_ga']:5.2f} "
                       f"{r['split']:5.2f} | {r['raw_g_fin']:6.3f} | {r['raw_g_rE']:6.3f} {r['raw_g_rN']:5.3f} "
                       f"{r['raw_g_fs_pl']:7.4f} | {r['rec_g_rE']:6.3f} {r['rec_g_rN']:5.3f} {r['rec_g_fs_pl']:7.4f} "
                       f"{r['rec_g_rF']:5.3f} {r['rec_g_cosW']:5.3f} | {r['mom_g_rE']:6.3f} {r['mom_g_fs_pl']:7.4f} | "
                       f"{r['rec_a_rE']:10.3f} {r['rec_a_fs_pl']:7.4f} | {r['rec_r_rE']:10.3f} {r['rec_r_fs_pl']:7.4f}")
        tabs.append("\n".join(tab))
        rng = lambda key, kind, side: "%.4g-%.4g" % (min(r[key] for r in R["rows"] if r["kind"] == kind and r["side"] == side),
                                                   max(r[key] for r in R["rows"] if r["kind"] == kind and r["side"] == side))
        for kind in ("adj", "far"):
            for side, nm in (("A", "readers"), ("B", "writers")):
                lines.append(f"  step {m['step']} {kind} {nm}: raw rE {rng('raw_g_rE', kind, side)}, rec rE "
                             f"{rng('rec_g_rE', kind, side)}, rec fs_pl {rng('rec_g_fs_pl', kind, side)} (random s "
                             f"{rng('rec_r_fs_pl', kind, side)}), cosW {rng('rec_g_cosW', kind, side)}, fin "
                             f"{rng('raw_g_fin', kind, side)}")
    lines += ["", "VERDICT RULE (stated before the run): material iff rec rE <= 0.8 AND rec fs_pl >= 0.05."]
    lines += ["", "Columns: s = s_g unless headed s_a / s_r; raw / rec(ipe) / mom(entum) inputs; rE = joint/per-layer "
              "energy push along s, rN = the same for Σ‖W s‖, fs_pl = per-layer step energy fraction along s, "
              "rF = fs_j/fs_pl (survives the per-pair Frobenius rule), cosW = cosine of per-pair steps joint vs "
              "per-layer, fin_g = raw gradient energy fraction along s_g.", ""] + tabs
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--pairs", default="3,11")
    ap.add_argument("--far", default="3:11", help="comma list L:H of non-adjacent baseline pairs")
    ap.add_argument("--n_draws", type=int, default=12)
    ap.add_argument("--data_offset", type=int, default=300_000)
    ap.add_argument("--out")
    ap.add_argument("--summarize", default="")
    a = ap.parse_args()
    if a.summarize:
        txt = summarize(a.summarize)
        open(os.path.join(a.summarize, "summary.txt"), "w").write(txt)
        print(txt)
        return
    from cross_block_fit import gpu_pass
    t0 = time.time()
    pairs = [int(x) for x in a.pairs.split(",")]
    far = [tuple(int(y) for y in x.split(":")) for x in a.far.split(",") if x]
    layers = sorted({L for p in pairs for L in (p, p + 1)} | {L for f in far for L in f})
    keys = [(L, mod, side) for L in layers for mod, side in MODULES]
    col = Collector(keys)
    spec = {f"{L}|{mod}|{side}": [(L, mod, side)] for L, mod, side in keys}
    a.acc_out = ""
    pay = gpu_pass(a, t0, spec=spec, tap=col, draw_cb=col.draw_cb)
    rows = score(col, pairs, far, torch.device("cuda"))
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = {k: pay["meta"][k] for k in ("step", "N", "M", "hook_relerr", "data_start", "command")}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), meta=meta, git_commit=git, seconds=time.time() - t0, rows=rows),
              open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "sec": time.time() - t0}), flush=True)


if __name__ == "__main__":
    main()
