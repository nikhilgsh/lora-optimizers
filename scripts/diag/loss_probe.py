"""One-step held-out loss probe: which step geometry (Frobenius or T-weighted) predicts the loss decrease of a d-side
metric's step?

At a checkpoint of a one-sided kl-lowrank-polar-lora run, for each candidate metric (lora_playground.metric_oracle.
candidate_forms, plus the dense truth metric) build its polar step Δ_s = msign(G_s Q̂_s^-1/2) Q̂_s^-1/2 on every module
side s of the truth layers (both factors of every pair), apply W <- W - α Δ jointly, and measure the held-out loss at a
line search of α (golden section on log α). Direction G_s: the real momentum at the checkpoint ("mom") or the truth
passes' mean gradient ("gbar").
Predictions per candidate (quadratic model with block Hessian H_s, best scale): dec_H = (Σ_s <ḡ_s, Δ_s>)² /
(2 Σ_s ‖Δ_s‖²_{H_s}), with H = T (T-weighted) or H = I (Frobenius), ḡ = the truth mean gradient. Reported: measured best
decrease per candidate and direction, the two predictions, and the candidates' window errors J_fro / J_T.

    python scripts/diag/loss_probe.py --ckpt <ckpt> --moms m.pt --acc a.pt,b.pt --out <json>
"""
import argparse
import json
import math
import os
import sys
import time

import torch

from lora_playground.metric_oracle import candidate_forms, cos_err, dense_step, lowrank_step, sym_pow

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import load_frozen, merge  # noqa: E402
from head_block_score import truth  # noqa: E402


def eval_loader(ra, n_docs):
    from torch.utils.data import Subset

    from lora_playground.train import build_loaders, load_datasets
    tok, tr, ev, _ = load_datasets(ra)
    ev = Subset(ev, range(min(n_docs, len(ev))))
    _, dl, _ = build_loaders(ra, tr, ev, tok, device=torch.device("cuda"), use_bf16=True, world_size=1, rank=0)
    return dl


@torch.no_grad()
def heldout(model, dl, dev):
    from lora_playground.train import evaluate
    return float(evaluate(model, dl, dev))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--moms", required=True)
    ap.add_argument("--acc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_docs", type=int, default=512)
    ap.add_argument("--dirs", default="gbar,mom")
    ap.add_argument("--evals", type=int, default=7, help="loss evaluations per (candidate, direction) line search")
    ap.add_argument("--alphas", default="0.03,0.1,0.3,1,3", help="coarse step-size grid (log-spaced); the minimum must be interior")
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda")
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    moms, fixed, names = mm["moms"], mm["fixed"], mm["names"]
    pays = [torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")]
    pay = merge(pays)
    layers = sorted({L for L, _ in names.values()})
    fz = load_frozen(a.ckpt, layers, dev)
    opt, bare, model, ra = fz["opt"], fz["bare"], fz["model"], fz["ra"]
    assert int(opt.pair_state[0]["step"]) == mm["step0"], (opt.pair_state[0]["step"], mm["step0"])
    dl = eval_loader(ra, a.n_docs)
    win = sorted({o for o, _, _ in moms})[1:]
    # per side: candidates' (ds, U, K), the truth T (damped as D), directions, window errors
    sides = {}
    for i, (L, mod) in sorted(names.items()):
        for side in "AB":
            f = fixed[(i, side)]
            D, q, U, K = (f[x].to(dev) for x in ("D", "q", "U", "K"))
            A_ = torch.stack([q, torch.ones_like(q)], 1)
            ca, cb = torch.linalg.lstsq(A_, D.unsqueeze(1)).solution.squeeze(1).tolist()
            Tr, Sbar = truth(pay, i, side, dev)
            T = (ca * Tr + cb * torch.eye(D.numel(), dtype=torch.float64, device=dev)).float()
            Ms = torch.stack([moms[(o, i, side)] for o in win]).to(dev).float()
            Tis = sym_pow(T, -0.5)
            refs = dense_step(Ms, Tis)
            forms, _, not_pd, _, _ = candidate_forms(T, D.float(), U.float(), K.float(), Ms, refs)
            gbar = Sbar.float() if side == "A" else Sbar.float()
            gbar = gbar if gbar.shape == Ms.shape[1:] else gbar.T
            assert gbar.shape == Ms.shape[1:], (gbar.shape, Ms.shape)
            mom = moms[(0, i, side)].to(dev).float()
            J = {n: dict(fro=cos_err(lowrank_step(Ms, *fm), refs).mean().item(),
                         T=cos_err(lowrank_step(Ms, *fm), refs, T).mean().item()) for n, fm in forms.items()}
            J["dense"] = dict(fro=0.0, T=0.0)
            sides[(i, side)] = dict(forms=forms, T=T, Tis=Tis, gbar=gbar, mom=mom, J=J, not_pd=not_pd)
    cands = [n for n in sides[next(iter(sides))]["forms"] if all(n in s["forms"] for s in sides.values())] + ["dense"]
    pairs = {i: opt.pairs[i] for i, _ in sides}       # (A param, B param)
    for (i, side), s in sides.items():                  # orientation: A (r x d_in) = Δ_A; B (d_out x r) = Δ_Bᵀ
        want = pairs[i][0].shape if side == "A" else pairs[i][1].shape[::-1]
        assert tuple(s["mom"].shape) == tuple(want), (i, side, s["mom"].shape, want)

    def steps(cand, direction):
        out = {}
        for (i, side), s in sides.items():
            G = s[direction]
            out[(i, side)] = dense_step(G[None], s["Tis"])[0] if cand == "dense" else lowrank_step(G[None], *s["forms"][cand])[0]
        return out

    def apply(st, alpha):
        for (i, side), Dl in st.items():
            A, B = pairs[i][0], pairs[i][1]
            if side == "A":
                A.data.add_(Dl.to(A.dtype), alpha=-alpha)
            else:
                B.data.add_(Dl.T.to(B.dtype), alpha=-alpha)

    base_params = {i: (p[0].data.clone(), p[1].data.clone()) for i, p in pairs.items()}

    def restore():
        for i, (Ad, Bd) in base_params.items():
            pairs[i][0].data.copy_(Ad)
            pairs[i][1].data.copy_(Bd)

    L0 = heldout(model, dl, dev)
    print(json.dumps(dict(event="base", loss=L0, sec=round(time.time() - t0))), flush=True)
    res = {}
    for direction in a.dirs.split(","):
        for cand in cands:
            st = steps(cand, direction)
            # normalize the joint step to unit Frobenius norm so α grids are comparable across candidates
            nrm = math.sqrt(sum((v.float() ** 2).sum().item() for v in st.values()))
            st = {k: v / nrm for k, v in st.items()}
            # predictions with the truth mean gradient (quadratic model, best scale)
            gd = sum((sides[k]["gbar"] * v).sum().item() for k, v in st.items())
            pT = gd ** 2 / (2 * sum((v @ sides[k]["T"] * v).sum().item() for k, v in st.items()))
            pF = gd ** 2 / 2
            cache = {}

            def loss_at(la):
                if la not in cache:
                    apply(st, math.exp(la))
                    cache[la] = heldout(model, dl, dev)
                    restore()
                return cache[la]
            # bracket on log α: coarse grid, then golden-section refinement
            grid = [math.log(float(x)) for x in a.alphas.split(",")]
            vals = [loss_at(g) for g in grid]
            j = min(range(len(grid)), key=lambda t: vals[t])
            lo, hi = grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]
            gr = (math.sqrt(5) - 1) / 2
            for _ in range(max(a.evals - len(grid), 0)):
                x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
                if loss_at(x1) < loss_at(x2):
                    hi = x2
                else:
                    lo = x1
            bl, bv = min(cache.items(), key=lambda t: t[1])
            Jm = {g: sum(s["J"][cand][g] for s in sides.values()) / len(sides) for g in ("fro", "T")}
            res[f"{direction}:{cand}"] = dict(direction=direction, cand=cand, best_alpha=math.exp(bl), loss=bv,
                                             dec=L0 - bv, pred_T=pT, pred_fro=pF, J_fro=Jm["fro"], J_T=Jm["T"],
                                             edge=j in (0, len(grid) - 1), curve={str(round(math.exp(k), 5)): v for k, v in sorted(cache.items())})
            print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in res[f"{direction}:{cand}"].items()
                              if k != "curve"} | dict(sec=round(time.time() - t0))), flush=True)
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            json.dump(dict(ckpt=a.ckpt, n_docs=a.n_docs, base=L0, res=res), open(a.out, "w"), indent=1)
    print(f"LOSS_PROBE_OK n {len(res)} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
