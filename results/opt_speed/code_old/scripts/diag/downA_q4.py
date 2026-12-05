"""down_A Q4: is the headroom of d = E[w h hᵀ] carried by a channel subset (gated vs near-linear channels)?

Per channel i: on_i = P(g_i > 0) (gate pre-activation positive) from the downA_structure gather of the fit rows.
Models (fit block statistics, D/R choice on T̃_fit, scored on the other block; u_ = + rank-256 correction on T̃_fit):
  sub_<sel><s> = d restricted to S×S (dense) + diag(d) elsewhere, |S| = s, S chosen by
     gated   = the s channels with the lowest on_i (gate mostly off: strongly nonlinear)
     linear  = the s channels with the highest on_i (gate mostly on)
     mid     = the s channels with on_i closest to 0.5
     dmass   = the s channels with the largest d-row correlation mass Σ_j corr(d)_ij²
     rand    = random s channels (control)
  stored numbers: s² + d.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from downA_structure import ACC, kl_fit_choose, load_blocks, pair_index, u_correct  # noqa: E402
from mlp_wide_structure import truth_block  # noqa: E402
from structure_kl import damp, logdet, lowrank  # noqa: E402


def main():
    from head_tail import kl_best_scale
    from metric_vs_truth import used_dense
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", default=ACC)
    ap.add_argument("--gathers", required=True, help="downA_structure gathers, one inside each dside block")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--sizes", default="1024,2048")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    t0 = time.time()
    ps = load_blocks(a.acc)
    meta = ps[0]["meta"]
    delta = meta["delta"]
    L = a.layer
    i = pair_index(meta, L)
    Nys = used_dense(*(x.to(dev).double() for x in ps[0]["used"][f"{i}|A"]))
    span = lambda p: (p["meta"]["data_start"], p["meta"]["data_start"] + p["meta"]["N"] * p["meta"]["rows_per_draw"])
    res = {"layer": L, "folds": [], "stored": {}}
    d = 8192
    for gf in a.gathers.split(","):
        gb = torch.load(gf, weights_only=False, mmap=True)
        s0 = gb["meta"]["data_start"]
        pf = next(j for j, p in enumerate(ps) if span(p)[0] <= s0 < span(p)[1])
        psc = 1 - pf
        Tf = damp(truth_block(ps[pf], i, "A", dev), delta)
        Ts = damp(truth_block(ps[psc], i, "A", dev), delta)
        ldf, lds = logdet(Tf), logdet(Ts)
        sc = lambda M: kl_best_scale(Ts, M, lds)
        dd = ps[pf]["acc"][f"{i}|Sw"].to(dev).double() / ps[pf]["meta"]["tokens_per_module"]
        dd = 0.5 * (dd + dd.T)
        on = (gb["acc"][f"{L}|on"] / gb["acc"][f"{L}|n"]).to(dev)
        q = dd.diagonal().rsqrt()
        cmass = (q[:, None] * dd * q[None, :]).square().sum(1)
        gen = torch.Generator(device="cpu").manual_seed(0)
        sel = {"gated": lambda s: on.argsort()[:s], "linear": lambda s: on.argsort(descending=True)[:s],
               "mid": lambda s: (on - 0.5).abs().argsort()[:s], "dmass": lambda s: cmass.argsort(descending=True)[:s],
               "rand": lambda s: torch.randperm(d, generator=gen)[:s].to(dev)}
        kl, how = {"nys": sc(Nys)}, {}
        # generic reference at matched memory: diag + rank-k of the fit-half truth (the Nystrom limit at rank k)
        for k in (256, 384, 512, 640, 768):
            kl[f"orc{k}"] = sc(lowrank(Tf, k))
            res["stored"][f"orc{k}"] = d + k * d
        for s in [int(x) for x in a.sizes.split(",")]:
            for nm, f in sel.items():
                S = f(s)
                m = torch.zeros(d, dtype=torch.bool, device=dev)
                m[S] = True
                X = torch.where(m[:, None] & m[None, :], dd, torch.zeros_like(dd)) + torch.diag(dd.diagonal() * (~m))
                Mx, how[f"sub_{nm}{s}"] = kl_fit_choose(Tf, ldf, X, delta)
                kl[f"sub_{nm}{s}"] = sc(Mx)
                kl[f"u_sub_{nm}{s}"] = sc(u_correct(Tf, Mx))
                res["stored"][f"sub_{nm}{s}"] = s * s + d
                res["stored"][f"u_sub_{nm}{s}"] = s * s + d + 256 * d
                print(json.dumps({"L": L, "fold": pf, "m": f"sub_{nm}{s}", "kl": round(kl[f"sub_{nm}{s}"], 1),
                                  "u": round(kl[f"u_sub_{nm}{s}"], 1), "on_mean_S": on[S].mean().item(),
                                  "sec": round(time.time() - t0, 1)}), flush=True)
        oq = on.quantile(torch.tensor([0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99], device=dev, dtype=on.dtype)).tolist()
        res["folds"].append(dict(fit=pf, score=psc, kl=kl, how=how, on_frac_q=oq))
        del Tf, Ts, dd
        torch.cuda.empty_cache()
    res["kl"] = {k: sum(f["kl"][k] for f in res["folds"]) / len(res["folds"]) for k in res["folds"][0]["kl"]}
    res["ratio"] = {k: v / res["kl"]["nys"] for k, v in res["kl"].items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "ratio": {k: round(v, 3) for k, v in sorted(res["ratio"].items())}}), flush=True)


if __name__ == "__main__":
    main()
