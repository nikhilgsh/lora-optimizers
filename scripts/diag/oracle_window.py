"""How close is polon's d-side metric to the best diagonal + rank-k metric held fixed over its 200-step refresh window?

Inputs: momenta recorded every 10 steps over the window from a checkpoint at a polon refresh step (staleness_maware.py
--save_moms, which also stores polon's metric at the window start and every later U, K version) and the truth
accumulators of that checkpoint. The window is the recorded offsets after 0 (the momentum at offset 0 was stepped with
the pre-refresh metric); polon's U, K are asserted constant over it. Per module side, lora_playground.metric_oracle.
score_window: reference = dense step with T = ca T_truth + cb I (damped as the step's diagonal D = ca q + cb, as
fullmetric_step --matched), held fixed over the window; candidates diag, polon, polon + its own scalar / per-coordinate
leftover level (polon_z, polon_zj), best scalar level on a grid (polon_zgrid, eigtop_zgrid; uses the truth), exact
eigenpairs (eigkl, eigtop); oracles over all diagonal + rank-k metrics: oracle_hind (fitted in-sample to the window's
momenta) and oracle_q (fitted to fresh synthetic momenta G T^1/2, scored on the window's). Score: mean 1 - cos to the
dense step; h_<cand>_<oracle> = (cand - oracle) / (diag - oracle).

    python scripts/diag/oracle_window.py --moms m.pt --acc a.pt[,b.pt] --out <json> [--layer L --iters 600]
"""
import argparse
import json
import os
import sys
import time

import torch

from lora_playground.metric_oracle import score_window

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge  # noqa: E402
from head_block_score import truth  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", required=True)
    ap.add_argument("--acc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--syn_batch", type=int, default=8, help="fresh synthetic momenta per step (Q-only oracle)")
    ap.add_argument("--syn_eval", type=int, default=16, help="fixed synthetic momenta tracking the Q-only fit")
    ap.add_argument("--layer", type=int, default=None, help="score only this layer")
    ap.add_argument("--cross", action="store_true",
                    help="cross-fit: fit / select on the first --acc file's truth, score against the second's")
    ap.add_argument("--geom", choices=("fro", "T"), default="fro", help="step-error geometry (T: tr(X T Yᵀ))")
    ap.add_argument("--ablate", action="store_true",
                    help="also fit the Q-only oracle with parts frozen: diagonal only; U, K with D fixed; K only")
    ap.add_argument("--only", default="", help="comma list of '<layer>.<module>.<side>' to score (default all)")
    a = ap.parse_args()
    t0 = time.time()
    dev, dt = torch.device("cuda"), torch.float32
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    moms, fixed, names, Dlive, live = mm["moms"], mm["fixed"], mm["names"], mm.get("Dlive"), mm.get("live")
    pays = [torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")]
    if a.cross:
        assert len(pays) == 2, "--cross needs two truth passes"
    else:
        pay = merge(pays) if len(pays) > 1 else pays[0]
    qv = (dict(diagonly=dict(free_diag=True, freeze_U=True, freeze_K=True), uk_fixD=dict(free_diag=False),
               konly=dict(free_diag=False, freeze_U=True)) if a.ablate else None)
    offs = sorted({o for o, _, _ in moms})
    # the momentum at offset 0 was stepped with the metric before the checkpoint's refresh: the window is offs[1:]
    # (start the window at a refresh: step0 % refresh_every == 0, checked below via polon's recorded U versions)
    win = offs[1:]
    only = set(a.only.split(",")) if a.only else None
    gen = torch.Generator(device=dev).manual_seed(0)
    rows = []
    for i, (L, mod) in sorted(names.items()):
        for side in "AB":
            if (only and f"{L}.{mod}.{side}" not in only) or (a.layer is not None and L != a.layer):
                continue
            ts = time.time()
            f = fixed[(i, side)]
            if live is not None:   # polon's U, K must be constant over the window: a refresh may land only at its end
                ch = [v[0] for v in live[(i, side)][1:]]
                assert all(o >= win[-1] for o in ch), f"polon refreshed inside the window at offsets {ch}"
            D, q, U, K = (f[x].to(dev) for x in ("D", "q", "U", "K"))
            A_ = torch.stack([q, torch.ones_like(q)], 1)
            ca, cb = torch.linalg.lstsq(A_, D.unsqueeze(1)).solution.squeeze(1).tolist()
            damped = lambda T_: (ca * T_.double() + cb * torch.eye(D.numel(), dtype=torch.float64, device=dev)).to(dt)
            if a.cross:
                Tt, Tev = (damped(truth(p_, i, side, dev)[0]) for p_ in pays)
            else:
                Tt, Tev = damped(truth(pay, i, side, dev)[0]), None
            Ms = torch.stack([moms[(o, i, side)] for o in win]).to(dev, dt)
            out = score_window(Tt, D.to(dt), U.to(dt), K.to(dt), Ms, iters=a.iters, lr=a.lr, syn_batch=a.syn_batch,
                               syn_eval=a.syn_eval, gen=gen, T_eval=Tev, q_variants=qv,
                               geom=a.geom)
            out.update(layer=L, module=mod, side=side, offsets=win,
                       refreshes=[v[0] for v in live[(i, side)]] if live is not None else None,
                       sec=round(time.time() - ts, 1))
            rows.append(out)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()
                              if not isinstance(v, dict)}), flush=True)
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            json.dump(dict(moms=a.moms, acc=a.acc, iters=a.iters, lr=a.lr, syn_batch=a.syn_batch, syn_eval=a.syn_eval,
                           cross=a.cross, ablate=a.ablate, geom=a.geom, rows=rows),
                      open(a.out, "w"), indent=1)
    print(f"ORACLE_WINDOW_OK rows {len(rows)} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
