"""How close is polon's d-side metric to the best diagonal + rank-k metric held fixed over its 200-step refresh window?

Inputs: momenta recorded every 10 steps over the window from a checkpoint (staleness_maware.py --save_moms, which also
stores polon's metric at the window start and the metric it actually applied at each recorded offset) and the truth
accumulators of that checkpoint. Per module side (lora_playground.metric_oracle.score_side):
  reference  dense step with T = ca T_truth + cb I, damped as the step's diagonal (D = ca q + cb, as fullmetric_step
             --matched), held fixed over the window (only the momentum moves)
  diag       D alone;  polon  polon's D, U, K at the window start, held fixed;  polon_live  what polon applied
  eig        exact KL-selected eigenpairs of D^-1/2 T D^-1/2;  eigtop  the k largest
  oracle_b   U, K fitted to the TRAIN momenta (even offsets), scored on the TEST momenta (odd offsets)
  oracle_a   U, K fitted to synthetic momenta G T^1/2 (uses T only), scored on the real TEST momenta
  bound      lower bound for any metric with diagonal part D and a rank-k correction
Score: mean 1 - cos(Δ, Δ_ref) over the split; h = (polon - oracle) / (diag - oracle) on test.

    python scripts/diag/oracle_window.py --moms m.pt --acc a.pt[,b.pt] --out <json> [--iters 300 --synthetic 10]
"""
import argparse
import json
import os
import sys
import time

import torch

from lora_playground.metric_oracle import score_side

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge  # noqa: E402
from head_block_score import truth  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", required=True)
    ap.add_argument("--acc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--synthetic", type=int, default=10)
    ap.add_argument("--free_diag", action="store_true")
    ap.add_argument("--only", default="", help="comma list of '<layer>.<module>.<side>' to score (default all)")
    a = ap.parse_args()
    t0 = time.time()
    dev, dt = torch.device("cuda"), torch.float32
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    moms, fixed, names, Dlive, live = mm["moms"], mm["fixed"], mm["names"], mm.get("Dlive"), mm.get("live")
    pays = [torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")]
    pay = merge(pays) if len(pays) > 1 else pays[0]
    offs = sorted({o for o, _, _ in moms})
    # the momentum at offset 0 was stepped with the metric before the checkpoint's refresh: the window is offs[1:]
    # (start the window at a refresh: step0 % refresh_every == 0, checked below via polon's recorded U versions)
    win = offs[1:]
    tr_offs, te_offs = win[0::2], win[1::2]
    only = set(a.only.split(",")) if a.only else None
    gen = torch.Generator(device=dev).manual_seed(0)
    rows = []
    for i, (L, mod) in sorted(names.items()):
        for side in "AB":
            if only and f"{L}.{mod}.{side}" not in only:
                continue
            ts = time.time()
            f = fixed[(i, side)]
            if live is not None:   # polon's U, K must be constant over the window: a refresh may land only at its end
                ch = [v[0] for v in live[(i, side)][1:]]
                assert all(o >= win[-1] for o in ch), f"polon refreshed inside the window at offsets {ch}"
            D, q, U, K = (f[x].to(dev) for x in ("D", "q", "U", "K"))
            T, _ = truth(pay, i, side, dev)
            A_ = torch.stack([q, torch.ones_like(q)], 1)
            ca, cb = torch.linalg.lstsq(A_, D.unsqueeze(1)).solution.squeeze(1).tolist()
            Tt = (ca * T.double() + cb * torch.eye(D.numel(), dtype=torch.float64, device=dev)).to(dt)
            Mtr = torch.stack([moms[(o, i, side)] for o in tr_offs]).to(dev, dt)
            Mte = torch.stack([moms[(o, i, side)] for o in te_offs]).to(dev, dt)
            lv = None
            if live is not None:
                lv = []
                for o in te_offs:
                    _, Ul, Kl = [v for v in live[(i, side)] if v[0] <= o][-1]
                    lv.append((Dlive[(o, i, side)][0].to(dev, dt), Ul.to(dev, dt), Kl.to(dev, dt)))
            out = score_side(Tt, D.to(dt), U.to(dt), K.to(dt), Mtr, Mte, iters=a.iters, lr=a.lr,
                             synthetic=a.synthetic, gen=gen, free_diag=a.free_diag, live=lv)
            out.update(layer=L, module=mod, side=side, n_train=len(tr_offs), n_test=len(te_offs),
                       refreshes=[v[0] for v in live[(i, side)]] if live is not None else None,
                       sec=round(time.time() - ts, 1))
            rows.append(out)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()
                              if not isinstance(v, dict)}), flush=True)
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            json.dump(dict(moms=a.moms, acc=a.acc, iters=a.iters, lr=a.lr, synthetic=a.synthetic,
                           free_diag=a.free_diag, train_offsets=tr_offs, test_offsets=te_offs, rows=rows),
                      open(a.out, "w"), indent=1)
    print(f"ORACLE_WINDOW_OK rows {len(rows)} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
