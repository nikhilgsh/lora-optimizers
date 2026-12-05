"""Is PoLoRA's equal-factor-step A/B allocation of the spectral budget efficient?

The linearized merged step is dW = B dA + dB A with ||dA||_2 = ||dB||_2 = rho, and the
spectral budget bound is ||dW||_2 <= ||B||_2 ||dA||_2 + ||A||_2 ||dB||_2. Per layer, the
held-out first-order descent per unit of the budget each branch consumes is
    e_A = -<G_ho, B dA> / (rho ||B||_2),     e_B = -<G_ho, dB A> / (rho ||A||_2),
using <G_ho, B dA> = <B^T G_ho, dA> = <g_A^ho, dA> (factor gradients, no dense G).
G_ho is the mean factor gradient over --n_heldout independent minibatches: the optimizer's
first n_heldout calls record gradients and return without stepping (so they never enter the
momentum); the next call takes one ordinary step and the branches are measured.
"""
import argparse
import json
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from magnitude_headroom import build_argv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arm", choices=["diag", "identity"], default="diag")
    ap.add_argument("--n_heldout", type=int, default=4)
    ap.add_argument("--micro_batch", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from lora_playground import optim, train
    from lora_playground.run_schema import CHECKPOINT_IDENTITY_ENV
    scratch = tempfile.mkdtemp(prefix="brbudget_")
    argv, step = build_argv(a.ckpt, a.arm, scratch, a.micro_batch)
    j = argv.index("--max_steps"); argv[j + 1] = str(step + a.n_heldout + 1)
    os.environ[CHECKPOINT_IDENTITY_ENV] = json.load(
        open(os.path.join(a.ckpt, "meta.json")))["checkpoint_identity"]
    orig_step = optim.CurvatureWhitenLoRA.step
    st = {"n": 0, "gA": None, "gB": None}

    def step_hook(self, closure=None):
        st["n"] += 1
        pairs = self.pairs
        if st["n"] <= a.n_heldout:
            st.setdefault("batches", []).append(([A.grad.detach().float().clone() for A, _ in pairs],
                                                 [B.grad.detach().float().clone() for _, B in pairs]))
            return None
        bt = st["batches"]; h = len(bt) // 2
        mean = lambda sel, k: [sum(b[k][i].double() for b in sel) / len(sel) for i in range(len(pairs))]
        gA_ho, gB_ho = mean(bt, 0), mean(bt, 1)                       # all held-out batches
        gA_h1, gB_h1, gA_h2, gB_h2 = mean(bt[:h], 0), mean(bt[:h], 1), mean(bt[h:], 0), mean(bt[h:], 1)
        A0 = [A.detach().double().clone() for A, _ in pairs]; B0 = [B.detach().double().clone() for _, B in pairs]
        orig_step(self, closure)
        rows = []
        for i, (A, B) in enumerate(pairs):
            dA = A.detach().double() - A0[i]; dB = B.detach().double() - B0[i]
            rhoA = float(torch.linalg.matrix_norm(dA, 2)); rhoB = float(torch.linalg.matrix_norm(dB, 2))
            sA = float(torch.linalg.matrix_norm(A0[i], 2)); sB = float(torch.linalg.matrix_norm(B0[i], 2))
            dec_A = -float((gA_ho[i] * dA).sum()); dec_B = -float((gB_ho[i] * dB).sum())
            half = {}
            for tag, gA_, gB_ in (("h1", gA_h1, gB_h1), ("h2", gA_h2, gB_h2)):
                half[f"e_A_{tag}"] = -float((gA_[i] * dA).sum()) / (rhoA * sB)
                half[f"e_B_{tag}"] = -float((gB_[i] * dB).sum()) / (rhoB * sA)
            rows.append(dict(pair=i, d_in=A.shape[1], d_out=B.shape[0], rho_A=rhoA, rho_B=rhoB, sigA=sA, sigB=sB,
                             dec_A=dec_A, dec_B=dec_B,
                             e_A=dec_A / (rhoA * sB), e_B=dec_B / (rhoB * sA), **half))
        q = lambda v: [float(torch.quantile(torch.tensor(v, dtype=torch.float64), p)) for p in (0.1, 0.25, 0.5, 0.75, 0.9)]
        both = [r for r in rows if r["e_A"] > 0 and r["e_B"] > 0]
        info = dict(ckpt=a.ckpt, arm=a.arm, step=step, n_heldout=a.n_heldout,
                    frac_eA_gt_eB=sum(r["e_A"] > r["e_B"] for r in rows) / len(rows),
                    log_ratio_eA_eB_quantiles=q([float(torch.tensor(r["e_A"] / r["e_B"]).log()) for r in both]),
                    n_both_descent=len(both), n_pairs=len(rows),
                    total_dec_A=sum(r["dec_A"] for r in rows), total_dec_B=sum(r["dec_B"] for r in rows),
                    rows=rows)
        json.dump(info, open(a.out, "w"))
        print(json.dumps({"event": "branch_budget_done", **{k: v for k, v in info.items() if k != "rows"}}), flush=True)
        os._exit(0)

    optim.CurvatureWhitenLoRA.step = step_hook
    sys.argv = ["train_lora.py"] + argv
    train.main()
    raise SystemExit("train.main returned early")


if __name__ == "__main__":
    main()
