"""After a one-time rebalance of the LoRA factorization, how fast does PoLoRA drift back?

Resumes a checkpoint through train.main with kl-diag-polar-lora --cw_no_diag_curv
(P = Q = I) and, with --rebalance, re-factors every pair before the first step:

    B = Q_b R_b,  Aᵀ = Q_a R_a,  R_b R_aᵀ = U S Vᵀ
    B' = Q_b U S^1/2,  A' = S^1/2 Vᵀ Q_aᵀ          (B'A' = BA, B'ᵀB' = A'A'ᵀ = S)

i.e. A' = R A, B' = B R⁻¹ with R = S^1/2 Vᵀ R_a^-ᵀ. The factor-gradient momenta
transport as gradients do, m_A' = R⁻ᵀ m_A, m_B' = m_B Rᵀ; the power-iteration
warm starts (v_sigma_*) are dropped so they cold-start; P, Q are untouched.

Every --every steps (and at step 0 before/after the rebalance) it records, per
pair: cond(A), cond(B), cond(BA), the balance gap ||BᵀB - AAᵀ||_F / ||BᵀB + AAᵀ||_F,
and the per-mode merged-step utilization of the current magnitude rule
    u_A = b_min / (||A||_2 + ||B||_2),  u_B = a_min / (||A||_2 + ||B||_2)
against the balanced value u_bal = sqrt(s_min/s_max + delta) / 2 (damped as the
optimizer damps C = BᵀB, AAᵀ: lambda_min + delta * lambda_max).
"""
import argparse
import json
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from magnitude_headroom import build_argv  # noqa: E402


@torch.no_grad()
def pair_stats(A, B, delta):
    A = A.double(); B = B.double()
    a = torch.linalg.svdvals(A); b = torch.linalg.svdvals(B)
    Rb = torch.linalg.qr(B).R; Ra = torch.linalg.qr(A.T).R
    s = torch.linalg.svdvals(Rb @ Ra.T)
    den = a[0] + b[0]
    dmin = lambda x: (x[-1] ** 2 + delta * x[0] ** 2).sqrt()
    GB, GA = B.T @ B, A @ A.T
    return dict(condA=(a[0] / a[-1]).item(), condB=(b[0] / b[-1]).item(),
                condBA=(s[0] / s[-1]).item(),
                gap=((GB - GA).norm() / (GB + GA).norm()).item(),
                uA=(dmin(b) / den).item(), uB=(dmin(a) / den).item(),
                ubal=(0.5 * (s[-1] / s[0] + delta).sqrt()).item())


@torch.no_grad()
def rebalance(A, B, st):
    A64, B64 = A.double(), B.double()
    Qb, Rb = torch.linalg.qr(B64)
    Qa, Ra = torch.linalg.qr(A64.T)
    U, S, Vh = torch.linalg.svd(Rb @ Ra.T)
    sh = S.sqrt()
    Bn = Qb @ (U * sh)
    An = (sh.unsqueeze(1) * Vh) @ Qa.T
    # R = S^1/2 Vᵀ R_a^-ᵀ;  R⁻ᵀ = S^-1/2 Vᵀ R_a;  Rᵀ = R_a^-1 V S^1/2
    RinvT = (sh.reciprocal().unsqueeze(1) * Vh) @ Ra
    RT = torch.linalg.solve_triangular(Ra, Vh.T * sh, upper=True)
    err = ((Bn @ An) - (B64 @ A64)).norm() / (B64 @ A64).norm()
    A.copy_(An.to(A.dtype)); B.copy_(Bn.to(B.dtype))
    st["m_A"].copy_((RinvT @ st["m_A"].double()).to(st["m_A"].dtype))
    st["m_B"].copy_((st["m_B"].double() @ RT).to(st["m_B"].dtype))
    for k in [k for k in st if k.startswith("v_sigma")]:
        del st[k]
    return err.item()


def summarize(rows):
    out = {}
    for k in rows[0]:
        v = torch.tensor([r[k] for r in rows])
        out[k] = [round(x, 4) for x in torch.quantile(v, torch.tensor([0.1, 0.5, 0.9], dtype=v.dtype)).tolist()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rebalance", action="store_true")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--micro_batch", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from lora_playground import optim, train
    from lora_playground.run_schema import CHECKPOINT_IDENTITY_ENV
    scratch = tempfile.mkdtemp(prefix="gaugedrift_")
    argv, step0 = build_argv(a.ckpt, "identity", scratch, a.micro_batch)
    j = argv.index("--max_steps"); argv[j + 1] = str(step0 + a.steps)
    os.environ[CHECKPOINT_IDENTITY_ENV] = json.load(
        open(os.path.join(a.ckpt, "meta.json")))["checkpoint_identity"]
    delta = float(argv[argv.index("--precond_delta") + 1])

    fh = open(a.out, "w")
    def emit(rec):
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        print(json.dumps({"event": "gauge_drift", **{k: rec[k] for k in ("k", "tag")},
                          "gap_p50": rec["stats"]["gap"][1], "uA_p50": rec["stats"]["uA"][1],
                          "ubal_p50": rec["stats"]["ubal"][1]}), flush=True)

    orig_step = optim.CurvatureWhitenLoRA.step
    calls = {"n": 0}

    def step_hook(self, closure=None):
        assert self.cw_no_diag_curv, "expected the P = Q = I arm"
        if calls["n"] == 0:
            emit(dict(k=0, tag="before", stats=summarize(
                [pair_stats(A, B, delta) for A, B in self.pairs])))
            if a.rebalance:
                errs = [rebalance(A, B, self.pair_state[i]) for i, (A, B) in enumerate(self.pairs)]
                assert max(errs) < 1e-4, max(errs)
                rec = dict(k=0, tag="after_rebalance", max_rel_err_BA=max(errs), stats=summarize(
                    [pair_stats(A, B, delta) for A, B in self.pairs]))
                assert rec["stats"]["gap"][2] < 1e-3, rec["stats"]["gap"]
                emit(rec)
        out = orig_step(self, closure)
        calls["n"] += 1
        if calls["n"] % a.every == 0:
            emit(dict(k=calls["n"], tag="step", stats=summarize(
                [pair_stats(A, B, delta) for A, B in self.pairs])))
        return out

    optim.CurvatureWhitenLoRA.step = step_hook
    sys.argv = ["train_lora.py"] + argv
    train.main()
    fh.close()
    assert calls["n"] == a.steps, (calls["n"], a.steps)
    print(json.dumps({"event": "gauge_drift_done", "steps": calls["n"], "out": a.out}), flush=True)


if __name__ == "__main__":
    main()
