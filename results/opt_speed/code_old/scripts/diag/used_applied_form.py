"""Rewrite the stored Nystrom state ("used": (D, U, K)) of dside_kl_fit accumulator payloads into the applied form
(metric_vs_truth.applied_form: orthonormal U', K' with I + U'(K'-1)U'ᵀ = X^-2, X the step's whitening operator), with K
read exactly from the checkpoint (lrK_*). In place; records meta["used_form"] = "applied64" (float64 U', K').

Usage: python scripts/diag/used_applied_form.py --ckpt <ckpt_stepN> <acc.pt> [<acc.pt> ...]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from metric_vs_truth import applied_form  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--dry_run", action="store_true", help="report the change only, write nothing")
    a = ap.parse_args()
    from lora_playground.checkpoint import read_checkpoint
    ps = read_checkpoint(a.ckpt)["payload"]["pair_state"]
    for f in a.files:
        p = torch.load(f, weights_only=False, mmap=a.dry_run)
        if p["meta"].get("used_form") == "applied64":
            print(f, "already applied form")
            continue
        if p["meta"].get("used_form") == "applied":     # earlier float32 output: re-orthonormalize U' in float64
            for key, v in list(p["used"].items()):
                if v[2] is not None:
                    Qd, Rd = torch.linalg.qr(v[1].double())
                    p["used"][key] = (v[0], Qd * torch.sign(Rd.diagonal()), v[2].double()) + tuple(v[3:])
            p["meta"]["used_form"] = "applied64"
            torch.save(p, f + ".tmp")
            os.replace(f + ".tmp", f)
            print(f, "re-orthonormalized float32 applied form in float64")
            continue
        worst = 0.0
        for key, v in list(p["used"].items()):
            i, s = key.split("|")
            D, U, K = v[:3]
            if K is None:
                continue
            Kc = ps[int(i)][f"lrK_{s}"].float().cpu()
            assert Kc.shape == K.shape and (((Kc - K).abs() <= 1e-6 + 1e-5 * Kc.abs()) | (K == 0)).all(), key
            U2, K2 = applied_form(U, Kc)
            R1 = (U.double() * (Kc.double() - 1)) @ U.double().T
            R2 = (U2.double() * (K2.double() - 1)) @ U2.double().T
            if Kc.min() > 1e-3:
                worst = max(worst, ((R1 - R2).norm() / R1.norm()).item())
            p["used"][key] = (D, U2, K2) + tuple(v[3:])
        if a.dry_run:
            print(f, f"dry run; max rel change of U(K-1)Uᵀ on sides with K_min > 1e-3: {worst:.2e}")
            continue
        p["meta"]["used_form"] = "applied64"
        torch.save(p, f + ".tmp")
        os.replace(f + ".tmp", f)
        print(f, f"done; max rel change of U(K-1)Uᵀ on sides with K_min > 1e-3: {worst:.2e}")


if __name__ == "__main__":
    main()
