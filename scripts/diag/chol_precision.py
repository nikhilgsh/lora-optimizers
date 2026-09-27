"""Can the frozen metric's Cholesky factor be stored in low precision?

Q = damped dense metric (structure_kl.damp) from a kl-rotdiag-polar-lora
checkpoint, L = chol(Q) in float32. Store L in {bf16, fp16, fp8 e4m3} (a plain
cast, or fp8 with a per-row scale), upcast to float32, and score Q̂ = L̃ L̃ᵀ:
closed = 1 - KL/KL_diag, and lambda_max / lambda_min of the relative spectrum
(structured_rotation.tails). Also the relative error of the solve the step uses,
||Q̂⁻¹ Mᵀ - Q⁻¹ Mᵀ|| / ||Q⁻¹ Mᵀ||, with M the checkpoint's momentum mapped to
original coordinates (A side: M_A = m_A R_Aᵀ).
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from structure_kl import damp, logdet  # noqa: E402
from structured_rotation import tails  # noqa: E402
from head_tail import kl_best_scale  # noqa: E402

MODS = ["q", "k", "v", "o", "gate", "up", "down"]


def store(L, fmt):
    if fmt == "fp32":
        return L
    if fmt == "fp8_rowscale":
        s = L.abs().amax(1, keepdim=True).clamp_min(1e-30) / 448.0
        return (L / s).to(torch.float8_e4m3fn).float() * s
    dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp8": torch.float8_e4m3fn}[fmt]
    return L.to(dt).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pairs", default="0,2,4,6,49,51")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device(a.device)
    ps = torch.load(os.path.join(a.ckpt, "optimizer.pt"), map_location="cpu",
                    weights_only=False, mmap=True)["pair_state"]
    rows = []
    for i in [int(x) for x in a.pairs.split(",")]:
        st = ps[i]
        for side in ("A", "B"):
            Q = damp(st[f"Cd_{side}"].to(dev).float(), a.delta)
            d = Q.shape[0]
            ldQ = logdet(Q)
            L = torch.linalg.cholesky(Q)
            R = st[f"R_{side}"].to(dev).float()
            m = st[f"m_{side}"].to(dev).float()
            Mt = (m @ R.T).T if side == "A" else R @ m                 # d x r
            Z = torch.cholesky_solve(Mt, L)
            kd = kl_best_scale(Q, torch.diag(Q.diagonal()), ldQ)
            row = {"pair": i, "module": MODS[i % 7], "side": side, "d": d}
            for fmt in ("fp32", "bf16", "fp16", "fp8", "fp8_rowscale"):
                Lt = torch.tril(store(L, fmt))
                if not torch.isfinite(Lt).all() or (Lt.diagonal() <= 0).any():
                    row[f"{fmt}_closed"] = float("nan"); continue
                S = Lt @ Lt.T
                row[f"{fmt}_closed"] = 1 - kl_best_scale(Q, S, ldQ) / kd
                row[f"{fmt}_hi"], row[f"{fmt}_lo"] = tails(Q, 0.5 * (S + S.T))
                row[f"{fmt}_solve_err"] = ((torch.cholesky_solve(Mt, Lt) - Z).norm() / Z.norm()).item()
            rows.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
