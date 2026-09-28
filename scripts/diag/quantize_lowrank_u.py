"""Offline: how much does storing kl-lowrank-polar-lora's basis U in low precision change the step?

For each sampled pair and side of a kl-lowrank-polar-lora checkpoint, form the d-side whitened
direction the optimizer applies,
    W(U) = msign(X D^-1/2 R̂^-1/2) R̂^-1/2 D^-1/2,   R̂^s = I + U (K^s - I) Uᵀ,
with X the stored momentum (m_A, or m_Bᵀ for the B side; the r x r whitening by C_B / C_A is
left out, it is the same for every arm) and D = Q / max Q + δ, and compare W(V) for a
dequantized V against W(U):  err = ||W(V) - W(U)||_F / ||W(U)||_F. Scale reference: the same
error for the diagonal-only direction (U dropped), i.e. the whole effect of the rank-k part.
"rect" re-orthonormalizes the dequantized basis, V (VᵀV)^-1/2, before use.

    python scripts/diag/quantize_lowrank_u.py --ckpt <dir>/optimizer.pt --out results/kron_headroom/quantize_u.json
"""
import argparse
import json

import torch

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR


def msign(X):
    U, _, Vh = torch.linalg.svd(X, full_matrices=False)
    return U @ Vh


def blockwise(U, bits, block=64):
    """Symmetric absmax quantization with one scale per `block` consecutive rows of each column."""
    d, k = U.shape
    pad = (-d) % block
    V = torch.cat([U, U.new_zeros(pad, k)]) if pad else U
    V = V.view(-1, block, k)
    qmax = 2 ** (bits - 1) - 1
    s = V.abs().amax(1, keepdim=True).clamp_min(1e-30) / qmax
    return ((V / s).round().clamp(-qmax, qmax) * s).view(-1, k)[:d]


def fp8(U):
    s = U.abs().amax(0, keepdim=True).clamp_min(1e-30) / 448.0
    return (U / s).to(torch.float8_e4m3fn).to(torch.float32) * s


QUANT = {
    "bf16": lambda U: U.to(torch.bfloat16).float(),
    "fp8_e4m3": fp8,
    "int8_b64": lambda U: blockwise(U, 8),
    "int4_b64": lambda U: blockwise(U, 4),
}


def rectify(V):
    w, E = torch.linalg.eigh(V.T @ V)
    return V @ ((E * w.clamp_min(1e-12).rsqrt()) @ E.T)


def direction(X, Dm, U, K):
    lr = {s: (U.unsqueeze(0), (K - 1).unsqueeze(0), (K.rsqrt() - 1).unsqueeze(0)) for s in ("A", "B")}
    z = LR._lowrank_isqrt(lr, "A", (X * Dm).unsqueeze(0))[0]
    return LR._lowrank_isqrt(lr, "A", msign(z).unsqueeze(0))[0] * Dm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pairs", default="0,3,5,6,31,34,36,55,59,62,90,111")
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ps = torch.load(a.ckpt, map_location="cpu", mmap=True, weights_only=False)["pair_state"]
    rows = []
    for i in [int(x) for x in a.pairs.split(",")]:
        st = ps[i]
        for side, dkey, X in (("A", "Q", st["m_A"]), ("B", "P", st["m_B"].T)):
            X = X.float(); U = st[f"lrU_{side}"].float(); K = st[f"lrK_{side}"].float()
            q = st[dkey].float()
            Dm = (q / q.amax() + a.delta).rsqrt()
            W = direction(X, Dm, U, K)
            nW = W.norm()
            Wd = msign(X * Dm) * Dm
            row = {"pair": i, "side": side, "d": U.shape[0], "k": U.shape[1],
                   "orth_err_exact": (U.T @ U - torch.eye(U.shape[1])).abs().max().item(),
                   "err_diag_only": ((Wd - W).norm() / nW).item()}
            for name, fn in QUANT.items():
                V = fn(U)
                row[f"err_{name}"] = ((direction(X, Dm, V, K) - W).norm() / nW).item()
                row[f"err_{name}_rect"] = ((direction(X, Dm, rectify(V), K) - W).norm() / nW).item()
            rows.append(row)
            print(json.dumps(row), flush=True)
    keys = [k for k in rows[0] if k.startswith("err_")]
    summary = {k: {"median": float(torch.tensor([r[k] for r in rows]).median()),
                   "max": max(r[k] for r in rows)} for k in keys}
    print(json.dumps({"summary": summary}, indent=1))
    json.dump({"ckpt": a.ckpt, "delta": a.delta, "rows": rows, "summary": summary}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
