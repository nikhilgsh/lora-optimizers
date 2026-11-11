"""Eigenvalue spread of the r x r matrices that whiten the PoLoRA factor steps, from a training checkpoint.

For each adapted matrix (A: r x d_in, B: d_out x r; P, Q the diagonal curvature factors in the optimizer state):
    C_B = B^T P B,  C_A = A Q A^T      (what the optimizer whitens with)
    B^T B,  A A^T                      (the same with P = Q = I)
Reported per matrix M: sqrt(lambda_max / lambda_min) and sqrt(lambda_90% / lambda_10%), i.e. the ratio of the largest
to the smallest rescaling that M^(-1/2) applies. 1 means M is a multiple of the identity and whitening by it does nothing.
Pairs are matched to adapter tensors in module definition order (q,k,v,o,gate,up,down per layer); shapes are asserted.

Usage: python scripts/analysis/whitener_spread.py <ckpt_dir> --out results/whitener_spread/<name>.json
"""
import argparse, json
import numpy as np, torch
from safetensors.torch import load_file
from lora_playground.checkpoint import load_optimizer_payload

MODS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def spread(M):
    e = torch.linalg.eigvalsh(M.double()).clamp_min(1e-300).numpy()
    return float(np.sqrt(e[-1] / e[0])), float(np.sqrt(np.quantile(e, 0.9) / np.quantile(e, 0.1)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--out", required=True); a = ap.parse_args()
    ad = load_file(f"{a.ckpt}/adapter/adapter_model.safetensors"); ps = load_optimizer_payload(a.ckpt)["pair_state"]
    n_layers = len(ps) // len(MODS); assert n_layers * len(MODS) == len(ps), len(ps)
    rows = []
    for i in range(len(ps)):
        name = f"base_model.model.model.layers.{i // len(MODS)}.{MODS[i % len(MODS)]}"
        A = ad[name + ".lora_A.weight"].float(); B = ad[name + ".lora_B.weight"].float(); st = ps[i]
        assert st["m_A"].shape == A.shape and st["m_B"].shape == B.shape, (name, st["m_A"].shape, A.shape)
        P = st["P"].float(); Q = st["Q"].float(); assert P.shape[0] == B.shape[0] and Q.shape[0] == A.shape[1]
        rows.append(dict(module=MODS[i % len(MODS)], layer=i // len(MODS),
                         C_B=spread(B.T @ (P[:, None] * B)), C_A=spread((A * Q[None]) @ A.T), BtB=spread(B.T @ B), AAt=spread(A @ A.T),
                         P=float((P.max() / P.clamp_min(1e-300).min()).sqrt()), Q=float((Q.max() / Q.clamp_min(1e-300).min()).sqrt())))
    print(f"{a.ckpt}  step {ps[0]['step']}  rank {ad[name + '.lora_A.weight'].shape[0]}  {len(rows)} matrices")
    print("median over matrices [min, max] of sqrt(max/min) | median of sqrt(90%/10%)")
    for k in ("C_B", "C_A", "BtB", "AAt"):
        x = np.array([r[k][0] for r in rows]); y = np.array([r[k][1] for r in rows])
        print(f"  {k:4s} {np.median(x):8.2f} [{x.min():.2f}, {x.max():.2f}] | {np.median(y):6.2f}")
    for k in ("P", "Q"):
        x = np.array([r[k] for r in rows]); print(f"  {k:4s} sqrt(max/min of the diagonal) median {np.median(x):.1f}")
    json.dump(dict(ckpt=a.ckpt, step=int(ps[0]["step"]), rows=rows), open(a.out, "w"))
    print(f"WHITENER_SPREAD_OK {a.out}")


if __name__ == "__main__":
    main()
