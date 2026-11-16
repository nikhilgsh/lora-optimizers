"""Momentum energies vs the KL-fitted diagonals of a kl-diag PoLoRA checkpoint (CPU, no data).

Per adapted matrix (A: r x d_in, B: d_out x r; optimizer state m_A, m_B = EMA of the factor gradients, P (d_out), Q (d_in)
the KL-fitted diagonal curvature factors), four pairs (x, y) of positive vectors:

    d_in  : x_j = ||m_A[:, j]||^2   (column energies of m_A)   vs  y_j = Q_jj
    d_out : x_i = ||m_B[i, :]||^2   (row energies of m_B)      vs  y_i = P_ii
    r (A) : x_k = ||m_A[k, :]||^2   (row energies of m_A)      vs  y_k = (C_B)_kk,  C_B = B^T P B
    r (B) : x_k = ||m_B[:, k]||^2   (column energies of m_B)   vs  y_k = (C_A)_kk,  C_A = A Q A^T

Reported per matrix: corr(log x, log y) and the power p of the least-squares fit log y = p log x + c (y ~ x^p, i.e. the
diagonal read off the momentum). Under log x = log y + noise, p = corr^2. Summary: median over the matrices.
Pairs are matched to adapter tensors in module definition order (q,k,v,o,gate,up,down per layer); shapes are asserted.

Regenerate (the invariance_condition.md section 3 table was made from the e3_prescribedS cosine checkpoints, deleted
since; these are the kl-diag prescribed-S constant-schedule runs of the same model/corpus):
  python scripts/analysis/momentum_energy_diagonals.py \
      /mnt/ceph/users/nghosh/lora_ckpt/e17_long/r16_S0.036/milestones/ckpt_step9000 \
      /mnt/ceph/users/nghosh/lora_ckpt/e17_long/r256_S0.036/milestones/ckpt_step9000 \
      --out results/momentum_energy/table_e17_S0.036_step9000.json
"""
import argparse
import json

import numpy as np
import torch
from safetensors.torch import load_file

from lora_playground.checkpoint import load_optimizer_payload

MODS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
SIDES = ("d_in", "d_out", "r_A", "r_B")


def fit(x, y):
    lx, ly = np.log(x), np.log(y)
    c = float(np.corrcoef(lx, ly)[0, 1])
    p = float(np.polyfit(lx, ly, 1)[0])
    return c, p


def one(ckpt):
    ad = load_file(f"{ckpt}/adapter/adapter_model.safetensors")
    ps = load_optimizer_payload(ckpt)["pair_state"]
    assert len(ps) % len(MODS) == 0, len(ps)
    rows = []
    for i in range(len(ps)):
        st = ps[i]
        name = f"base_model.model.model.layers.{i // len(MODS)}.{MODS[i % len(MODS)]}"
        A = ad[name + ".lora_A.weight"].double()
        B = ad[name + ".lora_B.weight"].double()
        mA, mB = st["m_A"].double(), st["m_B"].double()
        P, Q = st["P"].double(), st["Q"].double()
        assert mA.shape == A.shape and mB.shape == B.shape and P.shape[0] == B.shape[0] and Q.shape[0] == A.shape[1], name
        C_B = B.T @ (P[:, None] * B)
        C_A = (A * Q[None]) @ A.T
        pairs = {"d_in": ((mA ** 2).sum(0), Q), "d_out": ((mB ** 2).sum(1), P),
                 "r_A": ((mA ** 2).sum(1), C_B.diagonal()), "r_B": ((mB ** 2).sum(0), C_A.diagonal())}
        row = dict(layer=i // len(MODS), module=MODS[i % len(MODS)])
        for k, (x, y) in pairs.items():
            row[k] = fit(x.numpy(), y.numpy())
        rows.append(row)
    summ = {k: dict(corr_median=float(np.median([r[k][0] for r in rows])),
                    power_median=float(np.median([r[k][1] for r in rows]))) for k in SIDES}
    return dict(ckpt=ckpt, step=int(ps[0]["step"]), rank=int(ps[0]["m_A"].shape[0]), n=len(rows),
                summary=summ, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = [one(c) for c in a.ckpts]
    for o in out:
        print(f"{o['ckpt']}  r{o['rank']} step {o['step']}  {o['n']} matrices  (median corr / power)")
        for k in SIDES:
            s = o["summary"][k]
            print(f"  {k:6s} {s['corr_median']:.2f} / {s['power_median']:.2f}")
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"MOMENTUM_ENERGY_TABLE_OK {a.out}")


if __name__ == "__main__":
    main()
