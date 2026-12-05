"""Heywood pile-up over training, from the tracker state alone (no held-out data). For each rule's lr-0.12 B16 run
(lin_{phi,cand}_lr0.12) at steps 250..2000, per factor (16 layers x 7 modules x A/B = 224):
  ψ_j = ℓ / N_jj (N = Uo diag(K) Uoᵀ + ℓ (I − Uo Uoᵀ), Uo = orthonormalized U), n_ψ<τ = #{j : ψ_j < τ}, k = #tracked;
  attention factors only (d ≤ 2048): gain spread log(μ_median / μ_min) of Σ_model = Y⁻¹ (states.Yinv_of), i.e. how much
  more the applied metric boosts its most-boosted direction than a typical one.
Blow-up of the top gain needs a direction v with Fᵀv = 0 supported on near-zero-ψ coordinates: generic once n_ψ≈0 > k.
usage: python heywood_count.py <out json>"""
import json
import sys

import torch

sys.path.insert(0, "/mnt/home/nghosh/lora/results/common")      # shared results helper dir, not a package
from states import ORDER, Checkpoint, Yinv_of, side  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
F = "/mnt/ceph/users/nghosh/lora_ckpt/long_pair/"
out = []
for rule in ("phi", "cand"):
    for st in (250, 500, 750, 1000, 1250, 1500, 1750, 2000):
        ck = Checkpoint(F + f"lin_{rule}_lr0.12/ckpt_step{st}")
        for idx in range(112):
            m = ORDER[idx % 7]
            for s in "AB":
                f = side(ck, idx, s, rule, dev=dev)
                Uo, _ = torch.linalg.qr(f["U"])
                Njj = f["l"] * (1 - Uo.square().sum(1)).clamp_min(0) + (Uo.square() * (f["lam"] * f["l"])).sum(1)
                psi = f["l"] / Njj
                r = {"rule": rule, "step": st, "layer": idx // 7, "mod": m, "side": s, "d": psi.numel(),
                     "k": f["U"].shape[1], "psi_min": psi.min().item(),
                     **{f"n_lt_{t}": int((psi < float(t)).sum()) for t in ("0.01", "0.03", "0.1")}}
                if m in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    S = Yinv_of(f); mu = torch.linalg.eigvalsh((S + S.T) / 2)
                    r["gain_spread"] = torch.log(mu.median() / mu[0]).item()
                out.append(r)
        print("done", rule, st, flush=True)
json.dump(out, open(sys.argv[1], "w"))
print("HEYWOOD_COUNT_OK", len(out))
