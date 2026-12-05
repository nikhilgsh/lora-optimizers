"""A/B split of the paired step-401 updates (dstep_phi vs dstep_cand from ckpt_step400; same state and batch, only the
d-side D differs). Per pair (B, A at w400; ΔA, ΔB = w401 - w400; LoRA scale alpha/r = 1), via r x r Grams:
  ‖BΔA‖_F, ‖ΔB A‖_F, ρ_AB = ‖BΔA‖/‖ΔB A‖, ‖ΔA‖_F, ‖ΔB‖_F, ‖BΔA + ΔB A‖_F, cos(BΔA, ΔB A),
  s = the merged-Frobenius scale: with dA = ΔA/‖ΔA‖, dB = ΔB/‖ΔB‖ (merged_fro_step, factor_norm "fro"), the step is
  ΔA = -s dA, ΔB = -s dB, so ‖ΔA‖ = ‖ΔB‖ = s and s = lr / ‖B dA + dB A‖ (floor inactive) -> checked against lr = 0.08.
First-order progress split from cf_pair.pt: -ḡ·ΔA and -ḡ·ΔB per pair (true targets, 40 batches at w400).
usage: python ab_split.py <ckpt> <phi adapter> <cand adapter> <cf_pair.pt> <out json>"""
import json
import math
import os
import re
import sys

import torch

sys.path.insert(0, "/mnt/home/nghosh/lora/scripts/analysis")   # sibling analysis script, not a package: its reader
from projected_snr import load_factors  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: t_vs_gn.py's PEFT reader
from t_vs_gn import adapter_factors  # noqa: E402

from lora_playground.checkpoint import read_checkpoint  # noqa: E402

LR = 0.08
ckpt, fphi, fcand, fpair, outp = sys.argv[1:6]
w0 = {n: (B.double(), A.double()) for n, (B, A) in adapter_factors(read_checkpoint(ckpt, adapter_in_memory=True)["adapter"]).items()}
W1 = {"phi": load_factors(fphi, "cpu"), "cand": load_factors(fcand, "cpu")}
cp = torch.load(fpair, weights_only=False)
mods_cp = cp["mods"]; St = cp["S_true"]                     # nb x U(rules) x M x 2(A,B)
c1 = {r: -St[:, u].mean(0) for u, r in enumerate(cp["rules"])}   # M x 2


def stats(B, A, dB, dA):
    BtB, AAt = B.T @ B, A @ A.T
    t1 = (BtB * (dA @ dA.T)).sum()                          # ‖B ΔA‖²
    t2 = ((dB.T @ dB) * AAt).sum()                          # ‖ΔB A‖²
    t3 = ((B.T @ dB) * (dA @ A.T)).sum()                    # <BΔA, ΔB A>
    nA, nB = dA.norm(), dB.norm()
    s_rec = LR / math.sqrt(max(((t1 + t2 + 2 * t3) / (nA * nB) ** 0 ).item(), 0)) if False else None
    # merged norm of the unit directions: ‖B dA + dB A‖ = sqrt(t1/nA² + t2/nB² + 2 t3/(nA nB))
    mu = math.sqrt(max((t1 / nA ** 2 + t2 / nB ** 2 + 2 * t3 / (nA * nB)).item(), 0.0))
    return {"BdA": t1.sqrt().item(), "dBA": t2.sqrt().item(), "rho": (t1.sqrt() / t2.sqrt()).item(),
            "dA": nA.item(), "dB": nB.item(), "merged": (t1 + t2 + 2 * t3).clamp_min(0).sqrt().item(),
            "cos": (t3 / (t1.sqrt() * t2.sqrt())).item(), "s_recomputed": LR / mu}


rows = []
for n in sorted(w0):
    B, A = w0[n]
    r = {"name": n, "type": n.split(".")[-1], "layer": int(re.search(r"layers\.(\d+)", n).group(1))}
    for rule in ("phi", "cand"):
        B1, A1 = W1[rule][n]
        st = stats(B, A, B1.double() - B, A1.double() - A)
        m = mods_cp.index(n)
        st["prog_A"], st["prog_B"] = c1[rule][m, 0].item(), c1[rule][m, 1].item()
        r[rule] = st
    r["log_rho_ratio"] = math.log(r["phi"]["rho"] / r["cand"]["rho"])
    rows.append(r)
json.dump(rows, open(outp, "w"), indent=1)


def summ(sel):
    x = torch.tensor([r["log_rho_ratio"] for r in sel], dtype=torch.float64)
    k = int((x > 0).sum()); n = len(x)
    p = sum(math.comb(n, j) for j in range(n + 1) if abs(j - n / 2) >= abs(k - n / 2)) / 2 ** n   # two-sided sign test
    q = torch.quantile(x, torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)).tolist()
    return n, q, k / n, p


print("| group | n | median log(ρΦ/ρcand) | IQR | frac Φ toward A | sign p |")
print("|---|---|---|---|---|---|")
groups = [(t, [r for r in rows if r["type"] == t]) for t in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")]
groups += [(f"layers {a}-{b}", [r for r in rows if a <= r["layer"] <= b]) for a, b in ((0, 3), (4, 7), (8, 11), (12, 15))]
groups += [("all", rows)]
for g, sel in groups:
    n, q, f, p = summ(sel)
    print(f"| {g} | {n} | {q[1]:+.3f} | [{q[0]:+.3f}, {q[2]:+.3f}] | {f:.2f} | {p:.2g} |")
for rule in ("phi", "cand"):
    s_err = max(abs(r[rule]["s_recomputed"] - r[rule]["dA"]) / r[rule]["dA"] for r in rows)
    s_errB = max(abs(r[rule]["dB"] - r[rule]["dA"]) / r[rule]["dA"] for r in rows)
    mg = [r[rule]["merged"] for r in rows]
    pa = sum(r[rule]["prog_A"] for r in rows); pb = sum(r[rule]["prog_B"] for r in rows)
    print(f"{rule}: s check max rel |s_rec - ‖ΔA‖| {s_err:.2e}, max rel |‖ΔB‖-‖ΔA‖| {s_errB:.2e}, merged norm min/max "
          f"{min(mg):.4f}/{max(mg):.4f} (lr {LR}); median rho {torch.tensor([r[rule]['rho'] for r in rows]).median():.3f}, "
          f"median cos {torch.tensor([r[rule]['cos'] for r in rows]).median():+.3f}; progress A {pa:.3e} B {pb:.3e} total {pa + pb:.3e}")
