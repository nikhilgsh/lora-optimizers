"""Matrix balance of a polon run over a short window vs cumulatively.
For checkpoints s0 < s1: window displacements dA = A_s1 - A_s0, dB = B_s1 - B_s0; metric grams
C_dA = dA Q̂ dAᵀ, C_dB = dBᵀ P̂ dB (P̂, Q̂ the step-s1 Nyström metrics), and the cumulative C_A = A Q̂ Aᵀ, C_B = Bᵀ P̂ B.
shape(X,Y) = min_c ||X - cY||_F / ||X||_F (0 = balanced up to scale); null = Y randomly rotated; iso(X) = shape(X, I);
eff = (tr X)² / (r tr X²). Euclidean (P̂ = Q̂ = I) versions with prefix e_. Median over pairs printed."""
import sys, torch, numpy as np
from pathlib import Path
from safetensors.torch import load_file
import ml_utils.checkpoint as mc
root = Path(sys.argv[1]); s0, s1 = sys.argv[2], sys.argv[3]; delta = 1e-4
mods = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
def U_of(e, side, d):
    q, sc = e[f"lrUq_{side}"].float(), e[f"lrUs_{side}"].float(); dp, k = q.shape
    return (q.view(dp // 64, 64, k) * sc.unsqueeze(1)).view(dp, k)[:d]
def gram(F, diag, e, side):
    Ft = F * (diag / diag.max() + delta).sqrt().unsqueeze(0); G = Ft @ Ft.T
    if f"lrUq_{side}" in e:
        FU = Ft @ U_of(e, side, F.shape[1]); G = G + (FU * (e[f"lrK_{side}"].float() - 1).unsqueeze(0)) @ FU.T
    return G
def shape(X, Y):
    c = (X * Y).sum() / (Y * Y).sum(); return ((X - c * Y).norm() / X.norm()).item()
def eff(X):
    e = torch.linalg.eigvalsh(X.double()).clamp_min(0); return (e.sum() ** 2 / (e ** 2).sum() / X.shape[0]).item()
st = mc.load_state(root / f"ckpt_step{s1}", name="optimizer")["pair_state"]
a1 = load_file(str(root / f"ckpt_step{s1}" / "adapter" / "adapter_model.safetensors"))
a0 = load_file(str(root / f"ckpt_step{s0}" / "adapter" / "adapter_model.safetensors"))
rows = []
for i in range(len(st)):
    l, m = divmod(i, 7); e = st[i]; tag = f"layers.{l}.{mods[m]}"
    kA = next(k for k in a1 if f"{tag}.lora_A" in k); kB = next(k for k in a1 if f"{tag}.lora_B" in k)
    A, B = a1[kA].float(), a1[kB].float(); dA, dB = A - a0[kA].float(), B - a0[kB].float()
    Q, P = e["Q"].float(), e["P"].float(); I = torch.eye(A.shape[0])
    g = torch.Generator().manual_seed(i); R = torch.linalg.qr(torch.randn(A.shape[0], A.shape[0], generator=g))[0]
    row = {}
    for pre, (CA, CB, CdA, CdB) in {"": (gram(A, Q, e, "A"), gram(B.T, P, e, "B"), gram(dA, Q, e, "A"), gram(dB.T, P, e, "B")),
                                    "e_": (A @ A.T, B.T @ B, dA @ dA.T, dB.T @ dB)}.items():
        row.update({pre + "win_bal": shape(CdB, CdA), pre + "win_null": shape(CdB, R @ CdA @ R.T),
                    pre + "win_isoA": shape(CdA, I), pre + "win_isoB": shape(CdB, I), pre + "win_effA": eff(CdA), pre + "win_effB": eff(CdB),
                    pre + "cum_bal": shape(CB, CA), pre + "cum_null": shape(CB, R @ CA @ R.T),
                    pre + "cum_isoA": shape(CA, I), pre + "cum_isoB": shape(CB, I), pre + "cum_effA": eff(CA), pre + "cum_effB": eff(CB)})
    row["fro_win"] = (dB.norm() / dA.norm()).item()
    rows.append(row)
print(root.parent.name.split("_k256_")[1][:5], root.name, f"{s0}->{s1}")
for k in rows[0]: print(f"  {k:12s} {np.median([r[k] for r in rows]):.3f}")
