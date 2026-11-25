"""Metric Δ1 test: over window s0->s1, does d sqrt(C_B) track rho_step * d sqrt(C_A)?  C_A = A Q̂ Aᵀ, C_B = Bᵀ P̂ B (step-s1 metric
for both ends), rho_step = |dB~|/|dA~|. Reports c_sq = <dS_B, dS_A>/|dS_A|² (law predicts c_sq = rho_step), centred cosine
(traceless parts; random-rotation null), and the same for the squared grams (dC). Euclidean (e_) and metric (m_)."""
import sys, torch, numpy as np
from pathlib import Path
from safetensors.torch import load_file
import ml_utils.checkpoint as mc
root = Path(sys.argv[1]); s0, s1 = sys.argv[2], sys.argv[3]; delta = 1e-4
mods = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
def U_of(e, side, d):
    q, sc = e[f"lrUq_{side}"].float(), e[f"lrUs_{side}"].float(); dp, k = q.shape
    return (q.view(dp // 64, 64, k) * sc.unsqueeze(1)).view(dp, k)[:d]
def mg(F, G, diag, e, side):
    s = (diag / diag.max() + delta).sqrt().unsqueeze(0); Ft, Gt = F * s, G * s; X = Ft @ Gt.T
    if f"lrUq_{side}" in e:
        U = U_of(e, side, F.shape[1]); X = X + ((Ft @ U) * (e[f"lrK_{side}"].float() - 1).unsqueeze(0)) @ (Gt @ U).T
    return X
def psqrt(M):
    w, V = torch.linalg.eigh(0.5 * (M + M.T).double()); return ((V * w.clamp_min(0).sqrt()) @ V.T).float()
def cen(X): return X - X.trace() / X.shape[0] * torch.eye(X.shape[0])
def cos(X, Y): return ((X * Y).sum() / (X.norm() * Y.norm())).item()
st = mc.load_state(root / f"ckpt_step{s1}", name="optimizer")["pair_state"]
a1 = load_file(str(root / f"ckpt_step{s1}" / "adapter" / "adapter_model.safetensors"))
a0 = load_file(str(root / f"ckpt_step{s0}" / "adapter" / "adapter_model.safetensors"))
rows = []
for i in range(len(st)):
    l, m = divmod(i, 7); e = st[i]; tag = f"layers.{l}.{mods[m]}"
    kA = next(k for k in a1 if f"{tag}.lora_A" in k); kB = next(k for k in a1 if f"{tag}.lora_B" in k)
    A1, B1, A0, B0 = a1[kA].float(), a1[kB].float(), a0[kA].float(), a0[kB].float(); dA, dB = A1 - A0, B1 - B0
    Q, P = e["Q"].float(), e["P"].float(); row = {}
    g = torch.Generator().manual_seed(i); R = torch.linalg.qr(torch.randn(A1.shape[0], A1.shape[0], generator=g))[0]
    for pre, gA, gB in (("e_", lambda X: X @ X.T, lambda X: X.T @ X), ("m_", lambda X: mg(X, X, Q, e, "A"), lambda X: mg(X.T, X.T, P, e, "B"))):
        rho = (gB(dB).trace() / gA(dA).trace()).sqrt().item()
        CA0, CA1, CB0, CB1 = gA(A0), gA(A1), gB(B0), gB(B1)
        for nm, XA, XB in (("sq", psqrt(CA1) - psqrt(CA0), psqrt(CB1) - psqrt(CB0)), ("gram", CA1 - CA0, CB1 - CB0)):
            c = ((XB * XA).sum() / (XA * XA).sum()).item()
            row.update({f"{pre}{nm}_c_over_rho": c / rho, f"{pre}{nm}_ccos": cos(cen(XB), cen(XA)),
                        f"{pre}{nm}_ccos_null": cos(cen(XB), cen(R @ XA @ R.T))})
        row[pre + "rho_step"] = rho
    rows.append(row)
print(root.parent.name.split("_k256_")[1][:5], root.name, f"{s0}->{s1}")
for k in rows[0]: print(f"  {k:20s} {np.median([r[k] for r in rows]):+.3f}")
