"""Balance drift over a window s0 -> s1: does the change of AAᵀ match the change of BᵀB?
D_A = A1A1ᵀ - A0A0ᵀ, D_B = B1ᵀB1 - B0ᵀB0 (Euclidean); metric versions with the step-s1 Q̂, P̂ (gram() as in winbal.py).
Also the first-order part only: F_A = sym(A0 dAᵀ), F_B = sym(B0ᵀ dB), and the second-order part dA dAᵀ vs dBᵀ dB.
shape(X,Y) = min_c ||X - cY|| / ||X|| (0 = proportional), c reported; null = Y randomly rotated; cos = <X,Y>/(|X||Y|),
centred versions (trace part removed) to see alignment beyond isotropy. Median over pairs."""
import sys, torch, numpy as np
from pathlib import Path
from safetensors.torch import load_file
import ml_utils.checkpoint as mc
exec(open(Path(__file__).parent / "winbal.py").read().split("def shape")[0].split("root = Path")[0])
root = Path(sys.argv[1]); s0, s1 = sys.argv[2], sys.argv[3]; delta = 1e-4
mods = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
def U_of(e, side, d):
    q, sc = e[f"lrUq_{side}"].float(), e[f"lrUs_{side}"].float(); dp, k = q.shape
    return (q.view(dp // 64, 64, k) * sc.unsqueeze(1)).view(dp, k)[:d]
def W(F, diag, e, side):   # F (r x d) -> F M^{1/2}-ish factor such that gram = W Wᵀ; return function x -> x Mhalf
    Ft = F * (diag / diag.max() + delta).sqrt().unsqueeze(0); return Ft
def mgram(F, G, diag, e, side):   # F M Gᵀ with the Nyström metric
    s = (diag / diag.max() + delta).sqrt().unsqueeze(0); Ft, Gt = F * s, G * s; X = Ft @ Gt.T
    if f"lrUq_{side}" in e:
        U = U_of(e, side, F.shape[1]); X = X + ((Ft @ U) * (e[f"lrK_{side}"].float() - 1).unsqueeze(0)) @ (Gt @ U).T
    return X
def sym(X): return 0.5 * (X + X.T)
def cen(X): return X - X.trace() / X.shape[0] * torch.eye(X.shape[0])
def shape(X, Y): c = (X * Y).sum() / (Y * Y).sum(); return ((X - c * Y).norm() / X.norm()).item()
def cos(X, Y): return ((X * Y).sum() / (X.norm() * Y.norm())).item()
st = mc.load_state(root / f"ckpt_step{s1}", name="optimizer")["pair_state"]
a1 = load_file(str(root / f"ckpt_step{s1}" / "adapter" / "adapter_model.safetensors"))
a0 = load_file(str(root / f"ckpt_step{s0}" / "adapter" / "adapter_model.safetensors"))
rows = []
for i in range(len(st)):
    l, m = divmod(i, 7); e = st[i]; tag = f"layers.{l}.{mods[m]}"
    kA = next(k for k in a1 if f"{tag}.lora_A" in k); kB = next(k for k in a1 if f"{tag}.lora_B" in k)
    A1, B1, A0, B0 = a1[kA].float(), a1[kB].float(), a0[kA].float(), a0[kB].float(); dA, dB = A1 - A0, B1 - B0
    Q, P = e["Q"].float(), e["P"].float()
    g = torch.Generator().manual_seed(i); R = torch.linalg.qr(torch.randn(A1.shape[0], A1.shape[0], generator=g))[0]
    row = {}
    for pre, gA, gB in (("e_", lambda X, Y: X @ Y.T, lambda X, Y: X.T @ Y),
                        ("m_", lambda X, Y: mgram(X, Y, Q, e, "A"), lambda X, Y: mgram(X.T, Y.T, P, e, "B"))):
        DA, DB = gA(A1, A1) - gA(A0, A0), gB(B1, B1) - gB(B0, B0)
        FA, FB = sym(gA(A0, dA)), sym(gB(B0, dB))
        SA, SB = gA(dA, dA), gB(dB, dB)
        for nm, X, Y in (("drift", DB, DA), ("first", FB, FA), ("second", SB, SA)):
            c = (X * Y).sum() / (Y * Y).sum()
            row.update({f"{pre}{nm}_shape": shape(X, Y), f"{pre}{nm}_null": shape(X, R @ Y @ R.T), f"{pre}{nm}_c": c.item(),
                        f"{pre}{nm}_ccos": cos(cen(X), cen(Y)), f"{pre}{nm}_ccos_null": cos(cen(X), cen(R @ Y @ R.T))})
        row[f"{pre}first_over_drift_A"] = (FA.norm() * 2 / DA.norm()).item()
    rows.append(row)
print(root.parent.name.split("_k256_")[1][:5], root.name, f"{s0}->{s1}")
for k in rows[0]: print(f"  {k:26s} {np.median([r[k] for r in rows]):+.3f}")
