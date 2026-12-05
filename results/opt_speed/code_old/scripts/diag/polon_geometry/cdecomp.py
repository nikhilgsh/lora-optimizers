"""Decompose the gram-drift scale c (dC_B ≈ c dC_A, first-order parts, window s0->s1) into
rho_step = |dB~|/|dA~| (metric step-length ratio) and the overlap factor k = <f_B, f_A>/|f_A|², f_X = F_X/|dX~|,
so c = rho_step * k exactly; compare k with rho_size = |B~|/|A~| (aligned-Muon prediction). Metric (m_) and Euclidean (e_)."""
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
def sym(X): return 0.5 * (X + X.T)
st = mc.load_state(root / f"ckpt_step{s1}", name="optimizer")["pair_state"]
a1 = load_file(str(root / f"ckpt_step{s1}" / "adapter" / "adapter_model.safetensors"))
a0 = load_file(str(root / f"ckpt_step{s0}" / "adapter" / "adapter_model.safetensors"))
rows = []
for i in range(len(st)):
    l, m = divmod(i, 7); e = st[i]; tag = f"layers.{l}.{mods[m]}"
    kA = next(k for k in a1 if f"{tag}.lora_A" in k); kB = next(k for k in a1 if f"{tag}.lora_B" in k)
    A1, B1, A0, B0 = a1[kA].float(), a1[kB].float(), a0[kA].float(), a0[kB].float(); dA, dB = A1 - A0, B1 - B0
    Q, P = e["Q"].float(), e["P"].float(); row = {}
    for pre, gA, gB in (("e_", lambda X, Y: X @ Y.T, lambda X, Y: X.T @ Y),
                        ("m_", lambda X, Y: mg(X, Y, Q, e, "A"), lambda X, Y: mg(X.T, Y.T, P, e, "B"))):
        FA, FB = sym(gA(A0, dA)), sym(gB(B0, dB))
        c = ((FB * FA).sum() / (FA * FA).sum()).item()
        nA, nB = gA(dA, dA).trace().sqrt().item(), gB(dB, dB).trace().sqrt().item()
        sA, sB = gA(A0, A0).trace().sqrt().item(), gB(B0, B0).trace().sqrt().item()
        rho_step = nB / nA; k = c / rho_step
        row.update({pre + "c": c, pre + "rho_step": rho_step, pre + "k": k, pre + "rho_size": sB / sA,
                    pre + "c_pred": rho_step * sB / sA})
    rows.append(row)
print(root.parent.name.split("_k256_")[1][:5], root.name, f"{s0}->{s1}")
for k in rows[0]: print(f"  {k:12s} median {np.median([r[k] for r in rows]):.3f}")
for pre in ("e_", "m_"):
    c = np.array([r[pre + "c"] for r in rows]); p = np.array([r[pre + "c_pred"] for r in rows])
    kk = np.array([r[pre + "k"] for r in rows]); rs = np.array([r[pre + "rho_size"] for r in rows])
    print(f"  {pre} corr(log c, log c_pred) {np.corrcoef(np.log(np.abs(c)), np.log(p))[0,1]:.2f}   corr(log k, log rho_size) {np.corrcoef(np.log(np.abs(kk)), np.log(rs))[0,1]:.2f}   median k/rho_size {np.median(kk/rs):.2f}")
