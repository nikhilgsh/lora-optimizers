"""Gate for metric rebalancing: how much does an r-side re-gauge (A, B) -> (T A, B T^-1) change polon's next step?
At a checkpoint, from the stored momentum (stands in for the step's gradient term) and the stored P̂, Q̂ (diag + rank-k),
the one-sided polon directions are D_A = msign(M_A Q̂^-1/2) Q̂^-1/2, D_B = P̂^-1/2 msign(P̂^-1/2 M_B), dX = D_X/|D_X|_F,
and the merged-Fro step is ΔW ∝ B dA + dB A (|ΔW|_F = lr fixed, so only its direction can change). Re-gauged:
A' = T A, B' = B T^-1, momentum M_A' = T^-T M_A, M_B' = M_B T^T (exact: gradients transform so), metrics held as stored.
T choices (T symmetric PD, S = T² solves S C_A S = C_B):
  metric:    C_A = A Q̂ Aᵀ, C_B = Bᵀ P̂ B  (polon-metric balance)
  euclid:    C_A = A Aᵀ,   C_B = Bᵀ B    (BaLoRA / RefLoRA balance)
  scalar:    T = c I with c⁴ = tr C_B / tr C_A (metric traces)  -- calibrator: size-only balance, null at tuned lr
Reports per pair cos(ΔW, ΔW'), and the A-branch share |B dA|/|ΔW| before/after. Median / p10 over pairs."""
import sys, torch, numpy as np
from pathlib import Path
from safetensors.torch import load_file
import ml_utils.checkpoint as mc
root = Path(sys.argv[1]); step = sys.argv[2]; delta = 1e-4
dev = "cuda" if torch.cuda.is_available() else "cpu"
mods = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
def U_of(e, side, d):
    q, sc = e[f"lrUq_{side}"].float(), e[f"lrUs_{side}"].float(); dp, k = q.shape
    return (q.view(dp // 64, 64, k) * sc.unsqueeze(1)).view(dp, k)[:d].to(dev)
def msign(X):
    U, _, Vh = torch.linalg.svd(X, full_matrices=False); return U @ Vh
def metric_parts(e, side, d):
    diag = e["Q" if side == "A" else "P"].float().to(dev); D = diag / diag.max() + delta
    if f"lrUq_{side}" in e:
        U = U_of(e, side, d); U, _ = torch.linalg.qr(U); K = e[f"lrK_{side}"].float().to(dev)
    else:
        U, K = None, None
    return D, U, K
def Rpow(z, U, K, p, side):   # apply R̂^p = I + U (K^p - I) Uᵀ, right for A (r x d), left for B (d x r)
    if U is None: return z
    c = K.pow(p) - 1
    return z + ((z @ U) * c) @ U.T if side == "A" else z + U @ (c.unsqueeze(1) * (U.T @ z))
def Mhalf_apply(F, D, U, K, side):   # F Q̂ Fᵀ via whitened factor: Q̂ = D^1/2 R̂ D^1/2
    if side == "A":
        Ft = F * D.sqrt(); return Ft @ Rpow(Ft, U, K, 1.0, "A").T
    Ft = D.sqrt().unsqueeze(1) * F; return Ft.T @ Rpow(Ft, U, K, 1.0, "B")
def dirs(A, B, MA, MB, mA, mB):
    DA_, UA, KA = mA; DB_, UB, KB = mB
    zA = Rpow(MA / DA_.sqrt(), UA, KA, -0.5, "A"); WA = Rpow(msign(zA), UA, KA, -0.5, "A") / DA_.sqrt()
    zB = Rpow(MB / DB_.sqrt().unsqueeze(1), UB, KB, -0.5, "B"); WB = Rpow(msign(zB), UB, KB, -0.5, "B") / DB_.sqrt().unsqueeze(1)
    dA, dB = WA / WA.norm(), WB / WB.norm()
    a_br, b_br = B @ dA, dB @ A
    dW = a_br + b_br
    return dW / dW.norm(), (a_br.norm() / dW.norm()).item()
def psd_pow(M, p):
    w, V = torch.linalg.eigh(0.5 * (M + M.T).double()); w = w.clamp_min(w.max() * 1e-12); return ((V * w.pow(p)) @ V.T)
def balance_T(CA, CB):
    Ah, Aih = psd_pow(CA, 0.5), psd_pow(CA, -0.5)
    S = Aih @ psd_pow(Ah @ CB.double() @ Ah, 0.5) @ Aih
    return psd_pow(S, 0.5).float()
st = mc.load_state(root / f"ckpt_step{step}", name="optimizer")["pair_state"]
ad = load_file(str(root / f"ckpt_step{step}" / "adapter" / "adapter_model.safetensors"))
rows = []
for i in range(len(st)):
    l, m = divmod(i, 7); e = st[i]; tag = f"layers.{l}.{mods[m]}"
    A = ad[next(k for k in ad if f"{tag}.lora_A" in k)].float().to(dev); B = ad[next(k for k in ad if f"{tag}.lora_B" in k)].float().to(dev)
    MA, MB = e["m_A"].float().to(dev), e["m_B"].float().to(dev)
    mA, mB = metric_parts(e, "A", A.shape[1]), metric_parts(e, "B", B.shape[0])
    dW0, sh0 = dirs(A, B, MA, MB, mA, mB)
    CAm, CBm = Mhalf_apply(A, *mA, "A"), Mhalf_apply(B, *mB, "B")
    row = {"share0": sh0}
    Ts = {"metric": balance_T(CAm, CBm), "euclid": balance_T(A @ A.T, B.T @ B),
          "scalar": (CBm.trace() / CAm.trace()).pow(0.25) * torch.eye(A.shape[0], device=dev)}
    def keep_size(T):   # rescale T so the Euclidean ratio |B'|/|A'| equals the current |B|/|A|
        Ti = torch.linalg.inv(T.double()).float(); r1 = (B @ Ti).norm() / (T @ A).norm(); r0 = B.norm() / A.norm()
        return T * (r1 / r0).sqrt()
    Ts["metric_shape"] = keep_size(Ts["metric"]); Ts["euclid_shape"] = keep_size(Ts["euclid"])
    for nm, T in Ts.items():
        Ti = torch.linalg.inv(T.double()).float()
        dW1, sh1 = dirs(T @ A, B @ Ti, Ti.T @ MA, MB @ T.T, mA, mB)
        row[f"cos_{nm}"] = (dW0 * dW1).sum().item(); row[f"share_{nm}"] = sh1
        row[f"Tcond_{nm}"] = torch.linalg.cond(T.double()).item()
    rows.append(row)
print(root.parent.name.split("_k256_")[1][:5], root.name, "step", step, f"({len(rows)} pairs)")
for k in rows[0]:
    v = np.array([r[k] for r in rows]); print(f"  {k:14s} median {np.median(v):.4f}  p10 {np.percentile(v,10):.4f}  min {v.min():.4f}")
