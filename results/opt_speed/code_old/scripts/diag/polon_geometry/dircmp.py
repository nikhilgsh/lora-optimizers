"""Same checkpoint state: polon (S=I) vs PoLoRA (S=C_B / C_A) directions; cosine of the merged terms B·D_A and D_B·A."""
import sys, torch, numpy as np
from pathlib import Path
from safetensors.torch import load_file
import ml_utils.checkpoint as mc
root, step = Path(sys.argv[1]), sys.argv[2]; delta = 1e-4
C = root / f"ckpt_step{step}"
st = mc.load_state(C, name="optimizer")["pair_state"]
ad = load_file(str(C / "adapter" / "adapter_model.safetensors"))
mods = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
def key(l, m, f): return next(k for k in ad if f"layers.{l}.{m}.lora_{f}" in k)
def msign(X): U, _, Vh = torch.linalg.svd(X, full_matrices=False); return U @ Vh
def ipow(Cm, p):
    e, V = torch.linalg.eigh(Cm); e = e.clamp_min(0) + delta * e.max(); return (V * e**p) @ V.T
def side_ops(e, side, d, diag):
    dmp = diag / diag.max() + delta
    q, sc = e[f"lrUq_{side}"].float(), e[f"lrUs_{side}"].float(); dp, k = q.shape
    U = (q.view(dp // 64, 64, k) * sc.unsqueeze(1)).view(dp, k)[:d]; K = e[f"lrK_{side}"].float()
    isq = lambda z: (z + ((z @ U) * (K.rsqrt() - 1)) @ U.T) * dmp.rsqrt()   # z (r x d) -> z Q̂^-1/2  (row form)
    pre = lambda z: (z * dmp.rsqrt()) + (((z * dmp.rsqrt()) @ U) * (K.rsqrt() - 1)) @ U.T
    Ft = lambda F: F * dmp.sqrt()
    gram = lambda F: Ft(F) @ Ft(F).T + ((Ft(F) @ U) * (K - 1)) @ (Ft(F) @ U).T
    return pre, isq, gram
cA, cB = [], []
for i in range(len(st)):
    l, m = divmod(i, 7); e = st[i]
    A = ad[key(l, mods[m], "A")].float(); B = ad[key(l, mods[m], "B")].float()
    preQ, postQ, gramQ = side_ops(e, "A", A.shape[1], e["Q"].float())
    preP, postP, gramP = side_ops(e, "B", B.shape[0], e["P"].float())
    MA, MBt = e["m_A"].float(), e["m_B"].float().T                       # B side in row form: r x d_out
    CB, CA = gramP(B.T), gramQ(A)
    # A side: D = S^-1/2 msign(S^-1/2 MA Q̂^-1/2) Q̂^-1/2
    DA_on = postQ(msign(preQ(MA)))
    sB = ipow(CB, -0.5); DA_pl = sB @ postQ(msign(sB @ preQ(MA)))
    sA = ipow(CA, -0.5); DB_on = postP(msign(preP(MBt))); DB_pl = sA @ postP(msign(sA @ preP(MBt)))
    BtB, AAt = B.T @ B, A @ A.T
    cosA = ((BtB @ DA_on) * DA_pl).sum() / ((BtB @ DA_on) * DA_on).sum().sqrt() / ((BtB @ DA_pl) * DA_pl).sum().sqrt()
    cosB = ((AAt @ DB_on) * DB_pl).sum() / ((AAt @ DB_on) * DB_on).sum().sqrt() / ((AAt @ DB_pl) * DB_pl).sum().sqrt()
    cA.append(cosA.item()); cB.append(cosB.item())
f = lambda v: f"median {np.median(v):.3f} [p10 {np.percentile(v,10):.3f}, p90 {np.percentile(v,90):.3f}]"
print(f"step {step}: cos(polon, PoLoRA) of B·D_A: {f(cA)}\n           cos(polon, PoLoRA) of D_B·A: {f(cB)}")
print("frac pairs with cosA > cosB:", np.mean(np.array(cA) > np.array(cB)))
