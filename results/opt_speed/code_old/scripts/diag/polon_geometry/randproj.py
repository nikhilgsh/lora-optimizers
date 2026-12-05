"""Does B (resp. A) project the d-side metric like a random factor? Compare isotropy of BᵀP̂B vs GᵀP̂G (G Gaussian), and d_eff(P̂)."""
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
def metric(e, side, d, diag):
    D = diag / diag.max() + delta
    q, sc = e[f"lrUq_{side}"].float(), e[f"lrUs_{side}"].float(); dp, k = q.shape
    U = (q.view(dp // 64, 64, k) * sc.unsqueeze(1)).view(dp, k)[:d]; Kp = e[f"lrK_{side}"].float() - 1
    V = D.sqrt().unsqueeze(1) * U
    tr = D.sum() + (Kp * (V * V).sum(0)).sum()
    VtV = V.T @ V
    tr2 = (D * D).sum() + 2 * (Kp * (V * (D.unsqueeze(1) * V)).sum(0)).sum() + ((Kp.unsqueeze(1) * VtV) * (Kp.unsqueeze(1) * VtV).T).sum()
    def sand(F):            # F (r x d) -> F M Fᵀ
        Ft = F * D.sqrt(); FU = Ft @ U
        return Ft @ Ft.T + (FU * Kp) @ FU.T
    return (tr * tr / tr2).item(), sand
def er(Sm): e = torch.linalg.eigvalsh(Sm).clamp_min(0); return (e.sum() ** 2 / (e ** 2).sum()).item()
g = torch.Generator().manual_seed(0); rows = []
for i in range(len(st)):
    l, m = divmod(i, 7); e = st[i]
    A = ad[key(l, mods[m], "A")].float(); B = ad[key(l, mods[m], "B")].float(); r = A.shape[0]
    dP, sandP = metric(e, "B", B.shape[0], e["P"].float())
    dQ, sandQ = metric(e, "A", A.shape[1], e["Q"].float())
    GB = torch.randn(r, B.shape[0], generator=g); GA = torch.randn(r, A.shape[1], generator=g)
    rows.append((m, dP, er(sandP(B.T)) / r, er(sandP(GB)) / r, dQ, er(sandQ(A)) / r, er(sandQ(GA)) / r))
R = np.array(rows)
med = lambda c, sel=slice(None): f"{np.median(R[sel, c]):.2f}"
print(f"step {step}, r=256, medians over {len(R)} pairs (isotropy = effrank/r, 1 = isotropic)")
print(f"  output side: d_eff(P̂)={med(1)}   isotropy BᵀP̂B={med(2)}   random GᵀP̂G={med(3)}")
print(f"  input  side: d_eff(Q̂)={med(4)}   isotropy AQ̂Aᵀ={med(5)}   random GQ̂Gᵀ={med(6)}")
for m, n in enumerate(["q", "k", "v", "o", "gate", "up", "down"]):
    s = R[:, 0] == m
    print(f"   {n:5s} d_eff(P̂)={med(1,s):>7s} BᵀP̂B={med(2,s)} rand={med(3,s)} | d_eff(Q̂)={med(4,s):>7s} AQ̂Aᵀ={med(5,s)} rand={med(6,s)}")
