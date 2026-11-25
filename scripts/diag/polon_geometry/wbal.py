"""Whitened balance of a polon checkpoint: C_B = Bᵀ P̂ B vs C_A = A Q̂ Aᵀ (Nyström diag+rank-k metric, as the step forms it)."""
import sys, json, torch, numpy as np
from pathlib import Path
from safetensors.torch import load_file
import ml_utils.checkpoint as mc
root = Path(sys.argv[1]); step = sys.argv[2]; delta = 1e-4
C = root / f"ckpt_step{step}"
st = mc.load_state(C, name="optimizer")["pair_state"]
ad = load_file(str(C / "adapter" / "adapter_model.safetensors"))
mods = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
def key(l, m, f): return next(k for k in ad if f"layers.{l}.{m}.lora_{f}" in k)
def U_of(e, side, d):
    q, sc = e[f"lrUq_{side}"].float(), e[f"lrUs_{side}"].float()
    dp, k = q.shape
    return (q.view(dp // 64, 64, k) * sc.unsqueeze(1)).view(dp, k)[:d]
def gram(F, diag, e, side):          # side A: F = A (r x d), returns Ã Ãᵀ + (ÃU)(K-1)(ÃU)ᵀ
    dmp = diag / diag.max() + delta
    Ft = F * dmp.sqrt().unsqueeze(0)
    G = Ft @ Ft.T
    if f"lrUq_{side}" in e:
        U = U_of(e, side, F.shape[1]); FU = Ft @ U
        G = G + (FU * (e[f"lrK_{side}"].float() - 1).unsqueeze(0)) @ FU.T
    return G
def rel(X, Y): return ((X - Y).norm() / (0.5 * (X.norm() + Y.norm()))).item()
rows = []
for i in range(len(st)):
    l, m = divmod(i, 7); e = st[i]
    A = ad[key(l, mods[m], "A")].float(); B = ad[key(l, mods[m], "B")].float()
    assert A.shape == e["m_A"].shape and B.shape == e["m_B"].shape, (i, A.shape, e["m_A"].shape)
    CA = gram(A, e["Q"].float(), e, "A")
    CB = gram(B.T, e["P"].float(), e, "B")          # Bᵀ P̂ B = (B̃ᵀ)(B̃ᵀ)ᵀ with F = Bᵀ
    BB, AA = B.T @ B, A @ A.T
    c = (CB * CA).sum() / (CA * CA).sum()            # best scalar: min_c ||C_B - c C_A||
    eB, eA = torch.linalg.eigvalsh(CB).flip(0), torch.linalg.eigvalsh(CA).flip(0)
    def shape(X, Y):
        cc = (X * Y).sum() / (Y * Y).sum(); return ((X - cc * Y).norm() / X.norm()).item()
    g = torch.Generator().manual_seed(i); R = torch.linalg.qr(torch.randn(CA.shape[0], CA.shape[0], generator=g))[0]
    nB, nA = eB / eB.sum(), eA / eA.sum()
    extra = dict(raw_shape=shape(BB, AA), null_wh_shape=shape(CB, R @ CA @ R.T),
                 wh_spec_shape=((nB - nA).norm() / nB.norm()).item(),
                 wh_eff_rank_B=(eB.sum()**2 / (eB**2).sum()).item(), wh_eff_rank_A=(eA.sum()**2 / (eA**2).sum()).item())
    rows.append(dict(**extra, pair=i, layer=l, mod=mods[m].split(".")[1],
        wh_rel=rel(CB, CA), wh_shape=((CB - c * CA).norm() / CB.norm()).item(), wh_trace_ratio=(CB.trace() / CA.trace()).item(),
        wh_spec_rel=rel(eB, eA), raw_rel=rel(BB, AA), raw_trace_ratio=(BB.trace() / AA.trace()).item(),
        has_lr=("lrUq_A" in e, "lrUq_B" in e)))
json.dump(rows, open(Path(sys.argv[3]), "w"))
def q(k): v = np.array([r[k] for r in rows]); return f"{k}: median {np.median(v):.3f}  [p10 {np.percentile(v,10):.3f}, p90 {np.percentile(v,90):.3f}]"
print(f"step {step}, {len(rows)} pairs, lowrank sides present (A,B) in pair0: {rows[0]['has_lr']}")
for k in ("wh_shape", "null_wh_shape", "wh_spec_shape", "raw_shape", "wh_eff_rank_B", "wh_eff_rank_A"): print(" ", q(k))
