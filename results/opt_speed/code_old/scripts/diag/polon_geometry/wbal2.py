"""Whitened DISPLACEMENT balance: C_B = Bᵀ P̂ B vs C_ΔA = ΔA Q̂ ΔAᵀ, ΔA = A − A0 (A0 regenerated, seed 0)."""
import sys, torch, numpy as np
from pathlib import Path
from safetensors.torch import load_file
import ml_utils.checkpoint as mc
sp = Path(__file__).parent
exec(open(sp / "wbal.py").read().split("rows = []")[0].split("root = Path")[0])   # imports only
root = Path("/mnt/ceph/users/nghosh/lora_ckpt/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/task_1"); delta = 1e-4
mods = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
A0 = {k.split("model.layers.")[1].split(".lora_A")[0]: v for k, v in load_file("/mnt/ceph/users/nghosh/lora_ckpt/polon_geometry/A0.safetensors").items()}
def U_of(e, side, d):
    q, sc = e[f"lrUq_{side}"].float(), e[f"lrUs_{side}"].float(); dp, k = q.shape
    return (q.view(dp // 64, 64, k) * sc.unsqueeze(1)).view(dp, k)[:d]
def gram(F, diag, e, side):
    Ft = F * (diag / diag.max() + delta).sqrt().unsqueeze(0); G = Ft @ Ft.T
    if f"lrUq_{side}" in e:
        FU = Ft @ U_of(e, side, F.shape[1]); G = G + (FU * (e[f"lrK_{side}"].float() - 1).unsqueeze(0)) @ FU.T
    return G
def psqrt(M):
    e, V = torch.linalg.eigh(M.double()); return (V * e.clamp_min(0).sqrt()) @ V.T
def shape(X, Y):  # scale-free residual: min_c ||X − cY|| / ||X||
    c = (X * Y).sum() / (Y * Y).sum(); return ((X - c * Y).norm() / X.norm()).item()
def iso(M):
    e = torch.linalg.eigvalsh(M.double()).clamp_min(0); return (e.sum() ** 2 / (e ** 2).sum() / M.shape[0]).item()
for step in sys.argv[1:]:
    C = root / f"ckpt_step{step}"; st = mc.load_state(C, name="optimizer")["pair_state"]
    ad = load_file(str(C / "adapter" / "adapter_model.safetensors")); rows = []
    for i in range(len(st)):
        l, m = divmod(i, 7); e = st[i]; tag = f"{l}.{mods[m]}"
        A = ad[next(k for k in ad if f"layers.{tag}.lora_A" in k)].float(); B = ad[next(k for k in ad if f"layers.{tag}.lora_B" in k)].float()
        dA = A - A0[tag]
        CA, CdA, CB = gram(A, e["Q"].float(), e, "A"), gram(dA, e["Q"].float(), e, "A"), gram(B.T, e["P"].float(), e, "B")
        g = torch.Generator().manual_seed(i); R = torch.linalg.qr(torch.randn(CA.shape[0], CA.shape[0], generator=g))[0]
        sB, sdA = psqrt(CB), psqrt(CdA)
        rows.append(dict(shp_A=shape(CB, CA), shp_dA=shape(CB, CdA), shp_null=shape(CB, R @ CdA @ R.T),
                         sqrt_dA=shape(sB, sdA), sqrt_null=shape(sB, R.double() @ sdA @ R.double().T),
                         iso_A=iso(CA), iso_dA=iso(CdA), iso_B=iso(CB)))
    print(step, "  ".join(f"{k} {np.median([r[k] for r in rows]):.2f}" for k in rows[0]))
