"""Staleness of an early metric: A* = msign(R Q̂_t0^{1/2}) Q̂_t0^{-1/2} (whitened-orthonormal under Q̂_t0), measured as
iso(A* Q̂_t A*ᵀ) at later t; compared with a random A0-like Gaussian and with the trained A_t. Mirror for B with P̂."""
import torch, numpy as np
from pathlib import Path
from safetensors.torch import load_file
import ml_utils.checkpoint as mc
exec(open(Path(__file__).parent / "wbal2.py").read().split("for step in sys.argv")[0].replace('A0 = {', 'A0x = {'))
def msign(X):
    U, _, Vh = torch.linalg.svd(X.double(), full_matrices=False); return (U @ Vh).float()
def apply_pow(F, diag, e, side, p):   # F Q̂^p for Q̂ = √D (I + U(K−1)Uᵀ) √D, p = ±1/2 (exact when D commutes w/ UUᵀ; else the factored form)
    Dp = (diag / diag.max() + delta) ** (p / 2); X = F * Dp.unsqueeze(0)
    if f"lrUq_{side}" in e:
        U = U_of(e, side, F.shape[1]); XU = X @ U; X = X + (XU * (e[f"lrK_{side}"].float() ** p - 1).unsqueeze(0)) @ U.T
    return X * Dp.unsqueeze(0)
steps = (112, 281, 562, 1125)
st = {s: mc.load_state(root / f"ckpt_step{s}", name="optimizer")["pair_state"] for s in steps}
ad = {s: load_file(str(root / f"ckpt_step{s}" / "adapter" / "adapter_model.safetensors")) for s in steps}
idx = list(range(0, 112, 4))           # 28 pairs, every module type across layers
res = {}
for i in idx:
    l, m = divmod(i, 7); tag = f"layers.{l}.{mods[m]}"
    kA = next(k for k in ad[112] if f"{tag}.lora_A" in k); kB = kA.replace("lora_A", "lora_B")
    r, din = ad[112][kA].shape; dout = ad[112][kB].shape[0]
    g = torch.Generator().manual_seed(i)
    RA, RB = torch.randn(r, din, generator=g), torch.randn(r, dout, generator=g)
    e0 = st[112][i]
    As = apply_pow(msign(apply_pow(RA, e0["Q"].float(), e0, "A", 0.5)), e0["Q"].float(), e0, "A", -0.5)
    Bs = apply_pow(msign(apply_pow(RB, e0["P"].float(), e0, "B", 0.5)), e0["P"].float(), e0, "B", -0.5)   # Bᵀ form
    for t in steps:
        e = st[t][i]; A = ad[t][kA].float(); B = ad[t][kB].float()
        row = dict(Astar=iso(gram(As, e["Q"].float(), e, "A")), Arand=iso(gram(RA, e["Q"].float(), e, "A")), Atrained=iso(gram(A, e["Q"].float(), e, "A")),
                   Bstar=iso(gram(Bs, e["P"].float(), e, "B")), Brand=iso(gram(RB, e["P"].float(), e, "B")), Btrained=iso(gram(B.T, e["P"].float(), e, "B")))
        for k, v in row.items(): res.setdefault((t, k), []).append(v)
for t in steps:
    print(t, "  ".join(f"{k} {np.median(res[(t, k)]):.2f}" for k in ("Astar", "Arand", "Atrained", "Bstar", "Brand", "Btrained")))
