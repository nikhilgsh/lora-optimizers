"""Does polon's msign normalizer concentrate? S_A = M_A Q̂⁻¹ M_Aᵀ vs C_B = Bᵀ P̂ B (Kronecker model: E S_A = d_in·C_B);
S_B = M_Bᵀ P̂⁻¹ M_B vs C_A = A Q̂ Aᵀ. Scale-free residual min_c ||S − cC||/||S||; null = random rotation of C."""
import sys, torch, numpy as np
from pathlib import Path
from safetensors.torch import load_file
import ml_utils.checkpoint as mc
exec(open(Path(__file__).parent / "wbal2.py").read().split("for step in sys.argv")[0].replace('A0 = {', 'A0x = {'))
def inv_gram(M, diag, e, side):   # M Q̂⁻¹ Mᵀ, Q̂ = √D (I + U(K−1)Uᵀ) √D  =>  Q̂⁻¹ = D^-½ (I + U(1/K − 1)Uᵀ) D^-½
    X = M / (diag / diag.max() + delta).sqrt().unsqueeze(0); G = X @ X.T
    if f"lrUq_{side}" in e:
        XU = X @ U_of(e, side, M.shape[1]); G = G + (XU * (1 / e[f"lrK_{side}"].float() - 1).unsqueeze(0)) @ XU.T
    return G
for step in sys.argv[1:]:
    C = root / f"ckpt_step{step}"; st = mc.load_state(C, name="optimizer")["pair_state"]
    ad = load_file(str(C / "adapter" / "adapter_model.safetensors")); rows = []
    for i in range(len(st)):
        l, m = divmod(i, 7); e = st[i]; tag = f"layers.{l}.{mods[m]}"
        A = ad[next(k for k in ad if f"{tag}.lora_A" in k)].float(); B = ad[next(k for k in ad if f"{tag}.lora_B" in k)].float()
        if i == 0 and "lrUq_A" in e:
            U = U_of(e, "A", A.shape[1]); print("U_A orthonormality err", (U.T @ U - torch.eye(U.shape[1])).norm().item() / U.shape[1] ** .5)
        SA, CB = inv_gram(e["m_A"].float(), e["Q"].float(), e, "A"), gram(B.T, e["P"].float(), e, "B")
        SB, CA = inv_gram(e["m_B"].float().T, e["P"].float(), e, "B"), gram(A, e["Q"].float(), e, "A")
        g = torch.Generator().manual_seed(i); R = torch.linalg.qr(torch.randn(CA.shape[0], CA.shape[0], generator=g))[0]
        rows.append(dict(A_vs_CB=shape(SA, CB), A_null=shape(SA, R @ CB @ R.T), A_vs_BtB=shape(SA, B.T @ B),
                         B_vs_CA=shape(SB, CA), B_null=shape(SB, R @ CA @ R.T), B_vs_AAt=shape(SB, A @ A.T),
                         effrank_SA=iso(SA)))
    print(step, "  ".join(f"{k} {np.median([r[k] for r in rows]):.2f}" for k in rows[0]))
