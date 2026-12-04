import sys, math, torch
sys.path.insert(0, "/mnt/home/nghosh/lora/.claude/worktrees/agent-a92a7d97dfee22da5/results/estimator_fa")
import foam_theta as F
from estimator_fa import f64, polon_refresh, warm_basis
side = sys.argv[1]; k = int(sys.argv[2])
T1, T2 = F.load(f"/mnt/ceph/users/nghosh/estimator_fa_T/step562_n512/{side}.pt")
d = T1.shape[0]; tb = T1.trace().item() / d; I = torch.eye(d, dtype=f64); dT = T1.diagonal()
for c in (0.01, 0.1, 1, 3, 10, 30):
    th = c * tb; Sig = T1 + th * I; Psi = dT + th; sq = Psi.sqrt()
    U0 = torch.linalg.qr(torch.randn(d, k, generator=torch.Generator().manual_seed(7), dtype=f64))[0]
    U, K, _ = polon_refresh(Sig / (sq[:, None] * sq[None, :]), U0, k, n_ref=3)
    C = sq[:, None] * (I + (U * (K - 1)) @ U.T) * sq[None, :]
    X = T2 + th * I
    hd = F.h_of(T1 + th * I, X - T1 - th * I)
    print(f"c {c}: emu h {F.h_of(C, X - C)}  dense h {hd}  K range {K.min().item():.3g} {K.max().item():.3g}  "
          f"‖Sig−C‖/‖Sig‖ {((Sig - C).norm() / Sig.norm()).item():.3f}", flush=True)
