import sys, torch, json
from torch import nn
sys.path.insert(0, "/mnt/home/nghosh/lora")  # bootstrap: run tests helpers from repo root
from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_lowrank_refresh_cholqr import PROD, Lora

C = 0.1
import os
MODE = os.environ.get("YMODE", "fp32")
def YMOD(Y):
    if MODE == "bf16": return Y.to(torch.bfloat16).float()
    if MODE.startswith("rel"):   # elementwise relative noise eps
        eps = float(MODE[3:]); g = torch.Generator().manual_seed(7)
        return (Y * (1 + eps * torch.randn(Y.shape, generator=g, dtype=Y.dtype))).float()
    return Y.float()
K, P = int(sys.argv[2]) if len(sys.argv) > 2 else 256, int(sys.argv[3]) if len(sys.argv) > 3 else 256
NSTEP = int(sys.argv[4]) if len(sys.argv) > 4 else 20
R = 16
alpha = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0   # column-scale decay exponent

class M(nn.Module):
    def __init__(s, D):
        super().__init__(); s.l1 = Lora(D, 512, R)

def run(D):
    torch.manual_seed(0)
    m = M(D)
    o = LR(m, lr=1e-2, **PROD, lowrank_rank=K, lowrank_oversample=P, lowrank_refresh_every=10**9,
           lowrank_state="fp32", precond="one-sided", lowrank_probe="rademacher",
           lowrank_damping_ref="mean", lowrank_damping=C, lowrank_fa_tail=True)
    g = torch.Generator().manual_seed(1)
    # rows: heavy-tailed column scales + a shared low-rank factor; EMA over NSTEP steps, r rows each
    sc = (torch.arange(1, D + 1, dtype=torch.float64) ** (-alpha / 2))[torch.randperm(D, generator=g)]
    Lf = torch.randn(D, 8, generator=g, dtype=torch.float64) * sc[:, None]
    cb = 0.99
    T = torch.zeros(D, D, dtype=torch.float64)
    for t in range(NSTEP):
        Gt = (torch.randn(R, D, generator=g, dtype=torch.float64) * sc
              + torch.randn(R, 8, generator=g, dtype=torch.float64) @ Lf.T)
        T = cb * T + (1 - cb) * Gt.T @ Gt / R
    out = {}
    for idxs, gkey in o._lr_groups.items():
        side, dkey = "A", "Q"
        s = o._lr_store[(gkey, side)]
        if s["Dw"].shape[-1] != D: continue
        j, i = 0, idxs[0]
        o.pair_state[i][dkey].copy_(T.diagonal())
        x = T.diagonal() / T.diagonal().max(); th = C * x.mean()
        for it in range(int(os.environ.get('NIT','1'))):
            Dw = s["Dw"][j].double()
            Om = o._probe(o.pair_state[i], side, o._U(s)[j], o._G(s, idxs, side)[j]).double()
            Y = (T / Dw.sqrt()[:, None] / Dw.sqrt()[None, :]) @ Om
            o._fa_stats = []
            fit = o._refresh_fit(idxs, [j], side, dkey, s, it + 1, Y=YMOD(Y).unsqueeze(0))
            # full-span (no k truncation) head diagonal from the same Kfull
            Qg, Kfull, fa = fit[1], fit[2], fit[-1]
            psi_o = fa[1]
            lam, V = torch.linalg.eigh(0.5 * (Kfull + Kfull.mT))
            Uall = Qg @ V
            hfull = psi_o * (Uall.square() * (lam - 1).unsqueeze(-2)).sum(-1)
            mfull = ((x.float() + th.float() - hfull[0]) / th.float())
            o._refresh_write(idxs, [j], side, s, it + 1, *fit)
            o._lr_cache = {}
            st = o._fa_stats[0]
            print(json.dumps(dict(D=D, it=it + 1, k=K, l=K + P, nstep=NSTEP, theta=th.item(),
                  max_over_mean_x=(1 / x.mean()).item(),
                  unfl_min=st[2].min().item(), unfl_med_sel_vs_full=None,
                  full_span_unfl_min=mfull.min().item(),
                  floor_frac=st[3].item())))
        break

for D in [int(v) for v in sys.argv[1].split(",")]:
    run(D)
