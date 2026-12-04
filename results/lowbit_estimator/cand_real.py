"""cand + θ on REAL captured side rows, driven through the real optimizer step (LowRankCurvatureWhitenLoRA.step, CPU).

cand + θ is the existing raw damped placement on the oi tracker (no emulation-side θ):
  lowrank_track="oi", start "first", floor, rebase, orth "cholqr2", lowrank_track_u_dtype=UDT,
  damped_placement="raw", damped_theta_rule="spectral", damped_G = c/√d  =>  θ₀ = c·tr T/d (raw units), deployed
  Y_θ = (D^½ (N/ℓ) D^½ + θ̃ I)⁻¹ with θ̃ = θ₀/(ℓ·Tmax) formed on the refresh schedule (every 20 steps) and held
  (`_dmp_sync_oi`, optim.py; dense-fp64 check in tests/test_damped_oi.py).

Row stream = results/polon_fa_tail/lowbit/fa_real.py exactly: step t's A-side gradient is the mean of 8 B16 batches
drawn by randperm(112) from a Generator seeded 5 (so the FA factors saved by fa_real.py saw the same rows).
Held-out rows: batches 112-119 and 120-127 as two B128 means (512 rows). The pair is Lora(d, 512, 256); its B side gets
fixed random gradients (not scored). At every multiple of 20 steps the deployed d-side operator is read from the step's
own apply functions (S with S Sᵀ = Y_θ, as tests/test_damped_oi.py `_factor`) and the step Y_θ G (rows) is saved.

usage: cand_real.py UDT SIDE NSTEP SAVE
"""
import json, math, os, sys, time
import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_lowrank_refresh_cholqr import PROD, Lora

UDT, SIDE, NSTEP, SAVE = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
C, K, R, DOUT = 0.1, 256, 256, 512
os.makedirs(SAVE, exist_ok=True)
X = torch.load(f"/mnt/ceph/users/nghosh/estimator_fa_T/rows562_seed21/{SIDE}.pt", map_location="cpu",
               weights_only=False, mmap=True)["X"]
D = X.shape[-1]
assert X.shape[1] == R
G = torch.cat([X[112:120].double().mean(0), X[120:128].double().mean(0)])      # (512, d) held-out rows


class M(nn.Module):
    def __init__(s):
        super().__init__(); s.l1 = Lora(D, DOUT, R)


torch.manual_seed(0)
m = M()
for p in m.parameters():
    nn.init.normal_(p, std=0.02)
o = LR(m, lr=1e-3, **PROD, lowrank_rank=K, lowrank_oversample=64, precond="one-sided", lowrank_refresh_every=20,
       lowrank_refresh_warmup=False, lowrank_state="fp32", cw_merged_fro=True,
       lowrank_track="oi", lowrank_track_start="first", lowrank_track_floor=True, lowrank_track_rebase=True,
       lowrank_track_orth="cholqr2", lowrank_track_u_dtype=UDT,
       damped_placement="raw", damped_theta_rule="spectral", damped_G=C / math.sqrt(D))
A = m.l1.lora_A["default"].weight
B = m.l1.lora_B["default"].weight
gsel = torch.Generator().manual_seed(5)
gb = torch.Generator().manual_seed(11)
skey = ((D, DOUT), "A") if ((D, DOUT), "A") in o._lr_store else next(k for k in o._lr_store if k[1] == "A")


def deployed_step():
    """Y_θ G from the step's own d-side factor: S = D_eff^-½ (I + V C Vᵀ) (`_rdinv_side`, `_lowrank_group`,
    `_lowrank_isqrt`), Y_θ = S Sᵀ; returns G S Sᵀ (512, d) fp64."""
    x = o.pair_state[0]["Q"].unsqueeze(0)
    Dm = o._rdinv_side([0], "A", x)[0].double()
    o._lr_cache = {}
    lr = o._lowrank_group([0])
    o._lr_cache = {}
    N = o._lowrank_isqrt(lr, "A", torch.eye(D).unsqueeze(0))[0].double()
    S = Dm[:, None] * N
    return (G @ S) @ S.T


t0 = time.time()
for t in range(1, NSTEP + 1):
    b = torch.randperm(112, generator=gsel)[:8]
    A.grad = X[b].float().mean(0).contiguous()                            # (r, d): the B128 step's A-side rows
    B.grad = torch.randn(DOUT, R, generator=gb) * 1e-3
    o.damped_observe_tokens(1.0)
    o.step()
    if t % 20 == 0:
        st = o._lr_store[skey]
        Y = deployed_step()
        U = o._oi_U(st)[0]
        torch.save(dict(Y=Y.float(), U=U.clone(), K=st["oiK"][0].clone(), l=st["oil"][0].clone(),
                        Xth=st["Xth"][0].clone(), q=o.pair_state[0]["Q"].clone(), XLh=st["XLh"][0].clone(),
                        XC=st["XC"][0].clone()), f"{SAVE}/cand_{UDT}_{SIDE}_s{t}.pt")
        orth = (U.T @ U - torch.eye(K)).abs().max().item()
        print(json.dumps(dict(udt=UDT, side=SIDE, d=D, step=t, level=st["oil"][0].item(),
                              K_over_l_max=(st["oiK"][0] / st["oil"][0]).max().item(),
                              K_over_l_min=(st["oiK"][0] / st["oil"][0]).min().item(), theta_tilde=st["Xth"][0].item(),
                              UtU_minus_I_max=orth, sec=round(time.time() - t0, 1))), flush=True)
