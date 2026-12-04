"""Sketch-storage arms for the FA tail, CPU emulation. TF32 emulated on the sketch rows and the refresh matmuls.
Arms: fp32 | a bf16-RN | b bf16-SR | c resid8 | d resid4 | e resid4-SR | f bf16-RN + refresh guard.
Output: one JSON line per refresh with the side's per-coordinate unfloored margin (x + θ - h)/θ (min, median, frac<0)."""
import sys, os, json, torch
from torch import nn
sys.path.insert(0, "/mnt/home/nghosh/lora")  # bootstrap: test helpers live in tests/
from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_lowrank_refresh_cholqr import PROD, Lora

ARM, D, SEED = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
JT = os.environ.get("JTAIL") == "1"
PSHIFT = int(os.environ.get("PSHIFT", "0"))          # probe re-draw (same rows, different Nyström probe)
if PSHIFT:
    _pc, _gc = LR._probe_columns, LR._gen_columns
    LR._probe_columns = staticmethod(lambda i, side, step, d, p: _pc(i, side, step + 100003 * PSHIFT, d, p))
    LR._gen_columns = lambda self, i, side, gstep, d, p, dev: _gc(self, i, side, gstep + 100003 * PSHIFT, d, p, dev)
SAVE = os.environ.get("SAVE")
def save_fac(o, s, j, step, extra):
    if SAVE:
        torch.save(dict(U=o._U(s)[j].clone(), K=s["K"][j].clone(), Dw=s["Dw"][j].clone(), **extra),
                   f"{SAVE}/{ARM}_{D}_{SEED}_p{PSHIFT}_s{step}.pt")

NIT, C, K, P, R, NSTEP, cb = 4, 0.1, 256, 64, 16, 20, 0.99
rng = torch.Generator().manual_seed(100 + SEED)

def tf32(x):
    i = x.float().contiguous().view(torch.int32)
    return ((i + 0x1000) & ~0x1FFF).view(torch.float32)

def bf16(x, sr=False):
    i = x.float().contiguous().view(torch.int32)
    if sr:
        i = i + torch.randint(0, 1 << 16, i.shape, generator=rng, dtype=torch.int32)
        return (i & ~0xFFFF).view(torch.float32).double()
    return x.float().to(torch.bfloat16).double()

def q_lev(Rm, lev, sr=False):
    """LR._q8 with `lev` levels per sign (block 64 rows, absmax scale); sr: stochastic rounding. Returns dequantized."""
    if not sr:
        q, sc = LR._q8(Rm.float().unsqueeze(0), lev)
        return LR._dq8(q, sc, Rm.shape[0])[0].double()
    d, l = Rm.shape
    nb = -(-d // LR._QB)
    V = torch.zeros(nb * LR._QB, l, dtype=torch.float32); V[:d] = Rm.float()
    V = V.view(nb, LR._QB, l)
    sc = V.abs().amax(1, keepdim=True).clamp_min(1e-30) / lev
    y = V / sc
    y = torch.floor(y + torch.rand(y.shape, generator=rng)).clamp(-lev, lev)
    return (y * sc).view(nb * LR._QB, l)[:d].double()

_mm = torch.Tensor.__matmul__
def mm_tf32(a, b):
    if torch.is_tensor(b) and a.dtype == torch.float32 and b.dtype == torch.float32:
        return _mm(tf32(a), tf32(b))
    return _mm(a, b)

_rr = LR._refresh_rr
def rr_guard(self, G, Mf, lamf, cdiag, eye, step, side):
    """(f) zero-state guard: rows where diag R_low > x/Ψ_o are scaled so diag R_low <= x/Ψ_o (G -> D G, R_low -> D R_low D)."""
    Qg, Kf, core, res = _rr(self, G, Mf, lamf, cdiag, eye, step, side)
    if cdiag is None:
        return Qg, Kf, core, res
    dl = ((Qg @ core) * Qg).sum(-1)
    Dsc = torch.where(dl > cdiag, (cdiag / dl.clamp_min(1e-30)).sqrt(), torch.ones_like(dl))
    GUARD.append(((dl > cdiag).float().mean().item(), (dl / cdiag).max().item()))
    return _rr(self, Dsc.unsqueeze(-1) * G, Mf, lamf, cdiag, eye, step, side)
GUARD = []

class M(nn.Module):
    def __init__(s, D):
        super().__init__(); s.l1 = Lora(D, 512, R)

torch.manual_seed(SEED)
o = LR(M(D), lr=1e-2, **PROD, lowrank_rank=K, lowrank_oversample=P, lowrank_refresh_every=10**9,
       lowrank_state="fp32", precond="one-sided", lowrank_damping_ref="mean", lowrank_damping=C, lowrank_fa_tail=True)
g = torch.Generator().manual_seed(1 + 1000 * SEED)
sc = (torch.arange(1, D + 1, dtype=torch.float64) ** -0.5)[torch.randperm(D, generator=g)]
Lf = torch.randn(D, 8, generator=g, dtype=torch.float64) * sc[:, None]
def rows():
    return (torch.randn(R, D, generator=g, dtype=torch.float64) * sc
            + torch.randn(R, 8, generator=g, dtype=torch.float64) @ Lf.T) / R ** 0.5
idxs, gkey = next(iter(o._lr_groups.items())); side, dkey = "A", "Q"
s = o._lr_store[(gkey, side)]; j, i = 0, idxs[0]
q = torch.zeros(D, dtype=torch.float64)
z = torch.zeros(D, dtype=torch.float64)
_fat = LR._fa_tail
def fa_tail_j(self, s_, jt, U_, kap, fa):
    cr, psi_o, th_, xr, qmax, res = fa
    Uf, kf = U_.float(), kap.float()
    h_ = psi_o * (Uf.square() * (kf - 1.0).unsqueeze(-2)).sum(-1)
    zx = (ZCUR / qmax.double()).float()
    return _fat(self, s_, jt, U_, kap, (cr, psi_o, th_, zx + h_, qmax, res))   # raw_tail = z + θ
l = K + P
resid = ARM in ("c", "d", "e"); lev = 127 if ARM == "c" else 7; srR = ARM == "e"
Ny = torch.zeros(D, l, dtype=torch.float64)                  # dense arms
Cc = torch.zeros(K, l, dtype=torch.float64); Rq = torch.zeros(D, l, dtype=torch.float64)   # resid arms
for it in range(NIT):
    Dw = s["Dw"][j].double()
    U = o._U(s)[j].double()
    Om = o._probe(o.pair_state[i], side, o._U(s)[j], o._G(s, idxs, side)[j]).double()
    if it > 0:                                               # the FA re-seed, stored the arm's way
        Ns = s["Ny"][j].double()
        if resid:                                            # as _ny_set: C = UᵀNy, R = q(Ny - U C)
            Cc = U.T @ Ns; Rq = q_lev(Ns - U @ Cc, lev, srR)
        elif ARM in ("a", "f"): Ny = bf16(Ns)
        elif ARM == "b": Ny = bf16(Ns, sr=True)
        else: Ny = Ns
    for t in range(NSTEP):
        Z = rows()
        q = cb * q + (1 - cb) * Z.square().sum(0)
        if JT:   # residual off the deployed head span, in Ψ coordinates (Dw = Ψ·qmax at the last refresh)
            Wr = Z / Dw.sqrt(); Wr = Wr - (Wr @ U) @ U.T
            z = cb * z + (1 - cb) * (Wr * Dw.sqrt()).square().sum(0)
        Zw = tf32(Z / Dw.sqrt()).double()
        inc = Zw.T @ tf32(Zw @ tf32(Om).double()).double()
        if resid:                                            # as _ny_ema
            ci = U.T @ inc
            Cc = cb * Cc + (1 - cb) * ci
            Rq = q_lev(cb * Rq + (1 - cb) * (inc - U @ ci), lev, srR)
        else:
            Ny = cb * Ny + (1 - cb) * inc
            if ARM in ("a", "f"): Ny = bf16(Ny)
            elif ARM == "b": Ny = bf16(Ny, sr=True)
    Y = (U @ Cc + Rq) if resid else Ny
    o.pair_state[i][dkey].copy_(q)
    x = q / q.max(); th = C * x.mean()
    o._fa_stats = []; GUARD.clear()
    torch.Tensor.__matmul__ = mm_tf32
    if ARM == "f": LR._refresh_rr = rr_guard
    if JT:
        globals()['ZCUR'] = z.unsqueeze(0); LR._fa_tail = fa_tail_j
    try:
        fit = o._refresh_fit(idxs, [j], side, dkey, s, 20 * (it + 1), Y=Y.float().unsqueeze(0))
        o._refresh_write(idxs, [j], side, s, 20 * (it + 1), *fit)
    finally:
        torch.Tensor.__matmul__ = _mm; LR._refresh_rr = _rr; LR._fa_tail = _fat
    o._lr_cache = {}
    h = s["fah"][j].double(); thr = s["fat"][j].double()
    m = (x + thr - h) / thr
    save_fac(o, s, j, 20 * (it + 1), dict(q=q.clone()))
    Ud = o._U(s)[j].double(); Kd = s['K'][j].double(); Psi = s['Dw'][j].double() / q.max()
    rho = Psi * (1 + (Ud.square() * (Kd - 1)).sum(1)) / (x + thr)
    print(json.dumps(dict(arm=ARM, D=D, seed=SEED, refresh=it + 1, min=m.min().item(), median=m.median().item(),
                          frac_neg=(m < 0).double().mean().item(), x_over_theta=(1 / thr).item(),
                          guard=GUARD[:1], jt=JT, rho_min=rho.min().item(), rho_med=rho.median().item(), rho_max=rho.max().item(), psi_over_th_min=(Psi/thr).min().item())), flush=True)
