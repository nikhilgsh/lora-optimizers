"""Compact-state resid arms (int8-dequantized U' as the step reads it; the optimizer's own _ny_set/_ny_ema/_ny_get).
Arms: cq resid8 | iq resid8+guard | eq resid4-SR | g resid4-SR+warmup | h resid4-SR+guard. TF32 emulated as fa_arms.py."""
import sys, os, json, torch
from torch import nn
sys.path.insert(0, "/mnt/home/nghosh/lora")  # bootstrap: test helpers live in tests/
from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_lowrank_refresh_cholqr import PROD, Lora

ARM, D, SEED = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
C, K, P, R, cb = 0.1, 256, 64, 16, 0.99
store = "resid8" if ARM.endswith("8") else "resid4"
SR = ARM.endswith("4"); GUARD_ON = False; WARM = False
KDENSE = ARM.startswith("k"); PERROW = "l" in ARM
rng = torch.Generator().manual_seed(100 + SEED)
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


def tf32(x):
    i = x.float().contiguous().view(torch.int32)
    return ((i + 0x1000) & ~0x1FFF).view(torch.float32)

_q8 = LR._q8.__func__
def q8_sr(cls, U, levels=127):
    if levels != 7:
        return _q8(cls, U, levels)
    n, d, k = U.shape
    nb = -(-d // cls._QB)
    V = torch.zeros((n, nb * cls._QB, k), dtype=U.dtype, device=U.device); V[:, :d] = U
    V = V.view(n, nb, cls._QB, k)
    sc = V.abs().amax(2).clamp_min(1e-30) / levels
    y = torch.floor(V / sc.unsqueeze(2) + torch.rand(V.shape, generator=rng)).clamp_(-levels, levels)
    return y.to(torch.int8).view(n, nb * cls._QB, k), sc
_dq8 = LR._dq8.__func__
L_COLS = 256 + 64
def q8_any(cls, U, levels=127):
    if U.shape[-1] != L_COLS or not PERROW:
        return q8_sr(cls, U, levels) if SR else _q8(cls, U, levels)
    sc = U.abs().amax(-1, keepdim=True).clamp_min(1e-30) / levels          # (n, d, 1): one scale per row
    y = U / sc
    y = torch.floor(y + torch.rand(y.shape, generator=rng)) if (SR and levels == 7) else y.round()
    return y.clamp_(-levels, levels).to(torch.int8), sc
def dq8_any(cls, q, sc, d):
    if sc.shape[-1] == 1 and sc.shape[1] == q.shape[1]:
        return (q.float() * sc)[:, :d]
    return _dq8(cls, q, sc, d)
LR._q8 = classmethod(q8_any); LR._dq8 = classmethod(dq8_any)

_mm = torch.Tensor.__matmul__
def mm_tf32(a, b):
    if torch.is_tensor(b) and a.dtype == torch.float32 and b.dtype == torch.float32:
        return _mm(tf32(a), tf32(b))
    return _mm(a, b)
_rr = LR._refresh_rr
def rr_guard(self, G, Mf, lamf, cdiag, eye, step, side):
    Qg, Kf, core, res = _rr(self, G, Mf, lamf, cdiag, eye, step, side)
    if cdiag is None:
        return Qg, Kf, core, res
    dl = ((Qg @ core) * Qg).sum(-1)
    Dsc = torch.where(dl > cdiag, (cdiag / dl.clamp_min(1e-30)).sqrt(), torch.ones_like(dl))
    over = dl > cdiag
    GST.append((over.float().mean().item(), (dl / cdiag).max().item(),
                (dl / cdiag)[over].median().item() if bool(over.any()) else 1.0))
    return _rr(self, Dsc.unsqueeze(-1) * G, Mf, lamf, cdiag, eye, step, side)
GST = []

class M(nn.Module):
    def __init__(s, D):
        super().__init__(); s.l1 = Lora(D, 512, R)

torch.manual_seed(SEED)
o = LR(M(D), lr=1e-2, **PROD, lowrank_rank=K, lowrank_oversample=P, lowrank_refresh_every=10**9,
       lowrank_state="compact", lowrank_ny_store=store, precond="one-sided",
       lowrank_damping_ref="mean", lowrank_damping=C, lowrank_fa_tail=True)
g = torch.Generator().manual_seed(1 + 1000 * SEED)
sc = (torch.arange(1, D + 1, dtype=torch.float64) ** -0.5)[torch.randperm(D, generator=g)]
Lf = torch.randn(D, 8, generator=g, dtype=torch.float64) * sc[:, None]
def rows():
    return (torch.randn(R, D, generator=g, dtype=torch.float64) * sc
            + torch.randn(R, 8, generator=g, dtype=torch.float64) @ Lf.T) / R ** 0.5
idxs, gkey = next(iter(o._lr_groups.items())); side, dkey = "A", "Q"
s = o._lr_store[(gkey, side)]; j, i = 0, idxs[0]
q = torch.zeros(D, dtype=torch.float64)
due = {20, 40, 60, 80}
Nyd = torch.zeros(D, L_COLS, dtype=torch.float64)
BLK = []
for t in range(1, 81):
    o._lr_cache = {}
    Dw = s["Dw"][j].double()
    Om = o._probe(o.pair_state[i], side, o._U(s)[j], o._G(s, idxs, side)[j]).double()
    Z = rows()
    q = cb * q + (1 - cb) * Z.square().sum(0)
    Zw = tf32(Z / Dw.sqrt()).double()
    inc = Zw.T @ tf32(Zw @ tf32(Om).double()).double()
    if KDENSE and t <= 20:                                # (k): dense bf16 RN until the first refresh
        Nyd = (cb * Nyd + (1 - cb) * inc).float().to(torch.bfloat16).double()
    else:
        o._ny_ema(s, inc.float().unsqueeze(0), cb)          # the optimizer's own resid EMA (int8 U' split)
    if t in due:
        o.pair_state[i][dkey].copy_(q)
        x = q / q.max()
        o._lr_cache = {}; GST.clear()
        torch.Tensor.__matmul__ = mm_tf32
        if GUARD_ON: LR._refresh_rr = rr_guard
        try:
            if t > 20:   # block check on the stored residual: per 64-row block, max row amplitude / median row amplitude
                Rr = LR._dq8(s['Nyq'], s['Nys'], D)[0].abs().amax(-1)
                bl = Rr[: D // 64 * 64].view(-1, 64)
                rat = bl.amax(1) / bl.median(1).values.clamp_min(1e-30)
                BLK[:] = [rat.median().item(), rat.max().item()]
            fit = o._refresh_fit(idxs, [j], side, dkey, s, t, Y=(Nyd.float().unsqueeze(0) if (KDENSE and t == 20) else None))
            o._refresh_write(idxs, [j], side, s, t, *fit)            # re-seed stored via _ny_set on the int8 U'
        finally:
            torch.Tensor.__matmul__ = _mm; LR._refresh_rr = _rr
        o._lr_cache = {}
        h = s["fah"][j].double(); thr = s["fat"][j].double()
        m = (x + thr - h) / thr
        Ud = o._U(s)[j].double(); Kd = s['K'][j].double(); Psi = s['Dw'][j].double() / q.max()
        rho = Psi * (1 + (Ud.square() * (Kd - 1)).sum(1)) / (x + thr)
        save_fac(o, s, j, t, dict(q=q.clone()))
        print(json.dumps(dict(arm=ARM, D=D, seed=SEED, step=t, refresh=t // 20 if t % 20 == 0 else 0,
                              min=m.min().item(), median=m.median().item(),
                              frac_neg=(m < 0).double().mean().item(), rho_med=rho.median().item(), rho_max=rho.max().item(), rho_min=rho.min().item(), guard=GST[:1], blk=list(BLK))), flush=True)
