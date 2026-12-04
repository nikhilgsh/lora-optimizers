"""FA tail on REAL captured side rows (rows562_seed21: X (128 B16 batches, r=256, d)). One optimizer step = a B128 batch,
the mean of 8 B16 batches drawn without replacement from batches 0..111 (a fresh draw per step: 80 steps from 112 batches,
so batches are reused across steps). Fresh rows for scoring: batches 112..127 as two B128 means (512 rows).
Arms: fp32 | a (bf16 RN) | k8 (bf16 interval 1, then resid8) | m8 (fp32 interval 1, then resid8) | c8 (resid8 throughout).
TF32 emulated on the sketch rows and the refresh matmuls. Saves (U', K', Dw) per refresh for the step error."""
import sys, os, json, torch
from torch import nn
sys.path.insert(0, "/mnt/home/nghosh/lora")  # bootstrap: test helpers live in tests/
from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_lowrank_refresh_cholqr import PROD, Lora

ARM, SIDE = sys.argv[1], sys.argv[2]
PSHIFT = int(os.environ.get("PSHIFT", "0")); SAVE = os.environ["SAVE"]
C, K, P, cb, R = 0.1, 256, 64, 0.99, 256
RES = ARM in ("k8", "m8", "c8", "n4", "n1")
NREF = int(os.environ.get("NREF", "4"))
if PSHIFT:
    _pc, _gc = LR._probe_columns, LR._gen_columns
    LR._probe_columns = staticmethod(lambda i, side, step, d, p: _pc(i, side, step + 100003 * PSHIFT, d, p))
    LR._gen_columns = lambda self, i, side, gstep, d, p, dev: _gc(self, i, side, gstep + 100003 * PSHIFT, d, p, dev)
def tf32(x):
    i = x.float().contiguous().view(torch.int32)
    return ((i + 0x1000) & ~0x1FFF).view(torch.float32)
_mm = torch.Tensor.__matmul__
def mm_tf32(a, b):
    if torch.is_tensor(b) and a.dtype == torch.float32 and b.dtype == torch.float32:
        return _mm(tf32(a), tf32(b))
    return _mm(a, b)

X = torch.load(f"/mnt/ceph/users/nghosh/estimator_fa_T/rows562_seed21/{SIDE}.pt", map_location="cpu",
               weights_only=False, mmap=True)["X"]
D = X.shape[-1]
class M(nn.Module):
    def __init__(s):
        super().__init__(); s.l1 = Lora(D, 512, 16)
torch.manual_seed(0)
o = LR(M(), lr=1e-2, **PROD, lowrank_rank=K, lowrank_oversample=P, lowrank_refresh_every=10**9,
       lowrank_state="compact" if RES else "fp32", lowrank_ny_store="resid8" if RES else "dense", precond="one-sided",
       lowrank_damping_ref="mean", lowrank_damping=C, lowrank_fa_tail=True)
idxs, gkey = next(iter(o._lr_groups.items())); side, dkey = "A", "Q"
s = o._lr_store[(gkey, side)]; j, i = 0, idxs[0]
gsel = torch.Generator().manual_seed(5)
q = torch.zeros(D, dtype=torch.float64)
Nyd = torch.zeros(D, K + P, dtype=torch.float64)
dense_until = {"fp32": 10**9, "a": 10**9, "k8": 20, "m8": 20, "c8": 0, "n4": 4, "n1": 1}[ARM]
bf = lambda Y: Y.float().to(torch.bfloat16).double()
out = []
for t in range(1, 20 * NREF + 1):
    o._lr_cache = {}
    Dw = s["Dw"][j].double()
    Om = o._probe(o.pair_state[i], side, o._U(s)[j], o._G(s, idxs, side)[j]).double()
    b = torch.randperm(112, generator=gsel)[:8]           # rows cycle: 112 batches reused across steps
    Z = X[b].double().mean(0) / R ** 0.5                       # (r, d): the B128 step's side rows / √r
    q = cb * q + (1 - cb) * Z.square().sum(0)
    Zw = tf32(Z / Dw.sqrt()).double()
    inc = Zw.T @ tf32(Zw @ tf32(Om).double()).double()
    if t <= dense_until:
        Nyd = cb * Nyd + (1 - cb) * inc
        if ARM in ("a", "k8"):
            Nyd = bf(Nyd)
    else:
        o._ny_ema(s, inc.float().unsqueeze(0), cb)
    if t % 20 == 0 or t == dense_until and ARM in ('n4', 'n1'):
        o.pair_state[i][dkey].copy_(q)
        x = q / q.max()
        Y = Nyd.float().unsqueeze(0) if t <= dense_until else None
        torch.Tensor.__matmul__ = mm_tf32
        try:
            fit = o._refresh_fit(idxs, [j], side, dkey, s, t, Y=Y)
            o._refresh_write(idxs, [j], side, s, t, *fit)
        finally:
            torch.Tensor.__matmul__ = _mm
        o._lr_cache = {}
        if not RES:                                   # dense arms carry the re-seed in their own Nyd
            Nyd = s["Ny"][j].double()
            if ARM == "a": Nyd = bf(Nyd)
        h = s["fah"][j].double(); thr = s["fat"][j].double()
        m = (x + thr - h) / thr
        torch.save(dict(U=o._U(s)[j].clone(), K=s["K"][j].clone(), Dw=s["Dw"][j].clone()),
                   f"{SAVE}/{ARM}_{SIDE}_p{PSHIFT}_s{t}.pt")
        print(json.dumps(dict(arm=ARM, side=SIDE, d=D, p=PSHIFT, step=t, min=m.min().item(), median=m.median().item(),
                              frac_neg=(m < 0).double().mean().item(), x_over_theta=(1 / thr).item())), flush=True)
