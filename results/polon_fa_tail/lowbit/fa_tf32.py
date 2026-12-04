"""Emulate GPU TF32 on CPU: (a) the sketch rows rounded to TF32 (sketch increments), q exact; (b) every `@`/bmm in the
refresh with operands rounded to TF32; (c) Ny stored bf16 (compact). Reports the FA unfloored margin per refresh."""
import sys, os, json, torch
from torch import nn
sys.path.insert(0, "/mnt/home/nghosh/lora")  # bootstrap: test helpers live in tests/
from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_lowrank_refresh_cholqr import PROD, Lora

def tf32(x):
    if x.dtype != torch.float32: return x
    i = x.contiguous().view(torch.int32)
    i = (i + 0x1000) & ~0x1FFF
    return i.view(torch.float32)

SK = os.environ.get("SK", "tf32")       # sketch rows: fp32 | tf32
RF = os.environ.get("RF", "tf32")       # refresh matmuls: fp32 | tf32
NY = os.environ.get("NY", "bf16")       # sketch storage
NIT = int(os.environ.get("NIT", "2"))
C, K, P, R, NSTEP = 0.1, 256, 64, 16, 20
_mm = torch.Tensor.__matmul__
def mm_tf32(a, b):
    return _mm(tf32(a), tf32(b)) if (torch.is_tensor(b) and a.dtype == torch.float32 and b.dtype == torch.float32) else _mm(a, b)

class M(nn.Module):
    def __init__(s, D):
        super().__init__(); s.l1 = Lora(D, 512, R)

def run(D, alpha):
    torch.manual_seed(0)
    o = LR(M(D), lr=1e-2, **PROD, lowrank_rank=K, lowrank_oversample=P, lowrank_refresh_every=10**9,
           lowrank_state="fp32", precond="one-sided", lowrank_damping_ref="mean", lowrank_damping=C, lowrank_fa_tail=True)
    g = torch.Generator().manual_seed(1)
    sc = (torch.arange(1, D + 1, dtype=torch.float64) ** (-alpha / 2))[torch.randperm(D, generator=g)]
    Lf = torch.randn(D, 8, generator=g, dtype=torch.float64) * sc[:, None]
    cb = 0.99
    def rows():
        return (torch.randn(R, D, generator=g, dtype=torch.float64) * sc
                + torch.randn(R, 8, generator=g, dtype=torch.float64) @ Lf.T) / R ** 0.5
    idxs, gkey = next(iter(o._lr_groups.items())); side, dkey = "A", "Q"
    s = o._lr_store[(gkey, side)]; j, i = 0, idxs[0]
    q = torch.zeros(D, dtype=torch.float64)
    # the sketch as the optimizer carries it: Ny (D, l) in Dw coordinates
    Ny = torch.zeros(D, K + P, dtype=torch.float64)
    for it in range(NIT):
        Dw = s["Dw"][j].double()
        Om = o._probe(o.pair_state[i], side, o._U(s)[j], o._G(s, idxs, side)[j]).double()
        if it > 0:
            Ny = s["Ny"][j].double()
            if NY == "seed": Ny = Ny.float().to(torch.bfloat16).double()
        for t in range(NSTEP):
            Z = rows()
            q = cb * q + (1 - cb) * Z.square().sum(0)
            Zw = Z / Dw.sqrt()
            if SK == "tf32":
                Zw = tf32(Zw.float()).double(); Omr = tf32(Om.float()).double()
                inc = Zw.T @ tf32((Zw @ Omr).float()).double()
            else:
                inc = Zw.T @ (Zw @ Om)
            Ny = cb * Ny + (1 - cb) * inc
            if NY == "bf16":
                Ny = Ny.float().to(torch.bfloat16).double()
        o.pair_state[i][dkey].copy_(q)
        x = q / q.max(); th = C * x.mean()
        o._fa_stats = []
        if RF == "tf32": torch.Tensor.__matmul__ = mm_tf32
        try:
            fit = o._refresh_fit(idxs, [j], side, dkey, s, it + 1, Y=Ny.float().unsqueeze(0))
            o._refresh_write(idxs, [j], side, s, it + 1, *fit)
        finally:
            torch.Tensor.__matmul__ = _mm
        o._lr_cache = {}
        st = o._fa_stats[0]
        um = st[2]
        print(json.dumps(dict(SK=SK, RF=RF, NY=NY, D=D, alpha=alpha, refresh=it + 1, x_over_theta_max=(1 / th).item(),
                              unfloored_min=um.min().item(), floor_frac=st[3].item())), flush=True)

for D in [int(v) for v in sys.argv[1].split(",")]:
    run(D, float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
