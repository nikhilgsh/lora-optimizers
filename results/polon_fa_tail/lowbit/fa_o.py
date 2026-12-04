"""Arm (o) vs (m), (a), (c), fp32 on one data source, all arms in this one process (same rows, same probes).
usage: fa_o.py <source> <nref>   source = real:<side> | syn:<d>
Store emulation (fp32-state optimizer, refresh fed Y explicitly): fp32 dense | a bf16 RN | m fp32 interval 1 then resid8
| c resid8 from step 1 | o1/o4 resid8 from step 1 with the split basis V <- orth(Ny[:, :k]) every 1/4 steps in interval 1.
resid8 = fp32 core C = Vᵀ Ny plus the 64-row-block int8 residual (LR._q8), EMA as `_ny_ema`. TF32 emulated."""
import sys, os, json, time, copy, torch
from torch import nn
sys.path.insert(0, "/mnt/home/nghosh/lora")  # bootstrap: test helpers live in tests/
from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_lowrank_refresh_cholqr import PROD, Lora

SRC, NREF = sys.argv[1], int(sys.argv[2])
ARMS = os.environ.get("ARMS", "fp32,a,m,c,o1,o4").split(",")
C, K, P, cb, R = 0.1, 256, 64, 0.99, 256
L = K + P
def tf32(x):
    i = x.float().contiguous().view(torch.int32)
    return ((i + 0x1000) & ~0x1FFF).view(torch.float32)
_mm = torch.Tensor.__matmul__
def mm_tf32(a, b):
    if torch.is_tensor(b) and a.dtype == torch.float32 and b.dtype == torch.float32:
        return _mm(tf32(a), tf32(b))
    return _mm(a, b)
def q8(Rm):
    q, sc = LR._q8(Rm.float().unsqueeze(0), 127)
    return LR._dq8(q, sc, Rm.shape[0])[0].double()
bf = lambda Y: Y.float().to(torch.bfloat16).double()

# ── data ──
if SRC.startswith("real:"):
    X = torch.load(f"/mnt/ceph/users/nghosh/estimator_fa_T/rows562_seed21/{SRC[5:]}.pt", map_location="cpu",
                   weights_only=False, mmap=True)["X"]
    D = X.shape[-1]
    def make_rows():
        gsel = torch.Generator().manual_seed(5)
        def rows(t):     # B128 step: mean of 8 of batches 0..111, fresh draw per step (batches reused across steps)
            return X[torch.randperm(112, generator=gsel)[:8]].double().mean(0)
        return rows
    FRESH = torch.cat([X[112:120].double().mean(0), X[120:128].double().mean(0)])
else:
    D = int(SRC[4:])
    g0 = torch.Generator().manual_seed(3)
    base0 = torch.arange(1, D + 1, dtype=torch.float64) ** -1.0
    p0, p1 = torch.randperm(D, generator=g0), torch.randperm(D, generator=g0)
    L0 = torch.randn(D, 8, generator=g0, dtype=torch.float64) * base0[p0].sqrt().unsqueeze(1)
    L1 = torch.randn(D, 8, generator=g0, dtype=torch.float64) * base0[p1].sqrt().unsqueeze(1)
    def dist(a, n, g):   # e2e case: diffuse heavy-tailed rows + a rank-8 head, both moving over steps 1-20, scale x10
        sc = (base0[p0] ** (1 - a)) * (base0[p1] ** a) * 10 ** a
        Lt = ((1 - a) * L0 + a * L1) * 10 ** (a / 2) * 10
        return torch.randn(n, D, generator=g, dtype=torch.float64) * sc.sqrt() + \
               torch.randn(n, 8, generator=g, dtype=torch.float64) @ Lt.T
    def make_rows():
        g = torch.Generator().manual_seed(11)
        return lambda t: dist(min((t - 1) / 19, 1.0), R, g)
    FRESH = dist(1.0, 512, torch.Generator().manual_seed(99))

class M(nn.Module):
    def __init__(s):
        super().__init__(); s.l1 = Lora(D, 512, 16)
def orth(A):
    return torch.linalg.qr(A)[0]
def overlap(A, B):   # ‖orth(A)ᵀ orth(B)‖_F² / k
    return ((orth(A).T @ orth(B)).square().sum() / A.shape[1]).item()

def run(arm):
    torch.manual_seed(0)
    o = LR(M(), lr=1e-2, **PROD, lowrank_rank=K, lowrank_oversample=P, lowrank_refresh_every=10**9,
           lowrank_state="fp32", precond="one-sided", lowrank_damping_ref="mean", lowrank_damping=C, lowrank_fa_tail=True)
    idxs, gkey = next(iter(o._lr_groups.items())); side, dkey = "A", "Q"
    s = o._lr_store[(gkey, side)]; j, i = 0, idxs[0]
    rows = make_rows()
    q = torch.zeros(D, dtype=torch.float64)
    Nyx = torch.zeros(D, L, dtype=torch.float64)          # exact fp32/64 sketch (same probe), for the requant error
    Ny = torch.zeros(D, L, dtype=torch.float64)           # dense arms
    V = o._U(s)[j].double().clone()                       # resid split basis (U0 in interval 1)
    Cc = torch.zeros(K, L, dtype=torch.float64); Rq = torch.zeros(D, L, dtype=torch.float64)
    early = 4 if arm in ("n4", "n4dw1") else None
    resid = lambda t: arm in ("c", "o1", "o4") or (arm in ("m", "n4", "n4dw1") and t > 20) or (early is not None and t > early)
    every = {"o1": 1, "o4": 4}.get(arm)
    facs, info, flops = [], {}, 0.0
    t0 = time.time()
    for t in range(1, 20 * NREF + 1):
        o._lr_cache = {}
        Dw = s["Dw"][j].double()
        Om = o._probe(o.pair_state[i], side, o._U(s)[j], o._G(s, idxs, side)[j]).double()
        Z = rows(t) / R ** 0.5
        q = cb * q + (1 - cb) * Z.square().sum(0)
        Zw = tf32(Z / Dw.sqrt()).double()
        inc = Zw.T @ tf32(Zw @ tf32(Om).double()).double()
        Nyx = cb * Nyx + (1 - cb) * inc
        if resid(t):
            ci = V.T @ inc
            Cc = cb * Cc + (1 - cb) * ci
            Rq = q8(cb * Rq + (1 - cb) * (inc - V @ ci))
            if every and t <= 20 and t % every == 0 and t < 20:     # block power step on the EMA: re-split onto V_new
                rec = V @ Cc + Rq
                Vn = orth(rec[:, :K])
                Cc = Vn.T @ rec; Rq = q8(rec - Vn @ Cc); V = Vn
                flops += 2 * D * K * L * 2 + 2 * D * K * K
        else:
            Ny = cb * Ny + (1 - cb) * inc
            if arm == "a":
                Ny = bf(Ny)
        if early is not None and t == early:
            o.pair_state[i][dkey].copy_(q)
            if arm == "n4":          # the real early refresh: Dw -> Ψ·qmax, probe -> [U'|G], re-seed, then resid8 on U'
                torch.Tensor.__matmul__ = mm_tf32
                try:
                    fit = o._refresh_fit(idxs, [j], side, dkey, s, t, Y=Ny.float().unsqueeze(0))
                    o._refresh_write(idxs, [j], side, s, t, *fit)
                finally:
                    torch.Tensor.__matmul__ = _mm
                o._lr_cache = {}
                Ns = s["Ny"][j].double(); Nyx = Ns.clone()
                V = o._U(s)[j].double().clone(); Cc = V.T @ Ns; Rq = q8(Ns - V @ Cc)
            else:                    # n4dw1: the same step-4 head on a copy; Dw = 1, probe and sketch untouched
                snap = {k: v.clone() for k, v in s.items() if torch.is_tensor(v)}     # refresh, read, then restore
                pst = {k: v for k, v in o.pair_state[i].items()}
                torch.Tensor.__matmul__ = mm_tf32
                try:
                    fit = o._refresh_fit(idxs, [j], side, dkey, s, t, Y=Ny.float().unsqueeze(0))
                    o._refresh_write(idxs, [j], side, s, t, *fit)
                finally:
                    torch.Tensor.__matmul__ = _mm
                V = orth((s["Dw"][j].double() / q.max()).sqrt().unsqueeze(1) * o._U(s)[j].double())
                for k, v in snap.items():
                    s[k].copy_(v)
                o.pair_state[i].clear(); o.pair_state[i].update(pst)
                o._lr_cache = {}; o._fa_stats = []
                Cc = V.T @ Ny; Rq = q8(Ny - V @ Cc)
        if t in (4, 20):
            info[f"ovl_sketchU0_t{t}"] = Nyx[:, :K].clone()
        if t % 20 == 0:
            Y = (V @ Cc + Rq) if resid(t) else Ny
            if arm == 'p1' and t == 20:
                Y = Y * (1 + 1e-3 * torch.randn(Y.shape, generator=torch.Generator().manual_seed(17), dtype=Y.dtype))
            if t == 20:
                info["requant_rel_err_t20"] = ((Y - Nyx).norm() / Nyx.norm()).item()
                Vpre = V.clone()
            o.pair_state[i][dkey].copy_(q)
            x = q / q.max()
            torch.Tensor.__matmul__ = mm_tf32
            try:
                fit = o._refresh_fit(idxs, [j], side, dkey, s, t, Y=Y.float().unsqueeze(0))
                o._refresh_write(idxs, [j], side, s, t, *fit)
            finally:
                torch.Tensor.__matmul__ = _mm
            o._lr_cache = {}
            Ns = s["Ny"][j].double()                       # the FA re-seed, stored the arm's way
            Nyx = Ns.clone()
            if resid(t + 1):
                V = o._U(s)[j].double().clone(); Cc = V.T @ Ns; Rq = q8(Ns - V @ Cc)
            else:
                Ny = bf(Ns) if arm == "a" else Ns
            h = s["fah"][j].double(); thr = s["fat"][j].double()
            m = (x + thr - h) / thr
            U, Kk, Dw2 = o._U(s)[j].double().clone(), s["K"][j].double().clone(), s["Dw"][j].double().clone()
            facs.append(dict(t=t, U=U, K=Kk, Dw=Dw2, mmin=m.min().item(), mmed=m.median().item()))
            if t == 20:   # the refresh-1 head in raw coordinates (Dw = 1 in interval 1): span(Ψ^1/2 U')
                head = (Dw2 / q.max()).sqrt().unsqueeze(1) * U
                info["head1"] = head
                if every or arm == "c":
                    info["ovl_V_t20_vs_head1"] = overlap(Vpre, head)
    info["flops_resplit_per_step"] = flops / 19
    info["sec"] = time.time() - t0
    return facs, info

def apply_inv(f, G):
    U, Kk, Dw = f["U"], f["K"], f["Dw"]
    Dm = torch.diag(Kk - 1); W = G / Dw.sqrt()
    Mid = torch.linalg.solve(torch.eye(len(Kk), dtype=torch.float64) + (U.T @ U) @ Dm, U.T @ W.T)
    return (W.T - U @ (Dm @ Mid)).T / Dw.sqrt()

res = {a: run(a) for a in ARMS}
ref = res["fp32"][0]; head1 = res["fp32"][1]["head1"]
def apply_inv_raw(Psi, W, Dd, G):   # (diag Ψ + W diag(Dd) Wᵀ)^-1 G, Woodbury
    Gi = G / Psi
    Mm = torch.eye(len(Dd), dtype=torch.float64) + (W.T @ (W / Psi.unsqueeze(1))) * Dd
    return Gi - ((W / Psi.unsqueeze(1)) @ (Dd.unsqueeze(1) * torch.linalg.solve(Mm, W.T @ Gi.T))).T
def parts(f):
    return f["Dw"], f["Dw"].sqrt().unsqueeze(1) * f["U"], f["K"] - 1
for a in ARMS:
    facs, info = res[a]
    if a in ("m", "o1", "p1") and os.environ.get("SPLIT") == "1":
        Pr, Wr, Dr = parts(ref[-1]); Pa, Wa, Da = parts(facs[-1])
        r0 = apply_inv_raw(Pr, Wr, Dr, FRESH); n0 = r0.norm()
        e = lambda P_, W_, D_: ((apply_inv_raw(P_, W_, D_, FRESH) - r0).norm() / n0).item()
        print(json.dumps(dict(src=SRC, arm=a, refresh=len(facs), full=e(Pa, Wa, Da), head_only=e(Pr, Wa, Da),
                              tail_only=e(Pa, Wr, Dr))), flush=True)
    se = []
    for f, fr in zip(facs, ref):
        r0 = apply_inv(fr, FRESH)
        se.append(((apply_inv(f, FRESH) - r0).norm() / r0.norm()).item())
    out = dict(src=SRC, d=D, arm=a, step_err=[round(v, 4) for v in se], m_min=[round(f["mmin"], 2) for f in facs],
               m_med=[round(f["mmed"], 2) for f in facs], requant_rel_err_t20=info.get("requant_rel_err_t20"),
               ovl_V_t20_vs_head1_fp32=(overlap(info["head1"] if False else res[a][1].get("head1"), head1)
                                        if "head1" in info else None),
               ovl_tracked_V_vs_own_head1=info.get("ovl_V_t20_vs_head1"),
               flops_resplit_per_step=info["flops_resplit_per_step"], sec=round(info["sec"], 1))
    if a == "fp32":   # the (n1)/(n4) question on the reference's own exact sketch: sketch-range head at step 4 and 20
        out["ovl_sketch_t4_vs_head1"] = overlap(info["ovl_sketchU0_t4"], head1)
        out["ovl_sketch_t20_vs_head1"] = overlap(info["ovl_sketchU0_t20"], head1)
        out["ovl_sketch_t4_vs_t20"] = overlap(info["ovl_sketchU0_t4"], info["ovl_sketchU0_t20"])
    print(json.dumps(out), flush=True)
