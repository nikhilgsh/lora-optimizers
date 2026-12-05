"""CPU toy for lowrank_diag_mm in early training: the real LowRankCurvatureWhitenLoRA (a dense run with its polon and
polon + MM shadows, `lowrank_dense_shadow`) driven by a synthetic gradient stream and scored by the class's own J_T
(lora_playground/metric_oracle.py:273 `surrogate_jt`, mirrored by `_shadow_score`) against the run's dense EMA metric.

One LoRA pair (d x d, rank r = k), compact / resid8 state, sketch stride 2, refresh warmup, cw_metric_init 1e-12 (the
production flags). Per step the B factor's gradient gives the r rows Z = g_Bᵀ / √r of the B side's second moment, the
A factor's gradient the rows of the A side's.
  early stream:  Z_t = (C_t W_tᵀ + bg N_t (k/d)^1/2) diag(s) -- W_t (d x k) orthonormal, rotating (W <- orth(W + rot
      N (k/d)^1/2)); C_t (r x k) correlated over steps (C <- (1 - mix²)^1/2 C + mix N): the second moment is nearly
      rank <= k; s_j = exp(tail N_j).
  stationary stream:  iid Gaussian rows of a fixed T = diag(s) (I + V diag(e) Vᵀ) diag(s), k spikes supported on half
      of the coordinates and carrying `share` of the diagonal there (the leftover's diagonal is 1 - share on that half
      and 1 on the other: what the multiplier can learn).
Variants (--variants, comma list; parts joined by +):
  base      the code as is
  fix       LORA_DMM_FIX=1 (both corrections of `_dmm_step`); fix_self / fix_coord: (i) / (ii) alone
  unit      LORA_DMM_LEVEL=unit (multiplier's geometric mean kept at 1)
  exact     q = diag(H²), h = diag(H) exactly (fp64) from the dense EMA whitened by the sketch's Dw, off the probe's U
  newbasis  as exact, off the U a polon refresh of this sketch would select (statistics against the NEW basis)
  fp32u     lowrank_state=fp32, lowrank_ny_store=dense (no int8 U / residual)
  gate      MM skipped unless ‖U_prevᵀ U_new‖_F² / k >= 0.9 (attribution only: a threshold)
  full      MM skipped at the warmup refreshes (step < 2 lowrank_refresh_every) (attribution only)
--reset_at N: the MM shadow restarts from the polon sketch (mlt = 1) at step N, as a late branch does.

    PYTHONPATH=. OMP_NUM_THREADS=4 python scripts/diag/dmm_early_toy.py --variants base,fix          # from step 0
    PYTHONPATH=. OMP_NUM_THREADS=4 python scripts/diag/dmm_early_toy.py --variants base,fix \\
        --sides stationary,stationary --steps 3200 --reset_at 1300 --at 1400,1600,2000,2400,3200     # late branch
"""
import argparse
import contextlib
import json
import os

import torch
from torch import nn

from lora_playground import warm_sketch as ws
from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR

PROD = dict(betas=(0.9, 0.999), delta=1e-4, curvature_beta=0.99, ns_steps=8, polar_method="polar_express",
            cw_picard_iters=1, cw_nesterov=True, precond_method="gram_ns", higham_iters=8, kl_coupled=True,
            soap_v=False, diag_metric=True, use_polar=True)
FIX = {"fix": "1", "fix_self": "self", "fix_coord": "coord"}


class Lora(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class One(nn.Module):
    def __init__(self, d, r):
        super().__init__()
        self.l1 = Lora(d, d, r)


class EarlyStream:
    """Rows nearly in a rotating rank-k subspace, correlated over steps, per-coordinate scales s."""

    def __init__(self, d, r, k, seed, rot=0.05, mix=0.3, bg=0.03, tail=1.0):
        self.g = torch.Generator().manual_seed(seed)
        self.d, self.r, self.k, self.rot, self.mix, self.bg = d, r, k, rot, mix, bg
        self.W = torch.linalg.qr(torch.randn(d, k, generator=self.g)).Q
        self.C = torch.randn(r, k, generator=self.g)
        self.s = torch.exp(tail * torch.randn(d, generator=self.g))

    def rows(self):
        g, d, sc = self.g, self.d, (self.k / self.d) ** 0.5
        self.W = torch.linalg.qr(self.W + self.rot * sc * torch.randn(d, self.k, generator=g)).Q
        self.C = (1 - self.mix ** 2) ** 0.5 * self.C + self.mix * torch.randn(self.r, self.k, generator=g)
        return (self.C @ self.W.T + self.bg * sc * torch.randn(self.r, d, generator=g)) * self.s


class StationaryStream:
    """iid Gaussian rows of a fixed full-rank T = diag(s) (I + V diag(e) Vᵀ) diag(s): k spikes supported on half of
    the coordinates, carrying `share` of the diagonal there."""

    def __init__(self, d, r, k, seed, tail=0.5, share=0.8):
        g = self.g = torch.Generator().manual_seed(seed)
        self.r = r
        dl = d // 2
        V = torch.zeros(d, k)
        V[:dl] = torch.linalg.qr(torch.randn(dl, k, generator=g)).Q
        prof = torch.arange(1, k + 1).float() ** -0.5
        e = prof / prof.sum() * dl * share / (1 - share)
        s = torch.exp(tail * torch.randn(d, generator=g))
        self.F = torch.cat([torch.eye(d), (V * e.sqrt()).T], 0) * s          # T = Fᵀ F

    def rows(self):
        return torch.randn(self.r, self.F.shape[0], generator=self.g) @ self.F


def build(d, r, p, every, state="compact", ny="resid8", gamma=0.9, fix=""):
    """The dense run + shadows. fix: the value of LORA_DMM_FIX the optimizer is constructed under."""
    old = os.environ.get("LORA_DMM_FIX")
    os.environ["LORA_DMM_FIX"] = fix
    try:
        torch.manual_seed(0)
        m = One(d, r)
        for q in m.parameters():
            nn.init.normal_(q, std=0.3)
        o = LR(m, lr=1e-3, **PROD, lowrank_rank=r, lowrank_oversample=p, lowrank_state=state, lowrank_ny_store=ny,
               lowrank_probe="rademacher", precond="one-sided", lowrank_refresh_every=every,
               lowrank_refresh_warmup=True, lowrank_sketch_stride=2, lowrank_dense_ref=True,
               lowrank_dense_shadow=True, lowrank_diag_mm_gamma=gamma, cw_metric_init="1e-12")
    finally:
        if old is None:
            os.environ.pop("LORA_DMM_FIX", None)
        else:
            os.environ["LORA_DMM_FIX"] = old
    return m, o


def _dense_whitened(o, s):
    """The dense EMA of the member whose MM store is s, in s's Dw coordinates (fp64)."""
    key = next(k for k, v in o._lr_store_m.items() if v is s)
    w = s["Dw"][0].double().rsqrt()
    return o._lr_store[key]["Td"][0].double() * w[:, None] * w[None, :]


@contextlib.contextmanager
def variant(o, parts, log):
    """Patch o._dmm_step (this optimizer only) for the attribution variants; log gets one dict per MM call with the
    sketch's z = Σq / Σh as the unpatched code computes it."""
    orig = o._dmm_step
    old_env = os.environ.get("LORA_DMM_LEVEL")
    if "unit" in parts:
        os.environ["LORA_DMM_LEVEL"] = "unit"

    def step(idxs, js, jt, side, s, Y, Om, k, raw=None):
        out = orig(idxs, js, jt, side, s, Y, Om, k, raw=raw)
        t = int(o.pair_state[0]["step"])
        U, G, YU, YG = Om[0, :, :k], Om[0, :, k:], Y[0, :, :k], Y[0, :, k:]
        d, p = U.shape[0], G.shape[1]
        HG = YG - YU @ (U.T @ G)
        HG = HG - U @ (U.T @ HG)
        q = HG.square().sum(-1) * (d / p)
        xd = s["xd"][0]
        h = xd - 2 * (U * YU).sum(-1) + ((U @ (U.T @ YU)) * U).sum(-1)
        ran = bool(out[3][0])
        rec = {"step": t, "side": side, "ran": ran, "z": (q.sum() / h.sum()).item(),
               "h_nonpos": (h <= 0).float().mean().item(), "utu_err": (U.T @ U - torch.eye(k)).abs().max().item()}
        if "qs" in s:
            rec["z_cross"] = ((q - s["qs"][0]).sum() / h.sum()).item()
        keep = (s["mlt"].index_select(0, jt), s["mmA"].index_select(0, jt), s["mmB"].index_select(0, jt),
                torch.zeros_like(out[3]))
        if ran and parts & {"exact", "newbasis", "gate"}:
            X = _dense_whitened(o, s)
            Ux = torch.linalg.qr(U.double()).Q
            Hx = X - Ux @ (Ux.T @ X)
            Hx = Hx - (Hx @ Ux) @ Ux.T
            rec["z_exact"] = ((Hx @ Hx).diagonal().sum() / Hx.diagonal().sum()).item()
            if parts & {"newbasis", "gate"}:
                Un, _ = ws.refresh(Y[0].double(), Om[0].double(), s["Dw"][0].double(), s["Dw"][0].double(), k,
                                   select="top", cdiag=xd.double())
                rec["overlap"] = ws.subspace_overlap(Ux, Un)
            if "gate" in parts:
                out = keep if rec["overlap"] < 0.9 else out
            else:
                Us, H = Ux, Hx
                if "newbasis" in parts:
                    Us = Un
                    P = torch.eye(d, dtype=X.dtype) - Us @ Us.T
                    H = P @ X @ P
                hh, qq, l = H.diagonal().clamp_min(1e-12 * X.diagonal().mean()), (H @ H).diagonal(), (Us * Us).sum(1)
                z = qq.sum() / hh.sum()
                mlt, mmA, mmB = (s[x][0].double() for x in ("mlt", "mmA", "mmB"))
                g = o.lowrank_diag_mm_gamma if int(s["mmn"][0]) > 0 else 0.0
                A = g * mmA + (1 - g) * (qq + z * z * l) * mlt * mlt
                B = g * mmB + (1 - g) * (hh + z * l) * mlt
                out = ((A / B).float().unsqueeze(0), A.float().unsqueeze(0), B.float().unsqueeze(0), out[3])
        if ran and "full" in parts and t < 2 * o.lowrank_refresh_every:
            out = keep
        log.append(rec)
        return out

    o._dmm_step = step
    try:
        yield
    finally:
        del o._dmm_step
        if old_env is None:
            os.environ.pop("LORA_DMM_LEVEL", None)
        else:
            os.environ["LORA_DMM_LEVEL"] = old_env


def run(name, d=1024, r=32, p=4, every=200, steps=800, seed=0, sides=("early", "stationary"), early_kw=None,
        gamma=0.9, reset_at=0):
    """sides = (B-side stream, A-side stream). Returns ({refresh step: {side: (mlt_gmean, J_M, J_P, J_diag)}}, log)."""
    parts = set(name.split("+"))
    kw = dict(state="fp32", ny="dense") if "fp32u" in parts else {}
    fix = [FIX[x] for x in parts if x in FIX]
    m, o = build(d, r, p, every, gamma=gamma, fix=fix[0] if fix else "", **kw)
    mk = lambda kind, sd: (EarlyStream(d, r, r, sd, **(early_kw or {})) if kind == "early"
                           else StationaryStream(d, r, r, sd))
    sB, sA = mk(sides[0], seed), mk(sides[1], seed + 1)
    out, log = {}, []
    with variant(o, parts, log), contextlib.redirect_stdout(open(os.devnull, "w")):
        for t in range(1, steps + 1):
            m.l1.lora_B["default"].weight.grad = sB.rows().T.contiguous() * r ** 0.5       # g_B (d x r)
            m.l1.lora_A["default"].weight.grad = sA.rows() * r ** 0.5                      # g_A (r x d)
            o.step()
            if t == reset_at:      # a late branch: the MM shadow restarts from the polon sketch, mlt = 1
                o._shadow_reset()
            e = o.last_dense_shadow
            if e is not None and e["step"] == t:
                out[t] = {n.split(".")[-1]: (e["mlt_gmean"][n], e["J_M"][n], e["J_P"][n], e["J_diag"][n])
                          for n in e["J_P"]}
    return out, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="base,fix")
    ap.add_argument("--d", type=int, default=1024)       # d / r = 32, as width 8192 at r = 256
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--p", type=int, default=4)
    ap.add_argument("--every", type=int, default=200)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--tail", type=float, default=1.0)
    ap.add_argument("--rot", type=float, default=0.05)
    ap.add_argument("--sides", default="early,stationary", help="B-side stream, A-side stream")
    ap.add_argument("--at", default="4,8,16,64,200,400,800", help="refresh steps to print")
    ap.add_argument("--reset_at", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    at = [int(x) for x in a.at.split(",")]
    res = {}
    for name in a.variants.split(","):
        out, log = run(name, a.d, a.r, a.p, a.every, a.steps, sides=tuple(a.sides.split(",")),
                       early_kw=dict(tail=a.tail, rot=a.rot), reset_at=a.reset_at)
        res[name] = {"scores": out, "log": log}
        for side, kind in zip("BA", a.sides.split(",")):
            print(f"{name:9s} side {side} ({kind}): step  mlt_gmean  J_M     J_P     J_diag")
            for t in at:
                if t in out:
                    g, jm, jp, jd = out[t][side]
                    print(f"{'':31s}{t:5d}  {g:9.3f}  {jm:.4f}  {jp:.4f}  {jd:.4f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f)


if __name__ == "__main__":
    main()
