"""Minor modifications of polon priced against the time-averaged population (six interleaved step streams).

Yardstick of scripts/diag/dmm_pool.py: streams s = t mod 6, each a dense EMA at decay β^6; polon's sketch runs on
streams 0..m-1 (m = 3: half of the steps, as production's stride 2; m = 4 stands in for stride 1, the closest this
split allows while keeping streams 4, 5 untouched), with decay β^(steps since its last update); J× on streams 4, 5 in
the coordinates of the damped diagonal of the sketch's own pooled streams. Configurations (';'-separated key=value
lists; defaults p=16,select=kl,power=0,streams=3):
  p        Rademacher probe columns (production 16)
  select   kl | top (which k of the l Ritz pairs are kept)
  power    1: one extra power pass at the refresh, Y <- X orth(Y) with probe orth(Y), X the exact sketched matrix
           (a R̂ + the whitened window: the harness has it; the optimizer does not, see the report)
  streams  3 | 4
Per configuration and step, J× of its (U, K) with the complement at: level 1 (as deployed); the in-sample leftover
level tr(H²)/tr(H) of the sketch's pooled dense reference off U (needs the dense matrix: a reference, not a rule);
R1p of scripts/diag/dmm_debiased.py (prequential level: `Window` statistics of the basis deployed over the closing
window, `family_fit` on {P, U K⁻¹ Uᵀ} with that basis's K, `family_apply` to the new K; falls back to level 1 when
the window has fewer than two updates or the fit is not positive); the J×-best level in hindsight.

    python scripts/diag/dmm_minor.py --side 3.q_proj.A --out <json>
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dmm_cross import Cross, diag_cross  # noqa: E402
from dmm_debiased import Window, family_apply, family_fit  # noqa: E402
from dmm_heldout import metric, whiten  # noqa: E402
from dmm_replay import Sim, due, leftover_level, parse  # noqa: E402
from lora_playground.warm_sketch import probe_columns, refresh, reseed  # noqa: E402

ROWS = "/mnt/ceph/users/nghosh/dside_kl_fit/early_rows_b16_400"
NS = 6
CONFIGS = ("p=16;p=32;p=64;p=128;select=top;power=1;streams=4;p=64,select=top;p=64,streams=4;"
           "p=64,select=top,streams=4;select=top,streams=4;p=64,power=1")
DEF = dict(p=16, select="kl", power=0, streams=3)


def parse_cfg(spec):
    o = dict(DEF)
    for kv in (x for x in spec.split(",") if x):
        key, v = kv.split("=")
        o[key] = type(DEF[key])(v)
    return o


class MSim(Sim):
    def __init__(self, cfg, d, k, gen, dev, U0):
        G0 = probe_columns(d, cfg["p"], gen, "rademacher", torch.float32, dev)
        super().__init__(parse(f"rule=none,select={cfg['select']}"), d, k, cfg["p"], gen, dev, U0, G0)
        self.cfg, self.last_obs, self.seen, self.fit_step = cfg, 0, False, None
        self.win, self.K_r1p, self.r1p_ok = None, None, False

    def step_observe(self, Z, t, cb):
        bb = cb ** (t - self.last_obs)
        self.observe(Z, bb)
        if self.win is not None:
            self.win.observe(Z * self.Dw.rsqrt(), bb)
        self.last_obs = t
        self.seen = self.seen or bool(Z.abs().max() > 0)

    def do_refresh(self, raw, t, W, a_w):
        k = self.k
        rawc = raw.clamp_min(raw.max() * 1e-12 + 1e-30)
        Y, Om = self.Ny, self.Om
        if self.cfg["power"] and self.nref > 0:
            X = self.exact_x(W, a_w)
            Om = torch.linalg.qr(Y).Q
            Y = X @ Om
            del X
        K_old = self.K
        U, K = refresh(Y, Om, self.Dw, rawc, k, self.cfg["select"])
        # R1p: the level that was J-optimal for the deployed (U, K) over its window, applied to the new K
        self.K_r1p, self.r1p_ok = None, False
        st = self.win.stats() if self.win is not None else None
        if st is not None:
            one = torch.ones(k, dtype=torch.float64, device=U.device)
            fam = lambda kk: [(1.0, -one), (0.0, 1.0 / kk)]
            c = family_fit(st, fam(K_old.double().clamp_min(1e-8)))
            Kf = None if c is None else family_apply(c, fam(K.double().clamp_min(1e-8)), K)
            if Kf is not None:
                self.K_r1p, self.r1p_ok = Kf, True
        self.U, self.K, self.Dw = U, K, rawc
        self.G = probe_columns(self.d, self.p, self.gen, "rademacher", U.dtype, U.device)
        self.Om, self.Ny = reseed(U, K, self.G)
        self.xd = 1.0 + (U.square() * (K - 1.0)).sum(1)
        self.nref += 1
        self.fit_step = t
        self.win = Window(U, self.G, K)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--configs", default=CONFIGS)
    ap.add_argument("--steps", default="128,200,250")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws = f["rows"].to(dev), f["raw"].to(dev)
    n, r, d = rows.shape
    cb, every, warm = f["curvature_beta"], f["refresh_every"], f["refresh_warmup"]
    delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
    k = max(min(f["rank"], d - 16), 1)
    b = cb ** NS
    steps = sorted(int(x) for x in a.steps.split(","))
    specs = [x for x in a.configs.split(";") if x]
    cfgs = [parse_cfg(x) for x in specs]
    gen = torch.Generator(device=dev).manual_seed(0)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    sims = [MSim(c, d, k, torch.Generator(device=dev).manual_seed(1000 * a.seed + 1 + i), dev, U0)
            for i, c in enumerate(cfgs)]
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    need_w = {c["streams"] for c in cfgs if c["power"]}
    Wn = {m: torch.zeros(d, d, device=dev) for m in need_w}
    aw = {m: 1.0 for m in need_w}
    lastw = {m: 0 for m in need_w}
    out = dict(side=a.side, d=d, k=k, seed=a.seed, configs=specs, rows=[])
    for t in range(1, n + 1):
        if t > steps[-1]:
            break
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        for m in need_w:
            if s < m:
                bb = cb ** (t - lastw[m])
                Wn[m].mul_(bb).addmm_(Z.T, Z, alpha=1.0 - bb)
                aw[m] *= bb
                lastw[m] = t
        for sim in sims:
            if s < sim.cfg["streams"]:
                sim.step_observe(Z, t, cb)
        if due(t, every, warm):
            for sim in sims:
                if sim.seen:
                    sim.do_refresh(raws[t - 1], t, Wn.get(sim.cfg["streams"]), aw.get(sim.cfg["streams"], 1.0))
            for m in need_w:
                Wn[m].zero_()
                aw[m] = 1.0
        if t not in steps:
            continue
        row = dict(step=t, fit_step=sims[0].fit_step, cfg=[])
        ref = {}
        for m in sorted({c["streams"] for c in cfgs}):
            Mp = metric(sum(T[:m]) / m, delta)
            Dp = Mp.diagonal().clone()
            ref[m] = (whiten(Mp, Dp), whiten(metric(T[4], delta), Dp), whiten(metric(T[5], delta), Dp))
            del Mp
        row["diag"] = diag_cross(ref[3][1], ref[3][2]) if 3 in ref else None
        for sim in sims:
            Cp, C4, C5 = ref[sim.cfg["streams"]]
            X = Cross(C4, C5, sim.U)
            nK = 1.0 / sim.K
            z_in = leftover_level(Cp, sim.U)
            jb, zb = X.J(nK)
            row["cfg"].append(dict(lvl1=X.J(nK, 1.0)[0], insample=X.J(nK, 1.0 / z_in)[0], z_in=z_in,
                                   r1p=X.J(1.0 / sim.K_r1p, 1.0)[0] if sim.r1p_ok else X.J(nK, 1.0)[0],
                                   r1p_ok=sim.r1p_ok,
                                   r1p_z=(sim.K / sim.K_r1p).median().item() if sim.r1p_ok else None,
                                   best=jb, best_z=zb))
            del X
        out["rows"].append(row)
        del ref
    out["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    F = lambda v: "    -" if v is None else f"{v:5.3f}"
    print(f"## {a.side} d={d} k={k} seed={a.seed}   J× on streams 4, 5; per config: level 1 | in-sample level (z) | R1p (z) | best level in hindsight (z)")
    for x in out["rows"]:
        print(f"step {x['step']} (fitted at {x['fit_step']}), diag {F(x['diag'])}")
        for spec, c in zip(specs, x["cfg"]):
            rz = "fallback" if not c["r1p_ok"] else f"{c['r1p_z']:.2f}"
            print(f"  {spec:<28} | {F(c['lvl1'])} | {F(c['insample'])} ({c['z_in']:.2f}) | {F(c['r1p'])} ({rz}) | {F(c['best'])} ({c['best_z']:.2f})")
    print(f"DMM_MINOR_OK {a.side} wall {out['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
