"""Variants of the per-refresh diagonal learner inside polon's warm sketch (lora_playground.warm_sketch), one side.

Each variant is a comma list of key=value options (defaults in DEF):
  src     where q = diag(H²), h = diag(H) come from (H = P C P the leftover off the frozen U_prev, C in the current
          whitened coordinates): probe (the sketch's p fresh columns; production-feasible), ema (the simulator's dense
          full EMA: window noise, no probe noise), pop (the population: no noise)
  rule    mm ((q + z² l) / (h + z l)), raw (q / h), none (polon: D = raw),
          fa (no q, no state: D = raw - Dw Σ_i (λ_i - τ)₊ v_ij² from the sketch's own top-k Ritz pairs (λ, v) in the
          current coordinates; D is a function of (raw, sketch), not an accumulated multiplier)
  tau     fa only: one (factor analysis) | kp1 (τ = max(λ_{k+1}, 1), the first un-kept Ritz value)
  floor   fa only: D >= floor raw
  lvl     1: after the refit, rescale D by the mean leftover eigenvalue z1 = (Σ raw/D - Σ K) / (d - k) and K by 1/z1
  absorb  1: the level z = Σq / Σh is absorbed into D (leftover level -> 1, so fill-at-1, K = λ and the re-seed prior
          stay self-consistent); 0: D normalized to geometric mean raw, z left in the leftover (result 15's run)
  select  kl | top
  eta     log-step damping (D <- D μ^eta)
  smm     γ in [0, 1): stochastic MM, EMA of the separable quadratic majorizer's coefficients over refreshes
          (A <- γ A + (1 - γ)(q + z² l) mlt², B <- γ B + (1 - γ)(h + z l) mlt, mlt = A / B); 0 = plain MM
  p       fresh probe columns
  hfix    1: h uses the exact diagonal of the sketched matrix X = a R̂ + window (not raw / Dw)
  clamp   per-step clamp on the multiplier (0 = none)
  warm    plain-polon refreshes before the diagonal learner switches on
  stop    N > 0: freeze the multiplier after refresh N
  ustat   prev: statistics on the frozen U_prev; exact (src=pop/ema only): on the exact top-k eigenvectors of C
  fill    Rayleigh-Ritz residual fill: cdiag ((diag C - diag N)+, C's true diagonal raw / D) | one ((1 - diag N)+)
Scores per refresh: geomT step error (as scripts/diag/warm_sketch.py) and the model error L(D) on the population.

    python scripts/diag/dmm_variants.py --side 3.q_proj.B --variants "rule=none;src=pop,select=top" --out <json>
"""
import argparse
import json
import math
import os
import sys
import time

import torch

from lora_playground.metric_oracle import cos_err, dense_step, lowrank_step, sym_pow
from lora_playground.warm_sketch import WarmSketchSim, mm_diag_multiplier, neff_frobenius, ema_neff, probe_columns, refresh, reseed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from head_block_score import truth  # noqa: E402
from warm_sketch import BETA, EVERY, STRIDE, B, eig32, side_pays  # noqa: E402

DEF = dict(src="probe", rule="mm", absorb=1, select="top", eta=1.0, smm=0.0, p=16, hfix=0, clamp=0.0, warm=5, fill="cdiag", stop=0, ustat="prev", tau="kp1", floor=0.05, lvl=0)


def parse(spec):
    o = dict(DEF)
    for kv in (x for x in spec.split(",") if x):
        k_, v = kv.split("=")
        assert k_ in DEF, k_
        o[k_] = type(DEF[k_])(v)
    return o


class DiagSim(WarmSketchSim):
    def __init__(self, *a, opts, T_pop, **kw):
        super().__init__(*a, **kw)
        self.o, self.T_pop = opts, T_pop
        self.raw_prev = self.raw.clone()
        self.A = self.Bc = None
        self.log = []

    def stats(self):
        o, k = self.o, self.k
        Y, Om, Dw, raw = self.Ny.double(), self.Om.double(), self.Dw.double(), self.raw.double()
        U = Om[:, :k]
        if o["src"] == "probe":
            cd = raw / Dw
            if o["hfix"]:
                a = self.b ** self.n_upd
                cd = a * (1 + (U * U * (self.K.double() - 1)).sum(1)) + (raw - a * self.raw_prev.double()) / Dw
            _, _, q, h, l = mm_diag_multiplier(Y, Om, k, cd)
            return q, h, l
        s = Dw.rsqrt()
        C = (self.S.double() if o["src"] == "ema" else self.T_pop) * s[:, None] * s[None, :]
        if o["ustat"] == "exact":
            U = torch.linalg.eigh(C)[1][:, -k:]
        CU = C @ U
        H = C - CU @ U.T
        H = H - U @ (U.T @ H)
        if o["rule"] == "used":   # deployed correction: F = W C W, W = P + sqrt(z) U (UᵀCU)^-1/2 Uᵀ (keeps the cross term P C U)
            z = (H * H).sum() / H.diagonal().sum()
            ev, Ve = torch.linalg.eigh(0.5 * (U.T @ CU + CU.T @ U))
            Wm = torch.eye(C.shape[0], dtype=C.dtype, device=C.device) - U @ U.T + z.sqrt() * (U @ (Ve * ev.clamp_min(1e-12).rsqrt()) @ Ve.T) @ U.T
            F = Wm @ C @ Wm
            return (F * F).sum(1), F.diagonal().clamp_min(1e-12), None
        return (H * H).sum(1), H.diagonal().clamp_min(1e-12), (U * U).sum(1)

    def refresh(self):
        o = self.o
        Y, Om, Dw, raw = self.Ny.double(), self.Om.double(), self.Dw.double(), self.raw.double()
        if o["rule"] == "none" or self.refreshes < o["warm"]:
            Dnew, mlt = raw.clone(), torch.ones_like(raw)
        elif o["stop"] and self.refreshes >= o["stop"]:
            mlt = self.mlt.double()
            Dnew = raw * mlt
        elif o["rule"] == "fa":
            Uo, Ko = refresh(Y, Om, Dw, Dw, self.k + 1, "top", cdiag=raw / Dw)
            tau = 1.0 if o["tau"] == "one" else max(Ko[self.k].item(), 1.0)
            sub = (Uo[:, :self.k] ** 2) @ (Ko[:self.k] - tau).clamp_min(0)
            Dnew = torch.maximum(raw - Dw * sub, o["floor"] * raw)
            mlt = Dnew / raw
            self.log.append(dict(z=tau, step_std=(Dnew / Dw).log().std().item(), step_max=(Dnew / Dw).log().abs().max().item(),
                                 mlt_logstd=mlt.log().std().item(), l_gt_half=(mlt <= o["floor"] * 1.0001).double().sum().item()))
        else:
            q, h, l = self.stats()
            z = q.sum() / h.sum()
            if l is None:
                l = torch.zeros_like(q)
            a_, b_ = (q + z * z * l, h + z * l) if o["rule"] == "mm" else (q, h)
            m0 = self.mlt.double()
            if o["smm"] > 0:
                g = o["smm"] if self.A is not None else 0.0
                self.A = (g * self.A if g else 0) + (1 - g) * a_ * m0 * m0
                self.Bc = (g * self.Bc if g else 0) + (1 - g) * b_ * m0
                mu = self.A / self.Bc / m0
            else:
                mu = z * (a_ / (z * b_)) ** o["eta"]
            if o["clamp"]:
                mu = z * (mu / z).clamp(1 / o["clamp"], o["clamp"])
            mlt = m0 * mu
            if not o["absorb"]:
                mlt = mlt / mlt.log().mean().exp()
            Dnew = raw * mlt
            ls = (mu / z).log()
            self.log.append(dict(z=z.item(), step_std=ls.std().item(), step_max=ls.abs().max().item(),
                                 mlt_logstd=mlt.log().std().item(), l_gt_half=(l > 0.5).double().sum().item()))
        U, K = refresh(Y, Om, Dw, Dnew, self.k, o["select"], cdiag=raw / Dnew if o["fill"] == "cdiag" else None)
        if o["lvl"] and o["rule"] != "none" and self.refreshes >= o["warm"]:
            z1 = ((raw / Dnew).sum() - K.sum()) / (self.d - self.k)
            Dnew, mlt, K = Dnew * z1, mlt * z1, K / z1
        self.U, self.K, self.mlt, self.Dw = (x.to(self.Th.dtype) for x in (U, K, mlt, Dnew))
        self.raw_prev = self.raw.clone()
        self.G = probe_columns(self.d, self.p, self.gen, self.probe, self.Th.dtype, self.Th.device)
        self.Om, self.Ny = reseed(self.U, self.K, self.G)
        self.refreshes += 1


def shared_window(sims, gen, S=None):
    """One refresh window for all variants on the SAME simulated rows (paired comparisons; one Z = randn @ T^1/2 per
    update instead of one per variant). raw and the dense full EMA S are identical across variants, so they are
    updated once and written to every sim; the per-variant sketch updates run as one batched matmul."""
    s0 = sims[0]
    b, raw = s0.b, s0.raw
    isd = torch.stack([x.Dw.rsqrt() for x in sims])                       # (V, d)
    ells = [x.Om.shape[1] for x in sims]
    L = max(ells)
    Om = torch.stack([torch.nn.functional.pad(x.Om, (0, L - e)) for x, e in zip(sims, ells)])   # (V, d, L)
    Ny = torch.stack([torch.nn.functional.pad(x.Ny, (0, L - e)) for x, e in zip(sims, ells)])
    for _ in range(s0.n_upd):
        Z = torch.randn(s0.m, s0.d, generator=gen, device=raw.device, dtype=raw.dtype) @ s0.Th
        Z = Z / math.sqrt(s0.m)
        raw.mul_(b).add_((Z * Z).sum(0), alpha=1 - b)
        Zw = Z[None] * isd[:, None, :]                                    # (V, m, d)
        Ny.mul_(b).add_(Zw.transpose(1, 2) @ (Zw @ Om), alpha=1 - b)
        if S is not None:
            S.mul_(b).add_(Z.T @ Z, alpha=1 - b)
    for v, (x, e) in enumerate(zip(sims, ells)):
        x.raw, x.Ny, x.S = raw.clone(), Ny[v, :, :e].contiguous(), S
    s0.raw = raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--variants", required=True, help="';'-separated variant specs")
    ap.add_argument("--moms", default=f"{B}/moms8000_every10_live.pt")
    ap.add_argument("--acc", default=f"{B}/acc8000_p1.pt,{B}/acc8000_p2.pt")
    ap.add_argument("--gstats", default=f"{B}/gstats8000.pt")
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--n_refresh", type=int, default=40)
    ap.add_argument("--L_every", type=int, default=15)
    ap.add_argument("--score_every", type=int, default=3)
    ap.add_argument("--noisy", action="store_true", help="also score exact top-k of the noisy full EMA at each D")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_forms", default="")
    ap.add_argument("--stride", type=int, default=STRIDE, help="steps per sketch update")
    ap.add_argument("--damp", default="inner", choices=["inner", "outer"], help="step diagonal: inner ca raw mlt + cb | outer (ca raw + cb) mlt (the multiplier acts on polon's damped diagonal)")
    ap.add_argument("--m_scale", type=float, default=1.0, help="multiply the rows per sketch update (less sampling noise in U)")
    ap.add_argument("--every", type=int, default=EVERY, help="steps per refresh")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    dev, dt = torch.device(a.device), torch.float32
    L, mod, side = a.side.split(".")
    mm = torch.load(a.moms, map_location="cpu", weights_only=False, mmap=True)
    i = [j for j, nm in mm["names"].items() if nm == (int(L), mod)][0]
    f = mm["fixed"][(i, side)]
    D_real, q, U_real, K_real = (f[x].to(dev, dt) for x in ("D", "q", "U", "K"))
    d = q.numel()
    k = min(a.k, d // 2)
    ca, cb = torch.linalg.lstsq(torch.stack([q, torch.ones_like(q)], 1).double(),
                                D_real.double().unsqueeze(1)).solution.squeeze(1).tolist()
    win = sorted({o for o, _, _ in mm["moms"]})[1:]
    Ms = torch.stack([mm["moms"][(o, i, side)] for o in win]).to(dev, dt)
    pays, merged = side_pays(a.acc.split(","), i, side)
    T1, T2 = (truth(p, i, side, "cpu")[0] for p in pays)
    Tm = truth(merged, i, side, "cpu")[0]
    gs = torch.load(a.gstats, map_location="cpu", weights_only=False, mmap=True)
    ne_ema, s_scale, _ = neff_frobenius(gs["ema"][(i, side)].double(), T1, T2, Tm)
    m_rows = max(1, round(ne_ema / ema_neff(BETA, gs["n"])[0]))
    m_rows = max(1, round(m_rows * a.m_scale))
    b, n_upd = BETA ** a.stride, a.every // a.stride
    T_pop = (s_scale * Tm).to(dev, torch.float64)
    T_pop = 0.5 * (T_pop + T_pop.T)
    w, V = eig32(T_pop)
    Th = ((V * w.clamp_min(0).sqrt()) @ V.T).to(dt)
    Tref64 = ca * T_pop + cb * torch.eye(d, dtype=torch.float64, device=dev)
    Tref = Tref64.to(dt)
    ref = dense_step(Ms, sym_pow(Tref, -0.5))
    score = lambda Dd, U, K: cos_err(lowrank_step(Ms, Dd.sqrt(), U.to(dt), K.to(dt)), ref, Tref).mean().item()

    def model_L(Dd, U=None, S=None):
        """L(D) = 1 - sqrt((k + S1²/S2) / d) on the population reference (leftover of C = D^-1/2 Tref D^-1/2), the
        measured error of exact top-k at D with the gains lowered to the best level z* = S2/S1, z*; and for the
        simulator's U: its overlap with the exact top-k, and its measured error with exact Rayleigh-Ritz gains of C on
        span(U) at fill 1 and at the level z_U = S2/S1 of the leftover off U."""
        s = Dd.double().rsqrt()
        C = Tref64 * s[:, None] * s[None, :]
        lam, Vv = eig32(C)
        lb = lam[k:]
        z = ((lb ** 2).sum() / lb.sum()).item()
        r = [1 - math.sqrt((k + (lb.sum() ** 2 / (lb ** 2).sum()).item()) / d), score(Dd * z, Vv[:, :k], lam[:k] / z), z]
        if U is not None:
            U = U.double()
            CU = C @ U
            kr, W = torch.linalg.eigh(0.5 * (U.T @ CU + CU.T @ U))
            Ur = U @ W
            S1 = C.diagonal().sum() - kr.sum()
            S2 = (C ** 2).sum() - 2 * (CU ** 2).sum() + (kr ** 2).sum()
            zu = (S2 / S1).item()
            r += [((U.T @ Vv[:, :k]) ** 2).sum().item() / k, score(Dd, Ur, kr), score(Dd * zu, Ur, kr / zu), zu]
        if S is not None:       # exact top-k of the simulator's noisy full EMA at D (the data the estimator has)
            ln, Vn = eig32((ca * S.double() + cb * torch.eye(d, dtype=torch.float64, device=dev)) * s[:, None] * s[None, :])
            r.append(score(Dd, Vn[:, :k], ln[:k]))
        return tuple(r)

    step_diag = lambda sim: ((ca * sim.raw.double() * sim.mlt.double() + cb) if a.damp == "inner" else (ca * sim.raw.double() + cb) * sim.mlt.double()).to(dt)
    out = dict(side=a.side, d=d, k=k, m_rows=m_rows, variants={})
    print(json.dumps(dict(side=a.side, d=d, k=k, m_rows=m_rows, load_s=round(time.time() - t0))), flush=True)
    specs = a.variants.split(";")
    opts = [parse(x) for x in specs]
    gz = torch.Generator(device=dev).manual_seed(a.seed)                  # the shared row stream
    sims = [DiagSim(Th, k, o["p"], m_rows, b, n_upd, torch.Generator(device=dev).manual_seed(a.seed + 1 + v),
                    select=o["select"], probe="rademacher", track_full=False, opts=o, T_pop=T_pop)
            for v, o in enumerate(opts)]
    need_S = a.noisy or any(o["src"] == "ema" for o in opts)
    S = (Th @ Th).clone() if need_S else None
    raw0 = sims[0].raw.clone()
    for x in sims:
        x.raw = raw0
    trajs, Lss = [[] for _ in sims], [[] for _ in sims]
    t1 = time.time()
    for j in range(a.n_refresh):
        shared_window(sims, gz, S)
        for v, sim in enumerate(sims):
            Up, Dp = sim.U.double(), sim.Dw.double()
            sim.refresh()
            if (j + 1) % a.score_every == 0 or j == a.n_refresh - 1:
                Dm = step_diag(sim)
                trajs[v].append(score(Dm, sim.U, sim.K))
                if (j + 1) % a.L_every == 0 or j == a.n_refresh - 1:
                    Lss[v].append((j + 1, trajs[v][-1], *model_L(Dm, sim.U, S if a.noisy else None)))
                    Ub = torch.linalg.qr((Dp / sim.Dw.double()).sqrt()[:, None] * Up).Q      # U_prev in the new coordinates
                    Lss[v][-1] = Lss[v][-1] + ("prev", model_L(Dm, Ub)[5])
        sims[0].raw = sims[0].raw.clone()
    out["wall_sim"] = time.time() - t1
    for spec, o, sim, traj, Ls in zip(specs, opts, sims, trajs, Lss):
        tail = traj[-max(1, 10 // a.score_every):]
        res = dict(opts=o, traj=traj, L=Ls, log=sim.log, err_tail=sum(tail) / len(tail), err_best=min(traj))
        out["variants"][spec] = res
        lg = sim.log
        print(json.dumps(dict(spec=spec, err_tail=round(res["err_tail"], 4), err_best=round(res["err_best"], 4),
                              traj=[round(x, 3) for x in traj],
                              L=[[n] + [round(x, 3) if isinstance(x, float) else x for x in rest] for n, *rest in Ls],
                              z=[round(x["z"], 2) for x in lg[::5]],
                              step_std=[round(x["step_std"], 3) for x in lg[::5]],
                              mlt_logstd=[round(x["mlt_logstd"], 3) for x in lg[::5]],
                              l_gt_half=[x["l_gt_half"] for x in lg[::5]])), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    if a.save_forms:       # final step metric of each variant, for scripts/diag/longrun_quadratic.py --forms_from
        allf = torch.load(a.save_forms, weights_only=False) if os.path.exists(a.save_forms) else {}
        allf[a.side] = {spec: ((ca * sim.raw.double() * sim.mlt.double() + cb).float().cpu(), sim.U.float().cpu(),
                               sim.K.float().cpu()) for spec, sim in zip(specs, sims)}
        torch.save(allf, a.save_forms)
    print(f"DMM_VARIANTS_OK {a.side} variants {len(out['variants'])} sim {out['wall_sim']:.0f}s wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
