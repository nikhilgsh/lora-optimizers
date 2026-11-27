"""Offline replay of polon's d-side estimator and its MM diagonal (lowrank_diag_mm) on CAPTURED early-training rows.

Input: one file per side written by LowRankCurvatureWhitenLoRA's row capture (--dump_stream_dir with env
LORA_DUMP_STREAM_SIDES / LORA_DUMP_STREAM_UNTIL): rows (steps, r, d) = g_A or g_Bᵀ of every step, raw (steps, d) = the
Q / P EMA after each step. The replay runs, on one GPU in fp32 (TF32 off), per step t = 1..n:
  Z = rows_t / √r;   on sketch steps (t % stride == 0), b = β₂^stride:
    Td <- b Td + (1 - b) ZᵀZ                      the dense EMA of lowrank_dense_ref (`_lowrank_observe`)
    W  <- b W  + (1 - b) ZᵀZ,  a <- a b           the same, restarted at every refresh (the window part of the sketch)
    per variant: Zw = Z Dw^-1/2,  xd <- b xd + (1 - b) Σ Zw²,  Ny <- b Ny + (1 - b) Zwᵀ (Zw Om)
  on refresh steps (`_due`: 1, 2, 4, ... < every with warmup, then multiples of `every`): per variant the refresh,
  by lora_playground.warm_sketch.refresh / mm_refresh / mm_diag_multiplier / reseed (the reference of `_refresh_fit`,
  `_dmm_step`, `_refresh_write`), fresh ±1/√d probe columns, re-seed; then the dense reference C exactly as
  `_dense_refresh` builds it and the scores of `_shadow_score` (J_T,w = lora_playground.metric_oracle.surrogate_jt,
  by its trace form; --check_jt compares the two).
Not mirrored: the optimizer's storage (int8 U, resid8 sketch, bf16) and its probe seeds / random U0.

Variants (';'-separated, key=value comma lists; defaults rule=none,select=kl):
  rule    none (polon) | mm (the MM diagonal as implemented; forces select=top as the class does)
  gamma   MM averaging weight (0.9)
  level   absorb (as implemented) | unit (LORA_DMM_LEVEL=unit: multiplier / its geometric mean at every update)
  basis   old (statistics against the probe's U) | new (statistics against the basis of a first refit at the old
          multiplier, X U_new from the sketch's own Nyström form; two refits per refresh)
          (NOT a clean estimator: the probe columns G helped build that basis, so they are no longer independent of
          it and q is biased low; use stat=exact for the question "what if the statistics saw the new basis")
  stat    probe (the sketch's p fresh columns) | exact (q = diag H², h = diag H from the exact sketched matrix X:
          no probe noise; simulator only)
  start   first step at which an MM update may run (0)
  fix     0 | 1 | self | coord: LORA_DMM_FIX of `_dmm_step` / `_dmm_self` (self: q <- max(q - s, h²), s the
          within-update part of q accumulated per sketch update; coord: Dw / raw_now in place of the multiplier in
          the majorizer accumulators)
Per refresh and variant (JSON; tables printed): J (J_T,w of the variant's metric), J_diag, gm / ls (geometric mean and
log-std of the multiplier), z (Σq / Σh as MM computes it), and with the EXACT sketched matrix X = a R̂ + Dw^-1/2 W
Dw^-1/2: z_old = tr(H²) / tr(H) of the leftover off the probe's U, z_new = the same off the basis this refresh writes
(mapped back to the old coordinates and re-orthonormalized), lvl = the same off the new basis in the NEW coordinates
(what the fill-at-1 model assumes is 1), ovl = ‖U_oldᵀ U_new‖_F² / k, xd_err = max relative error of the tracked diag X.

--exact_steps: at those steps, on the dense reference C (whitened by polon's damped diagonal D_t), exact
eigendecompositions: exact top-k at D_t, and the exact MM fixed-point iteration on the diagonal
(scripts/diag/dgrad_fixedpoint.py --mm: m = (q + z² l) / (z (h + z l)), log-mean recentred) for --exact_iters steps;
per iteration L = 1 - sqrt((k + S1²/S2) / d) (= J_T of exact top-k with the complement at its level z = S2/S1) and
J1 = 1 - (k + S1) / sqrt(d (k + S2)) (= J_T of exact top-k with the complement at 1, as polon models it).

    python scripts/diag/dmm_replay.py --side 3.up_proj.B --out <json>
"""
import argparse
import json
import math
import os
import time

import torch

from lora_playground.metric_oracle import surrogate_jt
from lora_playground.warm_sketch import mm_diag_multiplier, mm_refresh, probe_columns, refresh, reseed

ROWS = "/mnt/ceph/users/nghosh/dside_kl_fit/early_rows_b16"
VARIANTS = ("rule=none;rule=mm;rule=mm,level=unit;rule=mm,basis=new;rule=mm,start=200;rule=mm,gamma=0;"
            "rule=mm,stat=exact;rule=mm,stat=exact,basis=new;rule=none,select=top;rule=mm,fix=1;rule=mm,fix=self;"
            "rule=mm,fix=coord")
DEF = dict(rule="none", select="kl", gamma=0.9, level="absorb", basis="old", start=0, stat="probe", fix="0")


def parse(spec):
    o = dict(DEF)
    for kv in (x for x in spec.split(",") if x):
        key, v = kv.split("=")
        assert key in DEF, key
        o[key] = type(DEF[key])(v)
    if o["rule"] == "mm":
        o["select"] = "top"
    return o


def due(step, every, warmup):
    """LowRankCurvatureWhitenLoRA._due at lowrank_stagger=1."""
    if warmup and 1 <= step < every and step & (step - 1) == 0:
        return True
    return step % every == 0


def gmean(x):
    return x.clamp_min(1e-30).log().mean().exp()


def lowrank_j(C, trC2, U, K, m=None):
    """`_shadow_score`'s j_low: J_T,w of (D_t m)^1/2 (I + U(K - 1)Uᵀ) (D_t m)^1/2 against T = D_t^1/2 C D_t^1/2."""
    d = C.shape[0]
    c = K.rsqrt() - 1.0
    E = 2.0 * torch.diag(c) + c.unsqueeze(1) * (U.T @ U) * c.unsqueeze(0)
    if m is None:
        CU, t1, t2 = C @ U, float(d), trC2
    else:
        mi = m.rsqrt()
        CU = mi.unsqueeze(1) * (C @ (mi.unsqueeze(1) * U))
        w = m.reciprocal()
        t1, t2 = w.sum(), w @ (C.square() @ w)
    G = U.T @ CU
    EG = E @ G
    return (1.0 - (t1 + (E * G).sum()) / (d * (t2 + 2.0 * (E * (CU.T @ CU)).sum() + (EG * EG.T).sum())).sqrt()).item()


def dense_c(Td, delta):
    """`_dense_refresh`: C = D_r^-1/2 (Td / τ + δ I) D_r^-1/2, unit diagonal."""
    dg = Td.diagonal()
    tau = dg.amax()
    isq = (dg / tau + delta).rsqrt()
    C = (Td / tau) * isq.unsqueeze(1) * isq.unsqueeze(0)
    C = 0.5 * (C + C.T)
    C.diagonal().fill_(1.0)
    return C


def leftover_level(X, U):
    """tr(H²) / tr(H), H = P X P, P = I - U Uᵀ (U orthonormal), and (tr H, tr H²)."""
    XU = X @ U
    M = U.T @ XU
    t1 = X.diagonal().sum() - M.diagonal().sum()
    t2 = X.square().sum() - 2.0 * XU.square().sum() + M.square().sum()
    return (t2 / t1).item()


class Sim:
    """One variant's low-rank state on one side (the fields of `_lr_store` / DMM_STATE for one member)."""

    def __init__(self, o, d, k, p, gen, dev, U0, G0):
        self.o, self.d, self.k, self.p, self.gen = o, d, k, p, gen
        one = torch.ones(d, device=dev)
        self.U, self.K, self.Dw, self.G = U0.clone(), torch.ones(k, device=dev), one.clone(), G0.clone()
        self.Om = torch.cat([self.U, self.G], 1)
        self.Ny = torch.zeros(d, k + p, device=dev)
        self.mlt, self.xd = one.clone(), one.clone()
        self.mmA, self.mmB = torch.zeros(d, device=dev), torch.zeros(d, device=dev)
        self.mmn = self.nref = 0
        self.xdok = False
        self.qs = torch.zeros(d, device=dev)       # `_dmm_self`: the within-update part of q (tracked for every sim)

    def observe(self, Z, b):
        Zw = Z * self.Dw.rsqrt()
        self.xd.mul_(b).add_(Zw.square().sum(0), alpha=1.0 - b)
        U, G = self.U, self.G
        HG = Zw.T @ (Zw @ (G - U @ (U.T @ G)))
        HG = HG - U @ (U.T @ HG)
        self.qs.mul_(b * b).add_(HG.square().sum(1), alpha=(1.0 - b) ** 2 * self.d / self.p)
        self.Ny.mul_(b).add_(Zw.T @ (Zw @ self.Om), alpha=1.0 - b)

    def exact_x(self, W, a):
        """The matrix Ny sketches: a R̂ + Dw^-1/2 W Dw^-1/2 (R̂ absent before the first re-seed: Ny started at 0)."""
        s = self.Dw.rsqrt()
        X = W * s.unsqueeze(1) * s.unsqueeze(0)
        if self.nref > 0:
            X = X + a * (self.U * (self.K - 1.0)) @ self.U.T
            X.diagonal().add_(a)
        return X

    def stats_new_basis(self, rawc):
        """q, h, l against the basis of a first refit at the old multiplier, in the old coordinates; X U_new from the
        sketch's Nyström form F Fᵀ (as `refresh`: shift nu, Cholesky of Omᵀ(Y + nu Om))."""
        k, Y, Om = self.k, self.Ny, self.Om
        Dmid = rawc * self.mlt
        U1, _ = refresh(Y, Om, self.Dw, Dmid, k, "top", cdiag=rawc / Dmid)
        Un = torch.linalg.qr((Dmid / self.Dw).sqrt().unsqueeze(1) * U1).Q
        nu = 1e-6 * Y.norm()
        for _ in range(6):
            Yn = Y + nu * Om
            Cc, info = torch.linalg.cholesky_ex(0.5 * (Om.T @ Yn + Yn.T @ Om))
            if int(info) == 0:
                break
            nu = nu * 10
        F = torch.linalg.solve_triangular(Cc, Yn.T, upper=False).T
        XU = F @ (F.T @ Un)
        G = Om[:, k:]
        HG = Y[:, k:] - XU @ (Un.T @ G)
        HG = HG - Un @ (Un.T @ HG)
        q = HG.square().sum(1) * (self.d / self.p)
        h = (self.xd - 2.0 * (Un * XU).sum(1) + ((Un @ (Un.T @ XU)) * Un).sum(1)).clamp_min(1e-12 * self.xd.mean())
        return q, h, Un.square().sum(1)

    def stats_exact(self, X, rawc, new):
        """q = diag(H²), h = diag(H), l of the exact leftover H = P X P off the probe's U (new=False) or off the basis
        of a first refit at the old multiplier, in the old coordinates (new=True)."""
        Ub = self.U
        if new:
            Dmid = rawc * self.mlt
            U1, _ = refresh(self.Ny, self.Om, self.Dw, Dmid, self.k, "top", cdiag=rawc / Dmid)
            Ub = torch.linalg.qr((Dmid / self.Dw).sqrt().unsqueeze(1) * U1).Q
        XU = X @ Ub
        H = X - XU @ Ub.T
        H = H - Ub @ (Ub.T @ H)
        return H.square().sum(1), H.diagonal().clamp_min(1e-12 * X.diagonal().mean()), Ub.square().sum(1)

    def refresh(self, raw, step, W, a, exact):
        o, k = self.o, self.k
        rawc = raw.clamp_min(raw.max() * 1e-12 + 1e-30)
        Y, Om, Dw_old, U_old = self.Ny, self.Om, self.Dw, self.U
        rec = {}
        ran = o["rule"] == "mm" and self.nref > 0 and self.xdok and step >= o["start"]
        exact = exact or (ran and o["stat"] == "exact")
        if exact or (ran and o["stat"] == "exact"):
            X = self.exact_x(W, a)
            rec["xd_err"] = ((self.xd - X.diagonal()).abs().max() / X.diagonal().mean()).item() if self.xdok else None
            rec["z_old"] = leftover_level(X, U_old) if self.nref > 0 else None
        if ran:
            _, z, q, h, l = mm_diag_multiplier(Y, Om, k, self.xd)
            rec.update(z=z, q_sum=q.sum().item(), h_sum=h.sum().item(), self_share=(self.qs.sum() / q.sum()).item())
            m_old = self.mlt
            if o["fix"] in ("1", "self"):
                q = torch.maximum(q - self.qs, h.square())
                z = (q.sum() / h.sum()).item()
                rec["z"] = z
            if o["fix"] in ("1", "coord"):
                m_old = Dw_old / rawc
            if o["level"] == "absorb" and o["basis"] == "old" and o["stat"] == "probe" and o["fix"] == "0":     # the implemented path, by its reference function
                U, K, Dnew, mlt, self.mmA, self.mmB = mm_refresh(Y, Om, Dw_old, raw, self.xd, self.mlt, self.mmA,
                                                                 self.mmB, k, o["gamma"], self.mmn > 0)
            else:
                if o["stat"] == "exact":
                    q, h, l = self.stats_exact(X, rawc, o["basis"] == "new")
                elif o["basis"] == "new":
                    q, h, l = self.stats_new_basis(rawc)
                if o["stat"] == "exact" or o["basis"] == "new":
                    z = (q.sum() / h.sum()).item()
                    rec["z"] = z
                g = o["gamma"] if self.mmn > 0 else 0.0
                self.mmA = g * self.mmA + (1 - g) * (q + z * z * l) * m_old * m_old
                self.mmB = g * self.mmB + (1 - g) * (h + z * l) * m_old
                mlt = self.mmA / self.mmB
                if o["level"] == "unit":                           # `_dmm_step` under LORA_DMM_LEVEL=unit
                    mlt = mlt / gmean(mlt)
                Dnew = rawc * mlt
                U, K = refresh(Y, Om, Dw_old, Dnew, k, "top", cdiag=raw / Dnew)
            self.mmn += 1
        else:
            mlt = self.mlt
            Dnew = rawc * mlt
            U, K = refresh(Y, Om, Dw_old, Dnew, k, o["select"], cdiag=(raw / Dnew) if o["rule"] == "mm" else None)
        Un = torch.linalg.qr((Dnew / Dw_old).sqrt().unsqueeze(1) * U).Q       # the new basis in the old coordinates
        rec["ovl"] = ((U_old.T @ Un).square().sum() / k).item() if self.nref > 0 else None
        if exact:
            rec["z_new"] = leftover_level(X, Un)
            sc = (Dw_old / Dnew).sqrt()
            rec["lvl"] = leftover_level(X * sc.unsqueeze(1) * sc.unsqueeze(0), U)
            del X
        self.U, self.K, self.Dw, self.mlt = U, K, Dnew, mlt
        self.G = probe_columns(self.d, self.p, self.gen, "rademacher", U.dtype, U.device)
        self.Om, self.Ny = reseed(U, K, self.G)
        self.xd = 1.0 + (U.square() * (K - 1.0)).sum(1)
        self.xdok = True
        self.qs.zero_()
        self.nref += 1
        rec.update(ran=bool(ran), gm=gmean(mlt).item(), ls=mlt.log().std().item(), K_max=K.max().item(),
                   K_min=K.min().item())
        return rec


def exact_block(C, k, iters, dt):
    """Exact top-k and the exact MM diagonal iteration on C (whitened by polon's D_t): per iteration (L, J1, z, the
    multiplier's log-std). Iteration 0 is polon's diagonal."""
    d = C.shape[0]
    C = C.to(dt)
    m = torch.ones(d, dtype=dt, device=C.device)
    out = []
    for it in range(iters + 1):
        mi = m.rsqrt()
        lam, V = torch.linalg.eigh(C * mi.unsqueeze(1) * mi.unsqueeze(0))
        lb = lam[:-k].clamp_min(0)
        S1, S2 = lb.sum(), lb.square().sum()
        z = S2 / S1
        out.append(dict(it=it, L=1 - math.sqrt((k + (S1 * S1 / S2).item()) / d),
                        J1=1 - ((k + S1) / (d * (k + S2)).sqrt()).item(), z=z.item(), ls=m.log().std().item(),
                        lam_k=lam[-k].item(), lam_max=lam[-1].item()))
        if it == iters:
            break
        Vb2 = V[:, :-k].square()
        h, q, l = Vb2 @ lb, Vb2 @ lb.square(), V[:, -k:].square().sum(1)
        del Vb2, V
        m = m * (q + z * z * l) / (z * (h + z * l))
        m = m / m.log().mean().exp()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True, help="<layer>.<module>.<A|B>")
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--variants", default=VARIANTS)
    ap.add_argument("--p", type=int, default=None, help="probe columns (default: the run's lowrank_oversample)")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--until", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_exact", action="store_true", help="skip z_old / z_new / lvl (no d x d product per variant)")
    ap.add_argument("--exact_steps", default="", help="comma list: exact top-k + exact MM iteration at these steps")
    ap.add_argument("--exact_iters", type=int, default=6)
    ap.add_argument("--exact_dtype", default="auto", choices=["auto", "fp32", "fp64"])
    ap.add_argument("--check_jt", action="store_true", help="compare the trace form with surrogate_jt at each refresh")
    ap.add_argument("--raw_from", default="saved", choices=["saved", "rows"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws, steps = f["rows"].to(dev), f["raw"].to(dev), f["steps"].tolist()
    n, r, d = rows.shape
    assert steps == list(range(steps[0], steps[0] + n)) and steps[0] == 1, steps[:3]
    if a.until:
        n = min(n, a.until)
    cb, stride, every, warm = f["curvature_beta"], f["sketch_stride"], f["refresh_every"], f["refresh_warmup"]
    delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
    p = a.p or f["oversample"]
    k = a.k or max(min(f["rank"], d - p), 1)
    b = cb ** stride
    specs = [x for x in a.variants.split(";") if x]
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p, gen, "rademacher", torch.float32, dev)
    sims = [Sim(parse(x), d, k, p, torch.Generator(device=dev).manual_seed(a.seed + 1 + v), dev, U0, G0)
            for v, x in enumerate(specs)]
    Td = torch.zeros(d, d, device=dev)
    W = torch.zeros(d, d, device=dev)
    a_w, seen = 1.0, False
    raw_rec = torch.full((d,), float(f["metric_init"] or 0.0), device=dev)
    raw_err = 0.0
    exact_steps = {int(x) for x in a.exact_steps.split(",") if x}
    edt = {"fp32": torch.float32, "fp64": torch.float64,
           "auto": torch.float64 if d <= 2048 else torch.float32}[a.exact_dtype]
    out = dict(side=a.side, name=f["name"], d=d, k=k, p=p, r=r, n_steps=n, beta=cb, stride=stride, every=every,
               delta=delta, variants=specs, refresh=[], exact=[])
    load_s = time.time() - t0
    t1 = time.time()
    exact_s = 0.0

    def score(step):
        C = dense_c(Td, delta)
        trC2 = C.square().sum()
        row = dict(step=step, J_diag=(1.0 - (d / trC2).sqrt()).item(), J=[])
        for sim in sims:
            row["J"].append(lowrank_j(C, trC2, sim.U, sim.K, None if sim.o["rule"] != "mm" else sim.mlt))
        return C, row

    for t in range(1, n + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        raw_rec.mul_(cb).add_(Z.square().sum(0), alpha=1.0 - cb)
        raw_err = max(raw_err, ((raw_rec - raws[t - 1]).abs().max() / raws[t - 1].max()).item())
        raw = raws[t - 1] if a.raw_from == "saved" else raw_rec
        if t % stride == 0:
            Td.mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
            W.mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
            a_w *= b
            seen = True
            for sim in sims:
                sim.observe(Z, b)
        is_due = due(t, every, warm) and seen and bool(raw.max() > 0)
        if is_due:
            recs = [sim.refresh(raw, t, W, a_w, not a.no_exact) for sim in sims]
            W.zero_()
            a_w = 1.0
        if is_due or t in exact_steps:
            C, row = score(t)
            row["refresh"] = bool(is_due)
            if is_due:
                row["var"] = recs
            if a.check_jt:
                Dt = raw / raw.max() + delta
                T = C * Dt.sqrt().unsqueeze(1) * Dt.sqrt().unsqueeze(0)
                row["J_canon"] = [surrogate_jt(T, (Dt * (s.mlt if s.o["rule"] == "mm" else 1.0)).sqrt(), s.U, s.K)
                                  for s in sims]
                del T
            if t in exact_steps:
                te = time.time()
                row["exact"] = exact_block(C, k, a.exact_iters, edt)
                exact_s += time.time() - te
            out["refresh"].append(row)
            del C
    if dev.type == "cuda":
        torch.cuda.synchronize()
    out.update(raw_rebuild_err=raw_err, load_s=load_s, replay_s=time.time() - t1 - exact_s, exact_s=exact_s,
               device=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    fm = lambda v, w=6, nd=3: (" " * (w - 1) + "-") if v is None else f"{v:{w}.{nd}f}"
    print(f"## {a.side}  d={d} k={k} p={p}  rows {n} steps  raw rebuilt from rows: max err {raw_err:.2e} of max raw")
    print("J_T,w after each refresh (variant columns in order):")
    for v, x in enumerate(specs):
        print(f"  v{v}: {x}")
    print("  step  J_diag " + " ".join(f"{'v' + str(v):>6}" for v in range(len(specs))))
    for row in out["refresh"]:
        print(f"  {row['step']:4d}{'' if row['refresh'] else '*'} {fm(row['J_diag'])} " + " ".join(fm(j) for j in row["J"]))
    if a.check_jt:
        err = max(abs(x - y) for row in out["refresh"] for x, y in zip(row["J"], row["J_canon"]))
        print(f"  trace form vs surrogate_jt: max |ΔJ| = {err:.2e}")
    for v, x in enumerate(specs):
        if parse(x)["rule"] != "mm" and v != 0:
            continue
        print(f"v{v} {x}:  step     z_used    z_old    z_new      lvl    ovl       gm     ls  xd_err")
        for row in out["refresh"]:
            if not row["refresh"]:
                continue
            c = row["var"][v]
            print(f"        {row['step']:6d} {fm(c.get('z'), 10, 2)} {fm(c.get('z_old'), 8, 2)} {fm(c.get('z_new'), 8, 2)} "
                  f"{fm(c.get('lvl'), 8, 3)} {fm(c['ovl'])} {fm(c['gm'], 8, 2)} {fm(c['ls'])} {fm(c.get('xd_err'), 7, 4)}")
    for row in out["refresh"]:
        if "exact" in row:
            print(f"exact @ step {row['step']} ({'fp64' if edt == torch.float64 else 'fp32'} eigh): "
                  + "  ".join(f"it{e['it']}: L {e['L']:.3f} J1 {e['J1']:.3f} z {e['z']:.2f}" for e in row["exact"]))
    print(f"DMM_REPLAY_OK {a.side} load {load_s:.1f}s replay {out['replay_s']:.1f}s exact {exact_s:.1f}s "
          f"({out['device']})", flush=True)


if __name__ == "__main__":
    main()
