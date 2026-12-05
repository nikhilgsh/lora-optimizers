"""Oracle floor of the diagonal + rank-k d-side family under the LINEAR criterion Φ(Y; T) = tr(Y T) - log det Y
(docs/notes/dside_metric_coherent.md), and the candidates placed against it.

Score of a member Y against the held-out target T̄ (per coordinate, 0 = the unrestricted optimum Y = T̄^-1):
    s(Y) = [tr(Y T̄) - d - log det(Y T̄)] / d                       at the member's OWN scale
    s*(Y) = log(tr(Y T̄) / d) - log det(Y T̄) / d = min_c s(c Y)     at its BEST overall scale
T̄ = (T_4 + T_5) / (2 τ) + δ I, T_s the running average (decay β^6 per update of a stream, as dmm_dirs / online_linear)
of stream s = step mod 6; τ = max diagonal of the pooled streams 0-2; δ = 1e-8. tr(Y T̄) = Σ_u w_u a_u(Y) + δ tr Y is
LINEAR in the held-out blocks (a_u = tr(Y Z_uᵀ Z_u) / τ), so it is unbiased block by block; log det T̄ is common to all
members and cancels in every DIFFERENCE, which is the primary output. Standard errors: block bootstrap over held-out
steps (time blocks of 12 steps, jx_noise.boot_mults), the same resamples for every member; conditional on the fitted
members (no fit noise), except that hindsight scalars are refitted in every resample.

Members (all with k = 256 directions):
  polon        the sketch-based optimizer's state as replayed on streams 0-2 (dmm_derived.Sketch), at D0
  rule         the per-update rule as replayed: online_linear.adf_step variant "adfd_noD", started from polon at step 64
  rule_first / rule_first_floor / rule_ffr
               the optimizer's `--lowrank_track_start first`, + `--lowrank_track_floor`, + `--lowrank_track_rebase`:
               a replay that CALLS the optimizer's own `_oi_first_state`, `_oi_clip`, `_oi_reexpress`, `_cholqr2`
               (lora_playground/optim.py) on the captured rows and mirrors the body of `_oi_observe` around them
  A            Floor A: exact top-k eigenvectors of the pooled running average of streams 0-2 whitened by polon's D0;
               weights K_i = u_iᵀ C_3 u_i and level ℓ = tr(P C_3) / (d - k) from stream 3 (independent of the basis),
               then the constraint K_i >= ℓ (`_oi_clip`)
  B            Floor B: the diagonal free. Alternation on the pooled streams 0-2: top-k at the current D with in-sample
               (K, ℓ) (Theorem 2(f)), then the diagonal condition (Y M)_jj = 1 at that fixed core (Theorem 2(d)) by
               damped fixed-point sweeps D <- D diag(Y M)^η with the bound ℓ D_j >= 1e-4 M_jj; each round's member has
               its scalars cross-fitted on stream 3 and is validated on stream 3 (profile criterion over the scalars);
               B = the round with the lowest validation, B_last = the last round
  C            Floor C (hindsight): the same alternation on pooled streams 0-3 (the target's own time weights: every
               stream average uses the same decay), stopped at B's validated round, scalars = the criterion's closed
               form on the HELD-OUT target itself (refitted per bootstrap resample), constraint K_i >= ℓ
  A_hs, B_hs   A's / B's (D, U) with the same hindsight scalars;  A_ins, B_ins, C_ins  in-sample scalars
  F1, F0 (+ _p3)  the quadratic-objective members saved by family_floor.py
Absolute level (secondary): log det of the truth-pass target Σ_ck α_ck T*_ck (jx_noise.interp_alpha, clamp), with the
passes' halves and quarters to read the bias of log det of a sample average off its 1 / n dependence.

    python scripts/diag/phi_floor.py run --side 3.q_proj.B
    python scripts/diag/phi_floor.py summary
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers

SAVE = "/mnt/ceph/users/nghosh/dside_kl_fit/family_floor"
TRUTH = "/mnt/ceph/users/nghosh/dside_kl_fit/early_truth_b16"
STATS = "/mnt/ceph/users/nghosh/dside_kl_fit/phi_floor"
SIDES = ("3.up_proj.B", "3.gate_proj.B", "3.down_proj.A", "3.q_proj.A", "3.q_proj.B", "3.v_proj.B")
HS = ("A_hs", "B_hs", "C")
ORDER = ("polon", "rule", "rule_first", "rule_first_floor", "rule_ffr", "A", "B", "B_last", "C", "A_hs", "B_hs",
         "A_ins", "B_ins", "C_ins", "F1", "F0", "F1_p3", "F0_p3")


def sym(A):
    return 0.5 * (A + A.T)


# ───────────────────────────────────────── members and per-block statistics ─────────────────────────────────────────
def member_consts(D, w, U, W):
    """tr Y and log det Y of Y = D^-1/2 (w I + U W Uᵀ) D^-1/2 (fp64). U need not be orthonormal."""
    d = D.shape[0]
    g2 = D.double().reciprocal()
    Ud, Wd = U.double(), W.double()
    trY = w * g2.sum() + ((Ud.T @ (g2.unsqueeze(1) * Ud)) * Wd).sum()
    ld = g2.log().sum() + d * math.log(w) + torch.linalg.slogdet(
        torch.eye(Ud.shape[1], dtype=torch.float64, device=U.device) + Wd @ (Ud.T @ Ud) / w)[1]
    return trY.item(), ld.item()


def block_stats(Zh, D, w, U, W, keep_v2=False, chunk=16):
    """a_u = tr(Y Z_uᵀ Z_u) for every block of Zh (n, r, d; already divided by sqrt(τ)); with keep_v2 also
    ‖Z̃_u u_i‖² (n, k) and ‖Z̃_u‖² (n,), Z̃ = Z D^-1/2."""
    g = D.float().rsqrt()
    Uf, Wd = U.float(), W.double()
    a, z2s, v2s = [], [], []
    for i in range(0, Zh.shape[0], chunk):
        Zt = Zh[i:i + chunk] * g
        z2 = Zt.double().square().sum((1, 2))
        V = (Zt @ Uf).double()
        G = V.transpose(1, 2) @ V
        a.append(w * z2 + (G * Wd).sum((1, 2)))
        z2s.append(z2)
        if keep_v2:
            v2s.append(G.diagonal(dim1=1, dim2=2).clone())
    return torch.cat(a).cpu(), torch.cat(z2s).cpu(), (torch.cat(v2s).cpu() if keep_v2 else None)


def dense_trace(Tm, D, w, U, W):
    """tr(Y Tm) from the dense matrix (fp64)."""
    g = D.double().rsqrt()
    C = Tm.double() * g.unsqueeze(1) * g.unsqueeze(0)
    Ud = U.double()
    return (w * C.diagonal().sum() + ((Ud.T @ (C @ Ud)) * W.double()).sum()).item()


# ───────────────────────────────────────── the family's block minimizers ────────────────────────────────────────────
def eig_top(M, D, k, edt):
    """(all eigenvalues ascending fp64, top-k eigenvectors) of D^-1/2 M D^-1/2."""
    g = D.to(M.dtype).rsqrt()
    lam, V = torch.linalg.eigh(sym(M * g.unsqueeze(1) * g.unsqueeze(0)).to(edt))
    U = V[:, -k:].to(M.dtype).contiguous()
    del V
    return lam.double().clamp_min(1e-12), U


def rayleigh(Mx, D, U):
    """K_i = u_iᵀ C u_i and ℓ = tr(P C) / (d - k) of C = D^-1/2 Mx D^-1/2 at the basis U (Theorem 2(a)); fp64 sums."""
    d, k = U.shape
    g = D.to(Mx.dtype).rsqrt()
    K = ((Mx @ (g.unsqueeze(1) * U)) * (g.unsqueeze(1) * U)).double().sum(0).clamp_min(1e-12)
    tr = (Mx.diagonal().double() * g.double().square()).sum()
    return K, ((tr - K.sum()) / (d - k)).item()


def clip(K, ell, d):
    """The constraint K_i >= ℓ by the optimizer's own `_oi_clip` (trace-conserving pooling). Returns K, ℓ, n clipped."""
    from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
    Kn, ln, nc = LR._oi_clip(K.unsqueeze(0), torch.as_tensor([ell], dtype=K.dtype, device=K.device), d)
    return Kn[0], ln[0].item(), int(nc[0].item())


def diag_solve(M, D, U, K, ell, lb, n_sw, tol):
    """Theorem 2(d) at the fixed core (U, K, ℓ): minimize f(D) = tr(R C(D)) + Σ log D_j, C = D^-1/2 M D^-1/2, by
    D <- max(D a^η, lb), a = diag(R C); η halves when f rises. Returns D, sweeps, final max |a - 1| off the bound,
    number of coordinates on the bound, number of rejected sweeps."""
    Kc, Md = (1.0 / K - 1.0 / ell).to(M.dtype), M.diagonal()

    def af(Dx):
        g = Dx.rsqrt()
        gU = g.unsqueeze(1) * U
        a = Md * g * g / ell + (((M @ gU) * Kc) * gU).sum(1)
        return a, (a.double().sum() + Dx.double().log().sum()).item()

    a, f = af(D)
    eta, n_rej, it = 1.0, 0, 0
    for it in range(1, n_sw + 1):
        Dn = torch.maximum(D * a.clamp(1e-3, 1e3) ** eta, lb)
        an, fn = af(Dn)
        if fn > f + 1e-9 * abs(f):
            eta *= 0.5
            n_rej += 1
            if eta < 1 / 64:
                break
            continue
        D, a, f = Dn, an, fn
        free = D > lb * (1 + 1e-6)
        if (a[free] - 1).abs().max().item() < tol:
            break
    free = D > lb * (1 + 1e-6)
    return D, it, (a[free] - 1).abs().max().item(), int((~free).sum()), n_rej


def alternate(M, Mval, D0, k, edt, rounds, n_sw, tol, log, tag, patience=3, stop_at=None):
    """Alternation of top-k at D (Theorem 2(f), in-sample scalars) with the diagonal condition (Theorem 2(d)) on M.
    Mval (or None): the independent stream for cross-fitted scalars and the validation value of every round.
    Returns the list of rounds: dict(D, U, lam_top, ell_in, K_cf, ell_cf, val, insample, ...)."""
    d = M.shape[0]
    D = D0.to(M.dtype).clone()
    out, best = [], None
    Md = M.diagonal()
    for rd in range(rounds + 1):
        ts = time.time()
        lam, U = eig_top(M, D, k, edt)
        K_in, ell_in = lam[-k:].clone(), lam[:d - k].mean().item()
        sld = D.double().log().sum().item()
        rec = dict(round=rd, D=D.clone(), U=U, K_in=K_in, ell_in=ell_in,
                   insample=(sld + (d - k) * math.log(ell_in) + K_in.log().sum().item()) / d,
                   uniq_min=(ell_in * D / Md).min().item(), uniq_med=(ell_in * D / Md).median().item(),
                   logD_std=(D / D0.to(M.dtype)).log().std().item())
        if Mval is not None:
            Kc, lc = rayleigh(Mval, D, U)
            Kc, lc, nc = clip(Kc, lc, d)
            rec.update(K_cf=Kc, ell_cf=lc, n_clip_cf=nc, val=(sld + (d - k) * math.log(lc) + Kc.log().sum().item()) / d)
            if best is None or rec["val"] < best[0] - 1e-6:
                best = (rec["val"], rd)
        out.append(rec)
        stop = rd == rounds or (stop_at is not None and rd >= stop_at) or \
            (Mval is not None and rd - best[1] >= patience) or \
            (len(out) > 1 and out[-2]["insample"] - rec["insample"] < 1e-6)
        msg = f"   {tag} round {rd}: in-sample {rec['insample']:+.5f}" + (f" validation {rec['val']:+.5f} (clipped {rec['n_clip_cf']})" if Mval is not None else "") + \
            f" ℓ {ell_in:.4f} min ℓD/M_jj {rec['uniq_min']:.2e} log(D/D0) std {rec['logD_std']:.3f}"
        if not stop:
            lb = 1e-4 * Md / ell_in
            D, n_it, resid, n_lb, n_rej = diag_solve(M, D, U, K_in, ell_in, lb, n_sw, tol)
            rec.update(sweeps=n_it, resid=resid, n_bound=n_lb, n_rej=n_rej)
            msg += f" | diagonal: {n_it} sweeps, max |(YM)_jj - 1| {resid:.1e}, on bound {n_lb}, rejected {n_rej}"
        log(msg + f" [{time.time() - ts:.0f}s]")
        if stop:
            break
    return out


# ───────────────────────────────────────── the optimizer's tracker options, replayed ────────────────────────────────
class OiTracker:
    """`_oi_observe` of LowRankCurvatureWhitenLoRA for one member with lowrank_track_start='first' and the options
    floor / rebase, calling the optimizer's own `_oi_first_state`, `_oi_clip`, `_oi_reexpress`, `_cholqr2`."""

    def __init__(self, k, floor, rebase, delta):
        from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
        self.LR, self.k, self.floor, self.rebase, self.delta = LR, k, floor, rebase, delta
        self._cholqr2 = LR._cholqr2
        self.U = self.K = self.l = self.W = None
        self.dead, self.n, self.nclip = False, 0, 0

    def observe(self, Z, q, t, cb_run, beta):
        """Z (r, d) block; q (d,) the fit streams' pooled diagonal BEFORE this block; beta the decay of this update."""
        if self.dead or t - 1 < 1 or float(q.max()) <= 0:
            return
        LR, k = self.LR, self.k
        d = Z.shape[1]
        tau = q.max()
        s0 = 1.0 - cb_run ** max(t - 1, 1)
        wh = ((q / tau + self.delta).rsqrt() * (s0 / tau).sqrt()).unsqueeze(0)
        Zt = Z.unsqueeze(0) * wh.unsqueeze(1)
        z2 = Zt.square().sum((1, 2))
        rho = 1.0 - beta
        try:
            if self.U is None:
                Un, Kn, ln = LR._oi_first_state(self, Zt, k, beta)
            else:
                U, K, l = self.U, self.K, self.l
                if self.rebase:
                    U, K, l = LR._oi_reexpress(self, U, K, l, wh / self.W.clamp_min(1e-30))
                V = Zt @ U
                v2 = V.square().sum(1)
                Un = LR._cholqr2(U + (rho / beta) * (Zt.transpose(-2, -1) @ (V / K.unsqueeze(1))))
                Kn = beta * K + rho * v2
                ln = (beta * ((d - k) * l + K.sum(-1)) + rho * z2 - Kn.sum(-1)) / (d - k)
            if self.floor:
                Kn, ln, nc = LR._oi_clip(Kn, ln, d)
                self.nclip = int(nc[0].item())
        except torch.linalg.LinAlgError:
            self.dead = True
            return
        if not (bool(torch.isfinite(Un).all()) and bool((Kn > 0).all()) and bool((ln > 0).all())):
            self.dead = True
            return
        self.U, self.K, self.l, self.W = Un, Kn, ln, wh
        self.n += 1


# ───────────────────────────────────────── run (GPU) ─────────────────────────────────────────────────────────────────
def run(a):
    from dmm_derived import NS, ROWS, Sketch
    from dmm_replay import due
    from jx_noise import interp_alpha
    from lora_playground.warm_sketch import probe_columns
    from online_linear import VARIANTS, adf_step, member
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(ROWS, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    steps = sorted(int(x) for x in a.steps.split(","))
    N = steps[-1]
    rows, raws = f["rows"][:N].to(dev), f["raw"][:N].to(dev)
    _, r, d = rows.shape
    cb, every, warm = f["curvature_beta"], f["refresh_every"], f["refresh_warmup"]
    p_, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** NS
    edt = torch.float64 if d <= 2048 else torch.float32
    wdt = edt
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p_, gen, "rademacher", torch.float32, dev)
    sk = Sketch(d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + 2), dev, U0, G0, "top")
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    rule, last_fit = None, None
    oi = {"rule_first": OiTracker(k, False, False, a.delta), "rule_first_floor": OiTracker(k, True, False, a.delta),
          "rule_ffr": OiTracker(k, True, True, a.delta)}
    eyek = torch.eye(k, dtype=torch.float64, device=dev)
    out = dict(side=a.side, d=d, k=k, r=r, cb=cb, delta=a.delta, steps=steps, rows=[])
    os.makedirs(a.stats_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    logf = open(os.path.splitext(a.out)[0] + ".log", "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    truth = {}
    if not a.no_truth:
        from pop_truth_early import load_truth
        layer, mod, sd = a.side.split(".")
        for ck in (100, 200, 300):
            Tt, _, meta = load_truth(TRUTH, ck, int(layer), mod, sd, dev)
            truth[ck] = {key: Tt[key].float() for key in ("p1", "p2", "a1", "b1", "a2", "b2")}
            del Tt
            log(f"truth {ck} loaded: draws per block {meta['N_block']} [{time.time() - t0:.0f}s]")

    def process(t):
        ts = time.time()
        Tb = sum(T[:3]) / 3
        tau = Tb.diagonal().amax()
        Dp = Tb.diagonal() / tau + a.delta

        def dm(Tm):
            M = sym(Tm / tau).to(wdt)
            M.diagonal().add_(a.delta)
            return M

        us = [u for u in range(1, t + 1) if u % NS in (4, 5)]
        Zh = rows[[u - 1 for u in us]].float() / math.sqrt(r * tau.item())
        mem, info, hs = {}, {}, {}
        mem["polon"] = (Dp, 1.0, sk.U, torch.diag(1.0 / sk.K.double() - 1.0))
        info["polon"] = dict(basis_step=sk.fit_step, K_min=sk.K.min().item(), K_max=sk.K.max().item())
        if rule is not None and not rule.get("dead"):
            Dr, w, U, W = member(rule)
            mem["rule"] = (Dr * (1.0 - cb ** t) / tau, w, U, W)
            Kd = rule["M"].diagonal()
            info["rule"] = dict(n=rule["n"], ell=rule["ell"], K_over_ell_min=(Kd.min() / rule["ell"]).item(),
                                n_K_below_ell=int((Kd < rule["ell"]).sum()), overlap_polon=((U.T @ sk.U).square().sum() / k).item())
        for nm, tr_ in oi.items():
            if tr_.dead or tr_.U is None:
                info[nm] = dict(dead=tr_.dead, n=tr_.n)
                continue
            l = tr_.l[0].item()
            mem[nm] = (Dp, 1.0 / l, tr_.U[0], torch.diag(1.0 / tr_.K[0].double() - 1.0 / l))
            info[nm] = dict(n=tr_.n, ell=l, K_over_ell_min=(tr_.K[0].min() / l).item(), n_clipped_last=tr_.nclip,
                            n_K_below_ell=int((tr_.K[0] < l).sum()), overlap_polon=((tr_.U[0].T @ sk.U).square().sum() / k).item(),
                            orth_err=(tr_.U[0].T @ tr_.U[0] - eyek.float()).abs().max().item())
        # ---- floors
        M3, Mv = dm(Tb), dm(T[3])
        Dpw = Dp.to(wdt)
        kw = lambda K, ell: torch.diag(1.0 / K.double() - 1.0 / ell)
        rB = alternate(M3, Mv, Dpw, k, edt, a.rounds, a.sweeps, a.tol, log, f"{a.side} step {t} B")
        jb = min(range(len(rB)), key=lambda i: rB[i]["val"])
        A, B, BL = rB[0], rB[jb], rB[-1]
        mem["A"] = (A["D"], 1.0 / A["ell_cf"], A["U"], kw(A["K_cf"], A["ell_cf"]))
        mem["A_ins"] = (A["D"], 1.0 / A["ell_in"], A["U"], kw(A["K_in"], A["ell_in"]))
        mem["B"] = (B["D"], 1.0 / B["ell_cf"], B["U"], kw(B["K_cf"], B["ell_cf"]))
        mem["B_last"] = (BL["D"], 1.0 / BL["ell_cf"], BL["U"], kw(BL["K_cf"], BL["ell_cf"]))
        mem["B_ins"] = (B["D"], 1.0 / B["ell_in"], B["U"], kw(B["K_in"], B["ell_in"]))
        strip = lambda rs: [{key: v for key, v in x.items() if not torch.is_tensor(v)} for x in rs]
        info["A"] = dict(ell_cf=A["ell_cf"], ell_in=A["ell_in"], n_clip=A["n_clip_cf"], overlap_polon=((A["U"].float().T @ sk.U).square().sum() / k).item(),
                         K_cf_over_K_in_median=(A["K_cf"] / A["K_in"]).median().item())
        lD = (B["D"] / Dpw).log()
        info["B"] = dict(round=jb, rounds_run=len(rB) - 1, traj=strip(rB), ell_cf=B["ell_cf"], n_clip=B["n_clip_cf"],
                         uniq_min=B["uniq_min"], n_bound=rB[jb - 1].get("n_bound", 0) if jb else 0,
                         uniq_smallest5=torch.sort(B["ell_in"] * B["D"] / M3.diagonal()).values[:5].tolist(),
                         logD_std=lD.std().item(), overlap_A=((B["U"].T @ A["U"]).square().sum() / k).item(),
                         diverged=bool(jb < len(rB) - 1 and rB[-1]["val"] > B["val"] + 1e-4))
        del M3, Mv
        M4 = dm(sum(T[:4]) / 4)
        rC = alternate(M4, None, Dpw, k, edt, a.rounds, a.sweeps, a.tol, log, f"{a.side} step {t} C", stop_at=jb)
        Cc = rC[-1]
        mem["C_ins"] = (Cc["D"], 1.0 / Cc["ell_in"], Cc["U"], kw(Cc["K_in"], Cc["ell_in"]))
        info["C"] = dict(round=len(rC) - 1, traj=strip(rC), uniq_min=Cc["uniq_min"],
                         uniq_smallest5=torch.sort(Cc["ell_in"] * Cc["D"] / M4.diagonal()).values[:5].tolist(),
                         logD_std=(Cc["D"] / Dpw).log().std().item(), overlap_B=((Cc["U"].T @ B["U"]).square().sum() / k).item())
        del M4
        hs_base = {"A_hs": (A["D"], A["U"]), "B_hs": (B["D"], B["U"]), "C": (Cc["D"], Cc["U"])}
        for tag in ("", "_p3"):
            pth = os.path.join(SAVE, f"{a.side}_step{t}{tag}.pt")
            if not os.path.exists(pth):
                continue
            sv = torch.load(pth, map_location=dev, weights_only=False)
            sc = sv["tau"] / tau.item()                     # the file's units T / τ_file -> T / τ
            F1, F0 = sv["F1"], sv["F0"]
            mem["F1" + tag] = (F1["D"] * sc, 1.0, F1["U"], torch.diag(1.0 / F1["K"].double() - 1.0))
            G = F0["G"].double()
            mem["F0" + tag] = (sv["D0"] * (-F0["a"]).exp() * sc, 1.0, F0["G"],
                               -torch.linalg.inv(torch.eye(G.shape[1], dtype=torch.float64, device=dev) + G.T @ G))
            del sv
        # ---- per-block statistics on the held-out streams
        st = dict(us=us, tau=tau.item(), d=d, k=k, cb=cb, delta=a.delta, t=t, m={}, hs={})
        for nm, (D, w, U, W) in mem.items():
            av, _, _ = block_stats(Zh, D, w, U, W)
            trY, ld = member_consts(D, w, U, W)
            st["m"][nm] = dict(a=av, trY=trY, ld=ld)
        for nm, (D, U) in hs_base.items():
            _, z2, v2 = block_stats(Zh, D, 1.0, U, torch.zeros(k, k, dtype=torch.float64, device=dev), keep_v2=True)
            g2 = D.double().reciprocal()
            st["hs"][nm] = dict(z2=z2, v2=v2, e=(U.double().square() * g2.unsqueeze(1)).sum(0).cpu(), trDinv=g2.sum().item(),
                                sumlogD=D.double().log().sum().item())
        # check that the per-block sums reproduce the dense trace (polon)
        Tbar = dm(0.5 * (T[4] + T[5]))
        dn = dense_trace(Tbar, *mem["polon"])
        wb = torch.tensor(stream_w(t, us, b), dtype=torch.float64)
        pb = (wb @ st["m"]["polon"]["a"]).item() + a.delta * st["m"]["polon"]["trY"]
        assert abs(dn - pb) < 2e-3 * abs(dn), (dn, pb)
        chk = f"per-block trace vs dense trace (polon): rel {abs(dn - pb) / abs(dn):.1e}"
        # ---- absolute level: log det of the truth-pass target (and of its halves / quarters)
        if truth:
            al = interp_alpha(t, cb, N, 0, clamp=True)
            tot = sum(al.values())
            lds, trs = {}, {}
            for nm_, parts in (("full", ("p1", "p2")), ("p1", ("p1",)), ("p2", ("p2",)), ("a1", ("a1",)), ("b1", ("b1",)), ("a2", ("a2",)), ("b2", ("b2",))):
                Tt = dm(sum(al[ck] * sum(truth[ck][p] for p in parts) / len(parts) for ck in al)).double()
                sgn, ldv = torch.linalg.slogdet(Tt)
                lds[nm_] = ldv.item() if sgn.item() > 0 else None
                if nm_ == "full":
                    trs = {nm: dense_trace(Tt, *mem[nm]) for nm in mem}
                    st["truth_diag_ratio"] = (Tt.diagonal().sum() / Tbar.double().diagonal().sum()).item()
                    st["stream_ld"] = (lambda s_, v_: v_.item() if s_.item() > 0 else None)(*torch.linalg.slogdet(Tbar.double()))
                del Tt
            st.update(truth_ld=lds, truth_tr=trs, truth_alpha=al, truth_alpha_sum=tot)
        del Tbar
        torch.save(st, os.path.join(a.stats_dir, f"{a.side}_step{t}.pt"))
        row = dict(step=t, info=info, check=chk, s=time.time() - ts, **analyze_step(st, a.boot, a.block))
        out["rows"].append(row)
        log(f"## {a.side} step {t} [{row['s']:.0f}s, total {time.time() - t0:.0f}s] {chk}; B round {jb} of {len(rB) - 1}, min ℓD/M_jj {info['B']['uniq_min']:.2e}")
        for line in fmt_step(a.side, row):
            log(line)
        json.dump(out, open(a.out, "w"), indent=1)

    for t in range(1, N + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        if s < 3:
            q_pre = (T[0].diagonal() + T[1].diagonal() + T[2].diagonal()) / 3
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if s < 3:
            sk.observe(Z, t, cb)
            beta = cb ** (t - last_fit) if last_fit is not None else cb
            if rule is not None and not rule.get("dead"):
                try:
                    adf_step(rule, Z, cb ** (t - last_fit), *VARIANTS["adfd_noD"])
                except torch.linalg.LinAlgError:
                    rule["dead"] = True
            for tr_ in oi.values():
                tr_.observe(Z, q_pre, t, cb, beta)
            last_fit = t
        if due(t, every, warm) and sk.seen:
            sk.refresh(raws[t - 1], t)
        if t == a.start:        # online_linear.py's start: polon's state on the scale of the debiased running average
            Tb = sum(T[:3]) / 3
            tau = Tb.diagonal().amax()
            rule = dict(D=(tau * (Tb.diagonal() / tau + a.delta) / (1.0 - cb ** t)).clone(), U=sk.U.clone(), M=torch.diag(sk.K.double()),
                        ell=1.0, n=0, step_sq=0.0)
            del Tb
        if t in steps:
            process(t)
    out["wall_s"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=1)
    log(f"PHI_FLOOR_OK {a.side} rows {len(out['rows'])} of {len(steps)} wall {out['wall_s']:.0f}s")
    sys.exit(0 if len(out["rows"]) == len(steps) else 3)


# ───────────────────────────────────────── analysis (CPU) ───────────────────────────────────────────────────────────
def stream_w(t, us, b):
    """Half the weight of each held-out step u in its stream's running average at t (the target is the mean of two)."""
    w = []
    for u in us:
        later = sum(1 for v in us if v > u and v % 6 == u % 6)
        w.append(0.5 * (1.0 - b) * b ** later)
    return w


def boot_weights(t, us, b, block, B, rng):
    """(B, n) resampled weights: time blocks of `block` consecutive steps counted back from t drawn with replacement
    (jx_noise.boot_mults), each stream's total weight restored."""
    us = np.asarray(us)
    w = np.asarray(stream_w(t, list(us), b))
    blk = (t - us) // block
    nb = (t - 1) // block + 1
    cnt = rng.multinomial(nb, np.full(nb, 1.0 / nb), size=B)
    Mu = cnt[:, blk].astype(np.float64)
    W = np.zeros_like(Mu)
    for s in (4, 5):
        sel = us % 6 == s
        tot = (Mu[:, sel] * w[sel]).sum(1, keepdims=True)
        ok = tot[:, 0] > 0
        W[np.ix_(ok, sel)] = Mu[np.ix_(ok, sel)] * w[sel] * (w[sel].sum() / tot[ok])
        W[~ok] = np.nan
    return w, W[~np.isnan(W).any(1)]


def analyze_step(st, B, block, seed=0):
    """Scores up to the common constant (own scale: tr / d - 1 - ld / d; best scale: log(tr / d) - ld / d), every
    pairwise difference to A and B with bootstrap s.e., and the three headline differences."""
    from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
    d, k, t, delta = st["d"], st["k"], st["t"], st["delta"]
    w, W = boot_weights(t, st["us"], st["cb"] ** 6, block, B, np.random.default_rng(seed))
    Wa = np.vstack([w[None], W])                    # row 0 = the point estimate
    own, best, trs = {}, {}, {}
    for nm, m in st["m"].items():
        tr = Wa @ m["a"].numpy() + delta * m["trY"]
        trs[nm] = tr[0] / d
        own[nm] = tr / d - 1.0 - m["ld"] / d
        best[nm] = np.log(tr / d) - m["ld"] / d
    hsinfo = {}
    for nm, h in st["hs"].items():
        K = torch.from_numpy(Wa @ h["v2"].numpy()) + delta * h["e"]
        z = torch.from_numpy(Wa @ h["z2"].numpy()) + delta * h["trDinv"]
        l = (z - K.sum(1)) / (d - k)
        Kc, lc, nc = LR._oi_clip(K.clamp_min(1e-300), l, d)
        val = (h["sumlogD"] + (d - k) * lc.log() + Kc.log().sum(1)).numpy() / d
        own[nm] = best[nm] = val
        trs[nm] = 1.0
        hsinfo[nm] = dict(ell=lc[0].item(), n_clip=int(nc[0].item()), K_over_ell_min=(Kc[0].min() / lc[0]).item())
    res = dict(n_boot=int(W.shape[0]), n_heldout_blocks=len(st["us"]), scale={nm: float(v) for nm, v in trs.items()}, hs=hsinfo, diff={}, head={})

    def dv(x, y, tab):
        v = tab[x] - tab[y]
        return [float(v[0]), float(v[1:].std(ddof=1))]

    for nm in own:
        res["diff"][nm] = {f"{sc}-{ref}": dv(nm, ref, tab) for sc, tab in (("own", own), ("best", best)) for ref in ("A", "B", "C")}
    for rl in ("rule", "rule_ffr"):
        if rl not in own:
            continue
        for sc, tab in (("own", own), ("best", best)):
            num, den = tab["polon"] - tab[rl], tab["polon"] - tab["B"]
            fr = num / den
            res["head"][f"{rl}|{sc}"] = dict(i=dv("polon", rl, tab), ii=dv(rl, "A", tab), iii=dv("A", "B", tab), polon_B=dv("polon", "B", tab),
                                             frac=[float(fr[0]), float(np.nanstd(fr[1:], ddof=1))])
    if st.get("truth_ld"):
        L = st["truth_ld"]
        if all(v is not None for v in L.values()):
            h2 = 0.5 * (L["p1"] + L["p2"])
            h4 = 0.25 * (L["a1"] + L["b1"] + L["a2"] + L["b2"])
            ld_corr = L["full"] + (L["full"] - h2)
            res["truth"] = dict(ld_full_per_d=L["full"] / d, full_minus_half_per_d=(L["full"] - h2) / d, half_minus_quarter_per_d=(h2 - h4) / d,
                                ratio=(L["full"] - h2) / (h2 - h4) if h2 != h4 else None, ld_corrected_per_d=ld_corr / d,
                                stream_ld_per_d=None if st.get("stream_ld") is None else st["stream_ld"] / d,
                                trace_ratio_truth_over_stream=st["truth_diag_ratio"],
                                abs_plugin={nm: math.log(st["truth_tr"][nm] / d) - (st["m"][nm]["ld"] + L["full"]) / d for nm in st["truth_tr"]},
                                abs_corrected={nm: math.log(st["truth_tr"][nm] / d) - (st["m"][nm]["ld"] + ld_corr) / d for nm in st["truth_tr"]},
                                scale_truth={nm: st["truth_tr"][nm] / d for nm in st["truth_tr"]})
        else:
            res["truth"] = dict(singular=[key for key, v in L.items() if v is None])
    return res


def fmt_step(side, row):
    f2 = lambda v: f"{v[0]:+.4f} ({v[1]:.4f})" + ("*" if abs(v[0]) > 2 * v[1] else " ")
    lines = [f"   {'member':17s} scale  | own scale: - A            - B            | best scale: - A           - B            - C"]
    for nm in [x for x in ORDER if x in row["diff"]]:
        dd = row["diff"][nm]
        lines.append(f"   {nm:17s} {row['scale'][nm]:6.3f} | {f2(dd['own-A'])} {f2(dd['own-B'])} | {f2(dd['best-A'])} {f2(dd['best-B'])} {f2(dd['best-C'])}")
    for key, h in row["head"].items():
        lines.append(f"   [{key}] (i) polon - rule {f2(h['i'])}  (ii) rule - A {f2(h['ii'])}  (iii) A - B {f2(h['iii'])}  polon - B {f2(h['polon_B'])}  (i)/(polon - B) {h['frac'][0]:+.2f} ({h['frac'][1]:.2f})")
    tr = row.get("truth")
    if tr and "singular" not in tr:
        lines.append(f"   truth-pass log det T / d {tr['ld_full_per_d']:+.4f}; full - halves {tr['full_minus_half_per_d']:+.4f}, halves - quarters {tr['half_minus_quarter_per_d']:+.4f} "
                     f"(ratio {tr['ratio']:.2f}; 0.5 = the 1/n regime); best-scale score against the truth target, plug-in / corrected: "
                     + "  ".join(f"{nm} {tr['abs_plugin'][nm]:.3f} / {tr['abs_corrected'][nm]:.3f}" for nm in ("polon", "rule", "A", "B", "C_ins") if nm in tr["abs_plugin"]))
    elif tr:
        lines.append(f"   truth-pass target singular for {tr['singular']}: no absolute level")
    return lines


def summary(a):
    L = ["### Held-out Φ per coordinate on streams 4, 5: differences between members (the constant log det T̄ cancels). (s.e.) = block bootstrap over held-out steps "
         "(blocks of 12 steps), paired; * = more than 2 s.e. from zero.",
         "# own = at the member's own scale; best = at its best overall scale (log(tr(Y T̄)/d) - log det Y / d). scale = tr(Y T̄) / d.", ""]
    H = {}
    for side in SIDES:
        pj = os.path.join(a.dir, f"{side}.json")
        if not os.path.exists(pj):
            L.append(f"## {side}: missing")
            continue
        js = json.load(open(pj))
        for row in js["rows"]:
            ib = row["info"]["B"]
            L.append(f"## {side} step {row['step']} (held-out blocks {row['n_heldout_blocks']}, resamples {row['n_boot']}; polon basis of step {row['info']['polon']['basis_step']}; "
                     f"Floor B = round {ib['round']} of {ib['rounds_run']}, log(D_B/D0) std {ib['logD_std']:.3f}, min ℓD/M_jj {ib['uniq_min']:.2e}, on bound {ib['n_bound']}, "
                     f"{'validation ROSE after it' if ib['diverged'] else 'validation did not rise after it'}; A clipped {row['info']['A']['n_clip']}, B clipped {ib['n_clip']}, "
                     f"C clipped {row['hs']['C']['n_clip']})")
            L += fmt_step(side, row)
            L.append("")
            H[(side, row["step"])] = row["head"]
    f2 = lambda v: f"{v[0]:+.4f} ({v[1]:.4f})" + ("*" if abs(v[0]) > 2 * v[1] else " ")
    for key in ("rule|best", "rule|own", "rule_ffr|best", "rule_ffr|own"):
        L += [f"### Headline, {key.split('|')[0]} at {key.split('|')[1]} scale: (i) polon - rule, (ii) rule - Floor A, (iii) Floor A - Floor B, and (i) / (polon - Floor B)",
              f"{'side':14s} step | (i)              (ii)             (iii)            polon - B        | (i)/(polon - B)"]
        for (side, t), h in H.items():
            if key in h:
                x = h[key]
                L.append(f"{side:14s} {t:4d} | {f2(x['i'])} {f2(x['ii'])} {f2(x['iii'])} {f2(x['polon_B'])} | {x['frac'][0]:+.2f} ({x['frac'][1]:.2f})")
        L.append("")
    open(os.path.join(a.dir, "summary.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("run")
    s.add_argument("--side", required=True)
    s.add_argument("--steps", default="128,200,250,300")
    s.add_argument("--start", type=int, default=64)
    s.add_argument("--rounds", type=int, default=12)
    s.add_argument("--sweeps", type=int, default=60)
    s.add_argument("--tol", type=float, default=1e-3)
    s.add_argument("--delta", type=float, default=1e-8)
    s.add_argument("--boot", type=int, default=2000)
    s.add_argument("--block", type=int, default=12)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--no_truth", action="store_true")
    s.add_argument("--stats_dir", default=STATS)
    s.add_argument("--device", default="cuda")
    s.add_argument("--out", default=None)
    s = sub.add_parser("summary")
    s.add_argument("--dir", default="results/phi_floor")
    a = ap.parse_args()
    if a.mode == "summary":
        return summary(a)
    a.out = a.out or f"results/phi_floor/{a.side}.json"
    run(a)


if __name__ == "__main__":
    main()
