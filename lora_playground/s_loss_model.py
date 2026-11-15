"""Joint-across-groups fits of schedule loss laws (FSL, MPL) driven by a per-step rate.

Both laws are fitted with shared shape parameters and two group-specific parameters per group g (here a
group is a LoRA rank): the loss floor L_inf_g and a progress scale kappa_g that rescales the progress
clock of the signal term only.

FSL (`lora_playground.fsl_fit`, Liu et al. 2026 arXiv:2608.24814 eq. E.1), t_k = sum_{j<=k} r_j:
    L_k = L_inf_g + C1 (B1 + kappa_g t_k)^(-a1) + C2 sum_j (B2 + t_k - t_j)^(-a2) r_j^2
        = L_inf_g + [C1 kappa_g^(-a1)] ([B1/kappa_g] + t_k)^(-a1) + ...
so group g's 7-vector in fsl_fit's packing is
    p_g = [L_inf_g, logC1 - a1 log kappa_g, logB1 - log kappa_g, a1, logC2, logB2, a2].

MPL (Luo et al. 2025 arXiv:2503.12811, implementation `autolr.fsl`, law="mpl"), T_k = sum_{j<k} r_j:
    L_k = L0_g + A (kappa_g T_k)^(-alpha) - B sum_i (r_{i-1} - r_i)(1 - (1 + C r_i^(-gamma)(T_k - T_i))^(-beta))
so p_g = [L0_g, logA - alpha log kappa_g, alpha, logB, logC, log beta, gamma] in autolr.fsl's packing.

M2 = FSL with a drag clock on the progress term only (law="fsl_drag"): the progress clock t_k in the
C1 term is replaced by phi_k = sum_{j<=k} v(r_j), v(S) = S (1 - S/(2 S_m)); the noise clock is unchanged.
S_m is one extra parameter shared by all groups (theta gets log S_m appended last).

M5 = M2+M3p with incomplete forgetting: a fraction f (shared) of the injected noise S_j^(1+p) is persistent,
noise_k = C2 sum_j [(1 - f)(B2 + tau_k - tau_j)^(-a2) + f K_slow] S_j^(1+p); "m5a": K_slow = B2^(-a2) (never
forgotten); "m5b": K_slow = (B2 + s0 (k - j))^(-a2), forgotten on the step clock with shared scale s0.

M6 = M2+M3p with a progress clock of reduced efficiency at SMALL S: "m6a" v(S) = S (S/(S+S_lo))^a (1 - S/(2S_m));
"m6b" v(S) = M2's S(1 - S/(2S_m)) above a crossover S_c and v(S_c)(S/S_c)^a1 below it (see _FSLExtGroup.clock).

fsl_sign = the SignSGD FSL (Li et al. 2026, arXiv:2611.16560, eq. 7 / App. H.1 eq. 80) at fixed batch size, with
the step-norm S standing in for SignSGD's eta (both are the per-step update norm up to a constant): FSL's
7 parameters and form, but the noise sum is per step with the right-endpoint lag t_k - t_j (lag 0 for the last
step) instead of fsl_fit's 50-step blocks at the block-midpoint lag (sign_fsl_geometry). The sqrt(B) clock factor
and 1/sqrt(B) noise intensity are constants at fixed B and are absorbed into B1, C1, B2, C2.

M3p = FSL with noise injection S_j^(1+p) in place of S_j^2 (law="fsl_pow"; stationary floor ~ S^p), p one
shared parameter in P_BOUNDS; "fsl_drag_pow" combines M2 and M3p. theta appends log S_m then p.

log kappa of the first group is fixed at 0 (kappa only matters relative to C1/A). Objective for both:
Huber (delta 1e-3) on log L_pred - log L_real, every eval point weighted equally, multistart; the
per-group Jacobian from the library is chained through d p_g / d theta.

Joint parameter vector theta = shared (7 - 1 = 6 entries: the law's vector without L_inf) followed by
L_inf_g for every group, then log kappa_g for groups 1..G-1.
"""
from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import least_squares

from lora_playground import fsl_fit as F

HUBER = 1e-3

# Index, in each law's 7-vector, of the coefficient whose log absorbs -expo*log kappa, of the exponent,
# and (FSL only) of the offset whose log absorbs -log kappa.
_LAW = {"fsl": dict(coef=1, expo=3, offset=2), "mpl": dict(coef=1, expo=2, offset=None)}
_LAW["fsl_sign"] = _LAW["fsl"]


def split_theta(theta, G):
    """(shared 6, L_inf per group, log kappa per group); for fsl_drag theta[-1] = log S_m is ignored here."""
    shared = np.asarray(theta[:6])
    L = np.asarray(theta[6:6 + G])
    lk = np.r_[0.0, theta[6 + G:6 + 2 * G - 1]]
    return shared, L, lk


def group_params(theta, G, law):
    """[p_g] (7-vectors in the law's packing) and [M_g = d p_g / d theta] for every group."""
    shared, L, lk = split_theta(theta, G)
    spec = _LAW[law]
    n = len(theta)
    out = []
    for g in range(G):
        p = np.r_[L[g], shared]  # the law's vector, L_inf first; shared fills slots 1..6
        M = np.zeros((7, n))
        M[0, 6 + g] = 1.0
        for i in range(1, 7):
            M[i, i - 1] = 1.0
        e = p[spec["expo"]]
        p[spec["coef"]] -= e * lk[g]
        M[spec["coef"], spec["expo"] - 1] += -lk[g]
        if spec["offset"] is not None:
            p[spec["offset"]] -= lk[g]
        if g > 0:
            M[spec["coef"], 6 + G + g - 1] = -e
            if spec["offset"] is not None:
                M[spec["offset"], 6 + G + g - 1] = -1.0
        out.append((p, M))
    return out


SIGN_WINDOW = 500  # steps before each eval whose noise is summed per step in the SignSGD FSL ("fsl_sign")


def sign_fsl_geometry(r, eval_steps, window=SIGN_WINDOW):
    """Noise-sum geometry of the SignSGD FSL (Li et al. 2026, arXiv:2611.16560, eq. 80 = discrete eq. 79),
    1-indexed steps, t_k = sum_{j<=k} r_j:
        L_k = L_inf + C1 (B1 + t_k)^(-a1) + C2 sum_{j<=k} (B2 + t_k - t_j)^(-a2) r_j^2
    i.e. the right-endpoint convention (the step just taken has lag 0). The last `window`..`window`+BLOCK-1 steps
    before each eval are summed per step; earlier steps in fsl_fit.BLOCK-step blocks at the block-midpoint lag
    (fsl_fit's convention), whose relative error is O((BLOCK r / (B2 + lag))^2) and so small once the lag exceeds
    `window` steps. window=None sums every step exactly. Returns (tk, w, lag, counts) with w, lag flattened over
    (eval, term) in eval order and counts the number of terms per eval."""
    r = np.asarray(r, float)
    t = np.cumsum(r)
    r2 = r ** 2
    blk = F.BLOCK
    nb_all = len(r) // blk
    rb2 = (r2[: nb_all * blk]).reshape(nb_all, blk).sum(1)
    tmid = t[(np.arange(nb_all) + 1) * blk - blk // 2 - 1]
    ks = np.asarray(eval_steps, int)
    w, lag, counts = [], [], []
    for k in ks:
        nb = 0 if window is None else max(k - window, 0) // blk  # full blocks summed at their midpoint
        e = nb * blk  # steps e+1..k summed exactly
        w.append(rb2[:nb]); lag.append(t[k - 1] - tmid[:nb])
        w.append(r2[e:k]); lag.append(t[k - 1] - t[e:k])
        counts.append(nb + k - e)
    return t[ks - 1], np.concatenate(w), np.concatenate(lag), np.array(counts)


def _stack_sign(parts):
    tk, w, lag, counts = (np.concatenate(x) for x in zip(*parts))
    rows = np.flatnonzero(counts)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])[rows]
    return tk, w, lag, rows, starts


def predict_sign(p7, rate_arr, steps, window=SIGN_WINDOW):
    """SignSGD-FSL loss at `steps` for one run under the 7-vector p7 (fsl_fit packing)."""
    return F._pred_and_jac(p7, _stack_sign([sign_fsl_geometry(rate_arr, steps, window)]))[0]


class _FSLSignGroup:
    """One group's SignSGD-FSL residuals/Jacobian (log loss): fsl_fit's forward pass on sign_fsl_geometry."""

    def __init__(self, runs, rate, min_step, window=SIGN_WINDOW):
        parts, ys = [], []
        for run in runs:
            ks = np.array(sorted(s for s in run["eval"] if s >= min_step))
            parts.append(sign_fsl_geometry(run[rate], ks, window))
            ys.append(np.log(np.array([run["eval"][k] for k in ks])))
        self.stacked, self.y = _stack_sign(parts), np.concatenate(ys)

    def value_jac(self, p):
        pred, J = F._pred_and_jac(p, self.stacked)
        pc = np.clip(pred, 1e-6, None)
        sc = np.where(pred < 1e-6, 0.0, 1.0 / pc)
        return np.log(pc) - self.y, J * sc[:, None]


class _FSLGroup:
    """One group's FSL residuals/Jacobian (log loss) via fsl_fit's cached forward pass."""

    def __init__(self, runs, rate, min_step):
        geoms, ys = [], []
        for run in runs:
            ks = np.array(sorted(s for s in run["eval"] if s >= min_step))
            geoms.append(F._geometry(run[rate], ks))
            ys.append(np.log(np.array([run["eval"][k] for k in ks])))
        self.rj = F._ResidJac(geoms, np.concatenate(ys), log=True)

    def value_jac(self, p):
        return self.rj.resid(p), self.rj.jac(p)


# Extra (shared) parameters each FSL extension appends to theta, in this order.
EXTRAS = {"fsl": (), "mpl": (), "fsl_sign": (), "fsl_drag": ("log_sm",), "fsl_pow": ("p",), "fsl_drag_pow": ("log_sm", "p"),
          "m5a": ("log_sm", "p", "f"), "m5b": ("log_sm", "p", "f", "log_s0"),
          "m6a": ("log_sm", "p", "log_slo", "a"), "m6b": ("log_sm", "p", "log_sc", "a1")}
_EXT_ALL = ("log_sm", "p", "f", "log_s0")
_CLOCK = ("log_slo", "a", "log_sc", "a1")  # extras that reshape the progress-clock speed v(S)


class _FSLExtGroup:
    """One group's residuals/Jacobian for the FSL extensions, on fsl_fit's forward pass (_pred_and_jac):

    drag (M2): the progress times tk become phi_k = P1_k - P2_k/(2 S_m), P1 = cumsum S, P2 = cumsum S^2
      (noise lags untouched); d pred/d phi = (d pred/d log B1)/B1, d phi/d log S_m = P2/(2 S_m).
    pow (M3p): the per-block noise weight sum_{j in block} S_j^2 becomes sum_j S_j^(1+p);
      d pred/d p = C2 sum_b (B2 + lag_b)^(-a2) sum_{j in b} S_j^(1+p) log S_j.
    Extras absent from `extras` are held at the FSL values (S_m = inf, p = 1)."""

    def __init__(self, runs, rate, min_step, extras=("log_sm", "p")):
        self.extras = extras
        geoms, ys, P1, P2, Sb, bid, slag = [], [], [], [], [], [], []
        Sfull, e_end, e_start = [], [], []
        off, soff = 0, 0
        for run in runs:
            r = np.asarray(run[rate], float)
            ks = np.array(sorted(s for s in run["eval"] if s >= min_step))
            g = F._geometry(r, ks)
            geoms.append(g)
            ys.append(np.log(np.array([run["eval"][k] for k in ks])))
            P1.append(np.cumsum(r)[ks - 1]); P2.append(np.cumsum(r ** 2)[ks - 1])
            nb = len(r) // F.BLOCK
            Sb.append(r[: nb * F.BLOCK].reshape(nb, F.BLOCK))
            mask = g[2]
            bid.append(np.broadcast_to(np.arange(nb)[None, :], mask.shape)[mask] + off)
            mid = (np.arange(nb) + 1) * F.BLOCK - F.BLOCK // 2
            slag.append(np.where(mask, ks[:, None] - mid[None, :], 0.0)[mask])
            Sfull.append(r); e_end.append(soff + ks); e_start.append(np.full(len(ks), soff))
            off += nb; soff += len(r)
        self.stacked = list(F._stack_geoms(geoms))
        self.y, self.P1, self.P2 = np.concatenate(ys), np.concatenate(P1), np.concatenate(P2)
        Sb = np.concatenate(Sb)
        self.lSb = np.log(np.clip(Sb, 1e-30, None))
        self.bid = np.concatenate(bid)
        self.slag = np.concatenate(slag)
        self.S = np.concatenate(Sfull)
        self.lS = np.log(np.clip(self.S, 1e-30, None))
        self.e_end, self.e_start = np.concatenate(e_end), np.concatenate(e_start)

    def _phi(self, v):
        """sum of per-step v over steps 1..k of each eval's own run."""
        c = np.r_[0.0, np.cumsum(v)]
        return c[self.e_end] - c[self.e_start]

    def clock(self, kw):
        """phi_k = sum_{j<=k} v(S_j) and {extra: d phi / d extra} for the clock laws.
        m6a: v = S (S/(S+S_lo))^a (1 - S/(2 S_m))  (a = 0 recovers M2: reduced efficiency at small S for a > 0).
        m6b: v = S (1 - S/(2 S_m)) for S >= S_c, and v(S_c) (S/S_c)^a1 below (continuous at S_c; a1 = 1 is
             M2 with the drag factor frozen at its S_c value below S_c)."""
        S, lS = self.S, self.lS
        sm = np.exp(kw["log_sm"])
        d = 1 - S / (2 * sm)
        out = {}
        if kw.get("log_slo") is not None:
            L, a = np.exp(kw["log_slo"]), kw["a"]
            lh = lS - np.log(S + L)
            v = S * np.exp(a * lh) * d
            out["log_sm"] = self._phi(S * np.exp(a * lh) * S / (2 * sm))
            out["log_slo"] = self._phi(v * (-a * L / (S + L)))
            out["a"] = self._phi(v * lh)
        else:
            sc, a1 = np.exp(kw["log_sc"]), kw["a1"]
            dc = 1 - sc / (2 * sm)
            lo = S < sc
            vlo = sc * dc * np.exp(a1 * (lS - np.log(sc)))
            v = np.where(lo, vlo, S * d)
            out["log_sm"] = self._phi(np.where(lo, vlo * (sc / (2 * sm)) / dc, S * S / (2 * sm)))
            out["log_sc"] = self._phi(np.where(lo, vlo * ((1 - sc / sm) / dc - a1), 0.0))
            out["a1"] = self._phi(np.where(lo, vlo * (lS - np.log(sc)), 0.0))
        return self._phi(v), out

    def _forward_clock(self, p7, kw):
        st = list(self.stacked)
        st[0], dphi = self.clock(kw)
        pw = kw["p"]
        Wb = np.exp((1 + pw) * self.lSb)
        st[1] = Wb.sum(1)[self.bid]
        pred, J = F._pred_and_jac(p7, tuple(st))
        dpred_dphi = J[:, 2] / np.exp(p7[2])
        cols = []
        for x in self.extras:
            if x == "p":
                _, _, lag, rows, starts = st
                dW = (Wb * self.lSb).sum(1)[self.bid] * np.exp(-p7[6] * np.log(np.exp(p7[5]) + lag))
                col = np.zeros(len(pred)); col[rows] = np.add.reduceat(dW, starts)
                cols.append(np.exp(p7[4]) * col)
            else:
                cols.append(dpred_dphi * dphi[x])
        return pred, J, np.stack(cols, 1)

    def forward(self, p7, log_sm=None, pw=None, f=None, log_s0=None):
        st = list(self.stacked)
        if log_sm is not None:
            sm = np.exp(log_sm)
            st[0] = self.P1 - self.P2 / (2 * sm)
        Wb = np.exp((1 + (1.0 if pw is None else pw)) * self.lSb)
        if pw is not None:
            st[1] = Wb.sum(1)[self.bid]
        if f is not None:
            return self._forward_m5(p7, st, Wb, log_sm, pw, f, log_s0)
        pred, J = F._pred_and_jac(p7, tuple(st))
        cols = []
        if log_sm is not None:
            cols.append(J[:, 2] / np.exp(p7[2]) * self.P2 / (2 * sm))
        if pw is not None:
            _, _, lag, rows, starts = st
            dW = (Wb * self.lSb).sum(1)[self.bid] * np.exp(-p7[6] * np.log(np.exp(p7[5]) + lag))
            col = np.zeros(len(pred))
            col[rows] = np.add.reduceat(dW, starts)
            cols.append(np.exp(p7[4]) * col)
        return pred, J, (np.stack(cols, 1) if cols else np.zeros((len(pred), 0)))

    def _forward_m5(self, p7, st, Wb, log_sm, pw, f, log_s0):
        """M5 noise: C2 sum_b w_b [(1 - f) X_b^(-a2) + f Y_b], X = B2 + intrinsic lag; Y = B2^(-a2)
        (m5a: the persistent part is never forgotten) or Y = (B2 + s0 * step lag)^(-a2) (m5b: forgotten on
        the step clock). Progress term and its Jacobian come from fsl_fit with the noise switched off."""
        q = np.array(p7, float); q[4] = -700.0
        pred1, J = F._pred_and_jac(q, tuple(st))
        tk, w, lag, rows, starts = st
        C2, B2, a2 = np.exp(p7[4]), np.exp(p7[5]), p7[6]
        n = len(pred1)

        def seg(x):
            out = np.zeros(n); out[rows] = np.add.reduceat(x, starts); return out
        lX = np.log(B2 + lag); A = np.exp(-a2 * lX)
        if log_s0 is None:
            lY = np.full_like(lag, np.log(B2))
        else:
            s0 = np.exp(log_s0); lY = np.log(B2 + s0 * self.slag)
        Y = np.exp(-a2 * lY)
        K = (1 - f) * A + f * Y
        N = C2 * seg(w * K)
        J[:, 4] = N
        J[:, 5] = C2 * B2 * seg(w * (-a2) * ((1 - f) * A / np.exp(lX) + f * Y / np.exp(lY)))
        J[:, 6] = C2 * seg(w * (-(1 - f) * lX * A - f * lY * Y))
        cols = []
        if log_sm is not None:
            cols.append(J[:, 2] / np.exp(p7[2]) * self.P2 / (2 * np.exp(log_sm)))
        if pw is not None:
            cols.append(C2 * seg((Wb * self.lSb).sum(1)[self.bid] * K))
        cols.append(C2 * seg(w * (Y - A)))
        if log_s0 is not None:
            cols.append(C2 * seg(w * f * (-a2) * Y / np.exp(lY) * s0 * self.slag))
        return pred1 + N, J, np.stack(cols, 1)

    def value_jac(self, p7, ext):
        kw = dict.fromkeys(_EXT_ALL + _CLOCK)
        kw.update(zip(self.extras, ext))
        if any(kw[c] is not None for c in _CLOCK):
            pred, J, Je = self._forward_clock(p7, kw)
        else:
            pred, J, Je = self.forward(p7, kw["log_sm"], kw["p"], kw["f"], kw["log_s0"])
        pc = np.clip(pred, 1e-6, None)
        sc = np.where(pred < 1e-6, 0.0, 1.0 / pc)
        return np.log(pc) - self.y, J * sc[:, None], Je * sc[:, None]


def predict_ext(p7, rate_arr, steps, log_sm=None, pw=None, f=None, log_s0=None):
    g = _FSLExtGroup([{"S": rate_arr, "eval": {int(k): 1.0 for k in steps}}], "S", 0)
    return g.forward(p7, log_sm, pw, f, log_s0)[0]


def predict_drag(p, log_sm, rate_arr, steps):
    return predict_ext(p, rate_arr, steps, log_sm=log_sm)


class _MPLGroup:
    """One group's MPL residuals/Jacobian (log loss) via autolr.fsl's design matrices."""

    def __init__(self, runs, rate, min_step, bin_width=50):
        from autolr import fsl as AF
        self.designs = []
        for i, run in enumerate(runs):
            ks = np.array(sorted(s for s in run["eval"] if s >= 1))
            c = AF.Curve(name=str(i), eta=run[rate], step=ks, loss=np.array([run["eval"][k] for k in ks]),
                         bin_width=bin_width)
            idx = AF._fit_points(c, 10_000, min_step)
            self.designs.append(AF._Design(c, idx, bin_width))

    def value_jac(self, p):
        rs, Js = zip(*(d.value_jac_mpl(p, True) for d in self.designs))
        return np.concatenate(rs), np.vstack(Js)


def extra_layout(law, G, group_extras=()):
    """Positions of the law's extra parameters inside the extras block of theta (which follows the 6 shared
    + G L_inf + (G-1) log kappa entries): an (n_extras, G) int array whose row i gives, per group, the offset
    of extra i. Extras named in `group_extras` get one entry per group; the rest are shared (one entry)."""
    idx, k = [], 0
    for x in EXTRAS[law]:
        if x in group_extras:
            idx.append(np.arange(k, k + G)); k += G
        else:
            idx.append(np.full(G, k)); k += 1
    return np.array(idx, int).reshape(len(EXTRAS[law]), G), k


def expand_theta(theta, law, G, group_extras=()):
    """A theta with every extra shared -> the layout with `group_extras` per group (each group starts from the
    shared value)."""
    nx = len(EXTRAS[law]); ncore = len(theta) - nx
    idx, k = extra_layout(law, G, group_extras)
    ext = np.empty(k)
    for i in range(nx):
        ext[idx[i]] = theta[ncore + i]
    return np.r_[theta[:ncore], ext]


class JointProblem:
    def __init__(self, groups, law="fsl", rate="S", min_step=500, group_extras=()):
        """groups: list of run lists (each run: dict with `rate` per-step array and eval {step: loss}).
        group_extras: names of the law's extras fitted per group instead of shared (see extra_layout)."""
        self.law, self.G, self.nx = law, len(groups), len(EXTRAS[law])
        self.idx, self.n_ext = extra_layout(law, self.G, group_extras)
        if self.nx:
            self.parts = [_FSLExtGroup(rs, rate, min_step, EXTRAS[law]) for rs in groups]
        else:
            cls = {"fsl": _FSLGroup, "mpl": _MPLGroup, "fsl_sign": _FSLSignGroup}[law]
            self.parts = [cls(rs, rate, min_step) for rs in groups]

    def value_jac(self, theta):
        rs, Js = [], []
        if self.nx:
            ncore = len(theta) - self.n_ext
            core, ext = theta[:ncore], theta[ncore:]
            for g, (part, (p, M)) in enumerate(zip(self.parts, group_params(core, self.G, "fsl"))):
                r, J, Je = part.value_jac(p, ext[self.idx[:, g]])
                Jf = np.zeros((len(r), len(theta)))
                Jf[:, :ncore] = J @ M
                for i in range(self.nx):
                    Jf[:, ncore + self.idx[i, g]] += Je[:, i]
                rs.append(r); Js.append(Jf)
            return np.concatenate(rs), np.vstack(Js)
        for part, (p, M) in zip(self.parts, group_params(theta, self.G, self.law)):
            r, J = part.value_jac(p)
            rs.append(r); Js.append(J @ M)
        return np.concatenate(rs), np.vstack(Js)

    def resid(self, theta):
        return self.value_jac(theta)[0]

    def jac(self, theta):
        return self.value_jac(theta)[1]


_STATE = None


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass


def _one(x0):
    prob, lo, hi, nfev = _STATE
    try:
        with np.errstate(all="ignore"):
            res = least_squares(prob.resid, x0, jac=prob.jac, bounds=(lo, hi), loss="huber", f_scale=HUBER,
                                method="trf", x_scale="jac", max_nfev=nfev)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return None
    return (res.x, float(res.cost)) if np.all(np.isfinite(res.x)) and np.isfinite(res.cost) else None


P_BOUNDS = (0.3, 3.0)


def _boxes(law, groups, rate, G, log_sm_floor=None, group_extras=()):
    """Start box and bounds for theta. Rate scale and loss range set the coefficient ranges."""
    scale = np.median([np.mean(r[rate]) for rs in groups for r in rs])
    T = np.median([np.sum(r[rate]) for rs in groups for r in rs])
    ymin = min(min(r["eval"].values()) for rs in groups for r in rs)
    ls = np.log(scale)
    if law != "mpl":  # shared: logC1, logB1, a1, logC2, logB2, a2 (fsl_fit.fit_multistart's box)
        slo = np.array([-8, ls - 2, 0.01, -6 - ls, ls - 2, 0.1]); shi = np.array([2, ls + 12, 3.0, 6 - ls, ls + 12, 4.0])
        blo = np.array([-30, -30, 0.0, -40, -30, 0.0]); bhi = np.array([30, 40, 5.0, 40, 40, 8.0])
    else:  # shared: logA, alpha, logB, logC, log beta, gamma (autolr.fsl.fit's box)
        slo = np.array([-6, 0.05, np.log(0.02 / scale), np.log(0.3 / T) - 6, np.log(0.2), -0.5])
        shi = np.array([2, 1.5, np.log(2.0 / scale), np.log(300.0 / T) + 6, np.log(2.0), 1.5])
        blo = np.array([-20, 0.01, -30, -40, np.log(1e-3), -1.0]); bhi = np.array([30, 3.0, 30, 40, np.log(30.0), 2.0])
    lo = np.r_[slo, np.full(G, 0.0), np.full(G - 1, -2.0)]
    hi = np.r_[shi, np.full(G, ymin - 1e-3), np.full(G - 1, 2.0)]
    bl = np.r_[blo, np.full(G, 0.0), np.full(G - 1, -10.0)]
    bh = np.r_[bhi, np.full(G, ymin), np.full(G - 1, 10.0)]
    for x in EXTRAS[law]:
        if x == "log_sm":  # default floor log(max S / 2) keeps v(S) >= 0 on every observed rate
            smin = np.log(max(np.max(r[rate]) for rs in groups for r in rs) / 2)
            floor = smin if log_sm_floor is None else log_sm_floor
            lo, hi = np.r_[lo, smin], np.r_[hi, smin + np.log(40.0)]
            bl, bh = np.r_[bl, floor], np.r_[bh, smin + 12.0]
        elif x == "p":
            lo, hi = np.r_[lo, 0.5], np.r_[hi, 2.0]
            bl, bh = np.r_[bl, P_BOUNDS[0]], np.r_[bh, P_BOUNDS[1]]
        elif x == "f":  # persistent fraction of the injected noise
            lo, hi = np.r_[lo, 0.0], np.r_[hi, 0.8]
            bl, bh = np.r_[bl, 0.0], np.r_[bh, 1.0]
        elif x == "log_slo":
            lo, hi = np.r_[lo, np.log(1e-3)], np.r_[hi, np.log(0.1)]
            bl, bh = np.r_[bl, np.log(1e-6)], np.r_[bh, np.log(10.0)]
        elif x == "a":
            lo, hi = np.r_[lo, 0.0], np.r_[hi, 1.5]
            bl, bh = np.r_[bl, 0.0], np.r_[bh, 4.0]
        elif x == "log_sc":
            lo, hi = np.r_[lo, np.log(3e-3)], np.r_[hi, np.log(0.1)]
            bl, bh = np.r_[bl, np.log(1e-4)], np.r_[bh, np.log(0.3)]
        elif x == "a1":
            lo, hi = np.r_[lo, 0.5], np.r_[hi, 2.5]
            bl, bh = np.r_[bl, 0.1], np.r_[bh, 5.0]
        else:  # log s0: intrinsic time per step of the step clock, around the median rate
            lo, hi = np.r_[lo, ls - 2], np.r_[hi, ls + 2]
            bl, bh = np.r_[bl, ls - 15], np.r_[bh, ls + 15]
    if group_extras:
        nx = len(EXTRAS[law]); ncore = len(lo) - nx
        lo, hi, bl, bh = (np.r_[v[:ncore], expand_theta(v, law, G, group_extras)[ncore:]] for v in (lo, hi, bl, bh))
    return lo, hi, bl, bh


def _mpl_starts_s_units(groups, rate, G, rng, n):
    """MPL starts in rate units (rates ~0.02-0.4): per draw, alpha, gamma, beta first, then
    A from the loss gap at the first fit point, B (loss bonus per unit of S dropped) in 0.01..2,
    and C so that C r_med^(-gamma) T_max spans 0.1..1000 (autolr.fsl.fit's k grid, widened)."""
    rs = [r for g in groups for r in g]
    Tmin = np.median([np.cumsum(r[rate])[499] for r in rs])
    Tmax = max(np.sum(r[rate]) for r in rs)
    rmed = np.median([np.median(r[rate]) for r in rs])
    ymin = [min(min(r["eval"].values()) for r in g) for g in groups]
    ymax = max(max(v for k, v in r["eval"].items() if k >= 500) for r in rs)
    out = []
    for _ in range(n):
        al, g_, lbe = rng.uniform(0.05, 1.5), rng.uniform(-0.5, 1.5), rng.uniform(np.log(0.2), np.log(3.0))
        L = [y - rng.uniform(0.01, 0.3) * y for y in ymin]
        lA = np.log(max(ymax - min(L), 1e-3) * Tmin ** al) + rng.uniform(-1, 1)
        lB = rng.uniform(np.log(0.01), np.log(2.0))  # loss bonus per unit of S dropped
        lC = np.log(10 ** rng.uniform(-1, 3) / Tmax) + g_ * np.log(rmed)
        out.append(np.r_[lA, al, lB, lC, lbe, g_, L, rng.uniform(-2, 2, G - 1)])
    return out


def fit_joint(groups, law="fsl", rate="S", min_step=500, n_starts=64, seed=0, n_jobs=1, max_nfev=400,
              log_sm_floor=None, mpl_starts="box", starts=None, group_extras=()):
    """Multistart joint fit. Returns (theta_best, cost_best, problem, bounds). G = 1 is the plain per-group
    fit (theta = 6 shared + L_inf). log_sm_floor (drag laws) overrides the default lower bound on log S_m,
    log(max rate / 2), below which v(S) < 0 on the largest observed rates. mpl_starts="s_units" draws MPL
    starts with _mpl_starts_s_units instead of the uniform box. `starts`: explicit start vectors (e.g. a warm
    start from a nested law at its identity values), tried in addition to the n_starts random ones; given in the
    group_extras layout (build with expand_theta). group_extras: extras fitted per group (extra_layout). For "fsl_pow"/"fsl_drag_pow" each start's
    log C2 is shifted by -(p - 1) log(median rate) so the noise term starts at a comparable size."""
    global _STATE
    G = len(groups)
    prob = JointProblem(groups, law, rate, min_step, group_extras)
    lo, hi, bl, bh = _boxes(law, groups, rate, G, log_sm_floor, group_extras)
    rng = np.random.default_rng(seed)
    if law == "mpl" and mpl_starts == "s_units":
        x0s = _mpl_starts_s_units(groups, rate, G, rng, n_starts)
    else:
        x0s = [lo + rng.random(len(lo)) * (hi - lo) for _ in range(n_starts)]
        if "p" in EXTRAS[law]:
            ls = np.log(np.median([np.median(r[rate]) for g in groups for r in g]))
            idx, n_ext = extra_layout(law, G, group_extras)
            ip = len(lo) - n_ext + idx[EXTRAS[law].index("p"), 0]
            for x in x0s:
                x[3] -= (x[ip] - 1) * ls
    x0s = [np.clip(x, bl + 1e-9, bh - 1e-9) for x in list(starts or []) + list(x0s)]
    _STATE = (prob, bl, bh, max_nfev)
    try:
        if n_jobs == 1:
            outs = [_one(x) for x in x0s]
        else:
            ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(n_jobs, mp_context=ctx, initializer=_init) as ex:
                outs = list(ex.map(_one, x0s, chunksize=1))
    finally:
        _STATE = None
    outs = [o for o in outs if o is not None]
    best = min(outs, key=lambda o: o[1])
    return best[0], best[1], prob, (bl, bh)


def predict_group(theta, G, g, law, rate_arr, steps, group_extras=()):
    """Loss at `steps` for one run (per-step rate array `rate_arr`) under group g's parameters."""
    steps = np.asarray(steps)
    nx = len(EXTRAS[law])
    if nx and group_extras:
        idx, n_ext = extra_layout(law, G, group_extras)
        theta = np.r_[theta[:len(theta) - n_ext], theta[len(theta) - n_ext:][idx[:, g]]]
    if nx and any(x in _CLOCK for x in EXTRAS[law]):
        p, _ = group_params(theta[:-nx], G, "fsl")[g]
        grp = _FSLExtGroup([{"S": rate_arr, "eval": {int(k): 1.0 for k in steps}}], "S", 0, EXTRAS[law])
        return grp._forward_clock(p, {**dict.fromkeys(_EXT_ALL + _CLOCK), **dict(zip(EXTRAS[law], theta[-nx:]))})[0]
    if nx:
        p, _ = group_params(theta[:-nx], G, "fsl")[g]
        kw = dict(zip(EXTRAS[law], theta[-nx:]))
        return predict_ext(p, rate_arr, steps, log_sm=kw.get("log_sm"), pw=kw.get("p"), f=kw.get("f"),
                           log_s0=kw.get("log_s0"))
    p, _ = group_params(theta, G, law)[g]
    if law == "fsl":
        return F.predict(p, rate_arr, steps)
    if law == "fsl_sign":
        return predict_sign(p, rate_arr, steps)
    from autolr import fsl as AF
    c = AF.Curve(name="x", eta=rate_arr, step=steps, loss=np.ones(len(steps)), bin_width=1)
    return AF.predict(AF.unpack(p, "mpl"), c)


# ---------------------------------------------------------------- residual correction: shared delta + shape g
S_STAR = 0.036  # shared optimum step size (docs/notes/sstar_rank_invariance.md)
SHAPE_FEATURES = ("drop", "drop_x_N", "decay20", "decay50", "frac_decay", "tau_decay", "tau_lost")


def shape_covariates(S, S_m, s_star=S_STAR):
    """Run-level covariates of a per-step rate S (steps 1..N). peak = max S; t90 = last step with
    S >= 0.9 peak; drop = peak - S(N); drop_x_N = drop * N; decay{20,50} = (S(t0) - S(N)) / (N - t0) with t0
    the start of the last 20/50% of the run; frac_decay = (N - t90)/N; tau_decay = sum_{t > t90} S(t);
    tau_lost = sum_t (peak - S(t)) (intrinsic time given up relative to holding the peak);
    decay_pow = S(t90)(N - t90)/tau_decay - 1 (the exponent q of a decay S(t90)((N-t)/(N-t90))^q, 0 without decay);
    excess2_Sm = sum max(S - S_m, 0)^2; n_above_X / tau_above_X = fraction of steps / sum of S with S > X."""
    S = np.asarray(S, float)
    N = len(S)
    pk = float(S.max())
    t90 = int(np.flatnonzero(S >= 0.9 * pk)[-1]) + 1
    c = dict(peak=pk, drop=pk - float(S[-1]), frac_decay=(N - t90) / N, tau_decay=float(S[t90:].sum()),
             excess2_Sm=float(np.sum(np.clip(S - S_m, 0, None) ** 2)),
             N=float(N), tau_total=float(S.sum()), drop_x_N=(pk - float(S[-1])) * N,
             tau_lost=float(np.sum(pk - S)),
             decay_pow=(float(S[t90 - 1]) * (N - t90) / max(float(S[t90:].sum()), 1e-30) - 1) if t90 < N else 0.0)
    for name, thr in (("Sm", S_m), ("Sstar", s_star)):
        m = S > thr
        c[f"n_above_{name}"] = float(m.mean())
        c[f"tau_above_{name}"] = float(S[m].sum())
    for f in (20, 50):
        t0 = int(N * (1 - f / 100))
        c[f"decay{f}"] = float((S[t0 - 1] - S[-1]) / (N - t0))
    return c


def delta_design(log_T, log_peak, log_r, order=1):
    """Shared-part design for delta(log T, log peak S, log rank): intercept and the monomials of total
    degree <= order (order 1: [1, lT, lp, lr]; order 2 adds lT^2, lp^2, lr^2, lT lp, lT lr, lp lr)."""
    z = np.column_stack([log_T, log_peak, log_r])
    cols = [np.ones(len(z))] + [z[:, i] for i in range(3)]
    if order >= 2:
        cols += [z[:, i] * z[:, j] for i in range(3) for j in range(i, 3)]
    return np.column_stack(cols)


class LinearCorrection:
    """e ~ D beta + G gamma by least squares (all columns jointly). Columns of D or G that are constant on
    the training rows (other than D's intercept) are dropped, since their coefficient is unidentified; G is
    standardized with training mean/std. `dropped` names the removed D columns by index."""

    def fit(self, D, G, y):
        D, G = np.asarray(D, float), np.asarray(G, float).reshape(len(y), -1)
        var = D.std(0) > 1e-12
        var[0] = True
        self.keep_d = var
        self.dropped = [i for i, k in enumerate(var) if not k]
        self.mu, self.sd = G.mean(0), G.std(0)
        self.keep_g = self.sd > 1e-12
        X = np.hstack([D[:, var], ((G - self.mu) / np.where(self.keep_g, self.sd, 1))[:, self.keep_g]])
        self.coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        self.nd = int(var.sum())
        return self

    def parts(self, D, G):
        D, G = np.asarray(D, float), np.asarray(G, float).reshape(len(D), -1)
        Gs = ((G - self.mu) / np.where(self.keep_g, self.sd, 1))[:, self.keep_g]
        return D[:, self.keep_d] @ self.coef[:self.nd], Gs @ self.coef[self.nd:]

    def predict(self, D, G):
        d, g = self.parts(D, G)
        return d + g
