"""Is the early hold of "hold hT then (1-u)^2" a compensation for the B = 0 start (early factor imbalance) or a
schedule-shape effect? CE toy, sweep-G setting, dimuon_mfro, production arithmetic (ce_mgd mode "prod"), Blackwell
only (data fingerprint = lora_teacher_ce_zo.REF_FP). B128 T1125 lr* 0.55; B16 T9000 lr* 0.18 (tuned linear peaks).

Treatments (factor gauge; the step-0 model function is that of the standard init in every treatment):
  T0    standard LoRA init: A Kaiming-uniform (bound 1/sqrt(d_in)), B = 0.
  T1    T0, then after step 10 one exact MATRIX rebalance (lora_playground.utils.balance_lora_pair): B'A' = BA,
        B'^T B' = A'A'^T; momenta transported (m_A' = R^-T m_A, m_B' = m_B R^T, the factor-gradient transform).
  T1s   T0, then after step 10 one SCALAR rebalance: A <- cA, B <- B / c, c = sqrt(||B||_F / ||A||_F) (so
        ||A||_F = ||B||_F; Grams not matched); momenta transported (m_A / c, c m_B).
  T1p / T1sp  T1 / T1s repeated after step 10 and after every 100th step (B16 batch only; memory, see below).
  T2    matrix-balanced init: A = the T0 A; B = Q diag(S) U^T with A = U diag(S) V^T and Q a random d_out x r
        orthonormal frame, so B^T B = A A^T (||B||_F = ||A||_F); base weight W0' = W0 - s B A per cell.
  T2s   scalar-balanced init: A = the T0 A; B iid Gaussian rescaled to ||B||_F = ||A||_F (Grams not matched);
        W0' = W0 - s B A per cell.
Schedules (ce_mgd c1 arm, one keypoint per step, ln c_t = ln(lr_target(t) / lr_lin(t)); peak = mult x lr*):
  lin   linear decay at lr* (c = 1; the base). hsq h: hold eta_p for t < hT, then eta_p (1 - u)^2, u = (t-hT)/((1-h)T).
  T0, T1, T2: lin + hsq h in {1/4, 1/8, 0} x mult in MULTS. Other treatments: lin + hsq h in {1/4, 0} x MULTS.

Batching: one batch per B holding every (treatment, schedule) x seeds FIT 100-102 + UNSEEN 200-202, T0-lin included;
all comparisons paired per seed inside that batch.

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_hold_balance.py premise <B>
    ... sanity <B> <T_short>
    ... run <B>
    ... summary > results/lora_teacher_ce/hold_balance_summary.txt
"""
import json
import math
import os
import sys
import time

import torch

import ce_mgd as mg
from lora_teacher_ce_gamma_cos import target_lr, cos_lnc
from lora_teacher_ce_zo import REF_FP, paired
from lora_playground.utils import balance_lora_pair

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results",
                   "lora_teacher_ce")
OUT = os.environ.get("HB_DEV") or os.path.join(RES, "hold_balance")   # HB_DEV=<dir>: dev check off-Blackwell
MODE = "prod"
LR_STAR = {128: 0.55, 16: 0.18}
T_FULL = {128: 1125, 16: 9000}
FIT, UNSEEN = (100, 101, 102), (200, 201, 202)
SEEDS = FIT + UNSEEN
MULTS = (0.85, 1.0, 1.15, 1.3, 1.5)
REBAL_STEP, PERIOD = 10, 100
TRACE_FRACS = (0.0, 0.01, 0.05, 0.25, 1.0)
FULL_T, RED_T = ("T0", "T1", "T2"), ("T1s", "T2s")
PERIODIC_T = ("T1p", "T1sp")                       # B16 only: 552 cells at B128 would need ~93 GB (102 cells: 17.3 GB)
FP = None


RED_LIN, RED_NOHOLD = (0.85, 1.0, 1.15), (1.3, 1.5, 1.75)
RED_TREATS = ("T0", "T1", "T1s", "T2", "T2s")
SCALE_C, PISSA_C = (0.01, 0.03, 0.1, 0.3, 1.0), (0.1, 0.3, 1.0)
SCALE_TREATS = ("T0",) + tuple(f"T2c{c:g}" for c in SCALE_C) + tuple(f"PIc{c:g}" for c in PISSA_C)


def layout(B, premise=False, kind="main"):
    """[(name, treatment, sched)], sched None (linear at lr*) or ('hsq', mult, h). T0-lin first.
    kind='reduced': treatments RED_TREATS (+ PERIODIC_T at B16) x {linear at RED_LIN x lr* (x1.00 = None, others
    ('hlin', mult, 0) = mult x linear), no-hold (1-t/T)^2 at RED_NOHOLD x lr*}."""
    if kind in ("reduced", "scale"):
        out = []
        treats = SCALE_TREATS if kind == "scale" else RED_TREATS + (PERIODIC_T if B == 16 else ())
        for t in treats:
            for m in RED_LIN:
                out.append((f"{t}_lin", t, None) if m == 1.0 else (f"{t}_lin{m:.2f}", t, ("hlin", m, 0.0)))
            for m in RED_NOHOLD:
                out.append((f"{t}_hsq{m:.2f}_h0", t, ("hsq", m, 0.0)))
        return out

    def scheds(hs):
        return [None] + [("hsq", m, h) for h in hs for m in MULTS]
    treats = [("T0", (0.25, 0.125, 0.0))] if premise else \
        [(t, (0.25, 0.125, 0.0)) for t in FULL_T] + [(t, (0.25, 0.0)) for t in RED_T] + \
        ([(t, (0.25, 0.0)) for t in PERIODIC_T] if B == 16 else [])
    out = []
    for t, hs in treats:
        for s in scheds(hs):
            nm = f"{t}_lin" if s is None else f"{t}_hsq{s[1]:.2f}_h{s[2]:g}"
            out.append((nm, t, s))
    return out


def setup():
    global FP
    torch.backends.cuda.matmul.allow_tf32 = False
    name = torch.cuda.get_device_name(0)
    if "RTX PRO 6000 Blackwell" not in name and not os.environ.get("HB_DEV"):
        raise SystemExit(f"refusing to run on {name}: CE-toy data depend on the GPU model; Blackwell only")
    from ce_rng_device_check import fingerprint
    FP = fingerprint()
    if FP != REF_FP and not os.environ.get("HB_DEV"):
        raise SystemExit(f"data fingerprint {FP!r} != reference {REF_FP!r}")
    os.makedirs(OUT, exist_ok=True)


def log(path, rec):
    rec = dict(rec, gpu=torch.cuda.get_device_name(0), fingerprint=FP, t=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec)[:600], flush=True)


class HBToy(mg.Toy):
    """ce_mgd.Toy with a per-cell base weight (for the shifted-base inits); kl() reads the per-cell base."""

    def kl(self, st):
        A1, A2, B1, B2 = st[:4]
        x, p = self.pb["x_eval"], self.pb["p_eval"]
        ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1).mean()
        out = []
        for j in range(self.C):
            h = x @ (self.W1[j] + self.scale * B1[j] @ A1[j]).T
            lp = torch.log_softmax(h @ (self.W2[j] + self.scale * B2[j] @ A2[j]).T + self.pb["b"][None, :], -1)
            out.append(-(p * lp).sum(-1).mean() - ent)
        return torch.stack(out)


def init_factors(tt, tr, seed, k, A_std):
    """(A0, B0) in float64 for pair k of a shifted-base init treatment, or None for B = 0 inits (T0, T1*).
    T2 / T2c<c>: B = Q diag(S) U^T for A_std = U diag(S) V^T (Q random orthonormal d_out x r), so B^T B = A A^T;
      both factors then multiplied by c (offset s B0 A0 scales as c^2). T2 == T2c1.
    T2s: B iid Gaussian with ||B||_F = ||A_std||_F, A = A_std.
    PIc<c> (PiSSA-style): base W0 = U S V^T, B0 = sqrt(c / s) U_r S_r^1/2, A0 = sqrt(c / s) S_r^1/2 V_r^T, so
      s B0 A0 = c x (top-r part of W0); same for every seed (W0 is shared)."""
    r = A_std.shape[0]
    if tr.startswith("PIc"):
        c = float(tr[3:])
        W0 = (tt.pb["W1"] if k == 0 else tt.pb["W2"]).double()
        U, S, Vh = torch.linalg.svd(W0, full_matrices=False)
        f = math.sqrt(c / tt.scale)
        sh = S[:r].sqrt()
        return f * sh[:, None] * Vh[:r], f * U[:, :r] * sh
    if not (tr in ("T2", "T2s") or tr.startswith("T2c")):
        return None
    d_out = tt.a_.d_h if k == 0 else tt.a_.V
    g = torch.Generator().manual_seed(40_000 + 2 * seed + k)
    Z = torch.randn(d_out, r, generator=g, dtype=torch.float64).to(A_std.device)
    if tr == "T2s":
        return A_std, Z * (A_std.norm() / Z.norm())
    c = float(tr[3:]) if tr.startswith("T2c") else 1.0
    U, S, Vh = torch.linalg.svd(A_std, full_matrices=False)
    Q, _ = torch.linalg.qr(Z)
    return c * A_std, c * ((Q * S) @ U.T)


def build(B, T, cells_layout, arm="c1"):
    names = [c[0] for c in cells_layout]
    seeds = [s for _ in names for s in SEEDS]
    a_ = mg.g_namespace(N=T_FULL[B] * B)
    tt = HBToy(seeds, B, LR_STAR[B], arm=arm, mode=MODE, a_=a_, T=T)
    tt.W1 = tt.W1.contiguous().clone()
    tt.W2 = tt.W2.contiguous().clone()
    treat = [c[1] for c in cells_layout for _ in SEEDS]
    for j, (tr, seed) in enumerate(zip(treat, seeds)):
        for k in range(2):
            f = init_factors(tt, tr, seed, k, tt.init[k][j].double())
            if f is None:
                continue
            A, Bm = f
            W = tt.W1 if k == 0 else tt.W2
            W[j] = (W[j].double() - tt.scale * Bm @ A).to(W.dtype)
            tt.init[k][j] = A.to(tt.init[k].dtype)
            tt.init[2 + k][j] = Bm.to(tt.init[2 + k].dtype)
    # schedules: full horizon lrs define the shape; T may be shorter (sanity), the shape is cut at T
    lin = tt.lrs
    sch = torch.stack([cos_lnc(c[2], lin) for c in cells_layout])
    meta = [sch.repeat_interleave(len(SEEDS), 0).to("cuda", tt.dt)]
    return tt, meta, names, treat


def rebalance(st, cells, kind):
    """In-place rebalance of both pairs of the given cells (momenta transported)."""
    if not cells:
        return []
    errs = []
    if kind == "matrix":
        for j in cells:
            for s in range(2):
                r = balance_lora_pair(st[s][j], st[2 + s][j], st[4 + s][j], st[6 + s][j])
                errs.append(r["rel_err_BA"] if r["balanced"] else float("nan"))
        return errs
    idx = torch.tensor(cells, device=st[0].device)
    for s in range(2):
        A, Bm = st[s][idx].double(), st[2 + s][idx].double()
        nA, nB = A.norm(dim=(-2, -1), keepdim=True), Bm.norm(dim=(-2, -1), keepdim=True)
        c = (nB / nA).sqrt()
        BA = Bm @ A
        A2, B2 = A * c, Bm / c
        errs += ((B2 @ A2 - BA).norm(dim=(-2, -1)) / BA.norm(dim=(-2, -1))).tolist()
        st[s][idx] = A2.to(st[s].dtype)
        st[2 + s][idx] = B2.to(st[2 + s].dtype)
        st[4 + s][idx] = (st[4 + s][idx].double() / c).to(st[4 + s].dtype)
        st[6 + s][idx] = (st[6 + s][idx].double() * c).to(st[6 + s].dtype)
    return errs


def imbalance(st):
    """Per cell, per pair: (scalar, gram, sqrt-gram) imbalance and ||A||_F, ||B||_F (float64)."""
    out = []
    for s in range(2):
        A, Bm = st[s].double(), st[2 + s].double()
        a2, b2 = (A * A).sum((-2, -1)), (Bm * Bm).sum((-2, -1))
        GA, GB = A @ A.mT, Bm.mT @ Bm
        gram = (GA - GB).norm(dim=(-2, -1)) / (GA.norm(dim=(-2, -1)) + GB.norm(dim=(-2, -1)))

        def msqrt(G):
            w, V = torch.linalg.eigh(G)
            return (V * w.clamp_min(0).sqrt()[..., None, :]) @ V.mT
        SA, SB = msqrt(GA), msqrt(GB)
        sq = (SA - SB).norm(dim=(-2, -1)) / (SA.norm(dim=(-2, -1)) + SB.norm(dim=(-2, -1)))
        out.append(dict(scalar=((a2 - b2) / (a2 + b2)).tolist(), gram=gram.tolist(), sqrtgram=sq.tolist(),
                        nA=a2.sqrt().tolist(), nB=b2.sqrt().tolist()))
    return out


@torch.no_grad()
def run_hb(tt, meta, treat, rec_steps):
    """Toy.run's loop (same ops) + the rebalance hooks + imbalance records after step t + 1 in rec_steps (0 = init)."""
    gens = tt.new_gens()
    st = [p.clone() for p in tt.init]
    one_m = [j for j, t in enumerate(treat) if t == "T1"]
    one_s = [j for j, t in enumerate(treat) if t == "T1s"]
    per_m = [j for j, t in enumerate(treat) if t == "T1p"]
    per_s = [j for j, t in enumerate(treat) if t == "T1sp"]
    trace, errs = {}, {}
    if 0 in rec_steps:
        trace[0] = imbalance(st)
    for t in range(tt.T):
        X, Y = tt.data(gens)
        st = tt.step(st, t, meta, X, Y, graph=False)
        n = t + 1
        if n == REBAL_STEP or (n % PERIOD == 0):
            mcells = (one_m if n == REBAL_STEP else []) + per_m
            scells = (one_s if n == REBAL_STEP else []) + per_s
            e = rebalance(st, mcells, "matrix") + rebalance(st, scells, "scalar")
            if e:
                errs[n] = max(e)
        if n in rec_steps:
            trace[n] = imbalance(st)
    return tt.kl(st), trace, errs


def rec_steps_for(T):
    return sorted({int(round(f * T)) for f in TRACE_FRACS} | {REBAL_STEP})


PREMISE2 = {0.25: (0.85, 1.0, 1.15), 0.125: (1.15, 1.3, 1.5), 0.0: (1.3, 1.5, 1.75, 2.0, 2.3)}


def cmd_premise(B, ext=""):
    """T0-only batch: does no-hold at its best peak lose to hold T/4 at its best peak by > 2 SE (grid to x1.5)?
    ext='ext': the follow-up T0-only batch extending the no-hold / h1/8 peak grid upward (PREMISE2) to bracket them."""
    B = int(B)
    T = T_FULL[B]
    lay = layout(B, premise=True)
    if ext == "ext":
        lay = [("T0_lin", "T0", None)] + [(f"T0_hsq{m:.2f}_h{h:g}", "T0", ("hsq", m, h))
                                          for h, ms in PREMISE2.items() for m in ms]
    tt, meta, names, treat = build(B, T, lay)
    t0 = time.time()
    kl, _, _ = run_hb(tt, meta, treat, ())
    kl = kl.view(len(names), len(SEEDS)).tolist()
    log(os.path.join(OUT, f"premise{ext}_B{B}.jsonl"), dict(B=B, T=T, configs=names, layout=lay, kl=dict(zip(names, kl)),
                                                      sec=time.time() - t0, cells=tt.C))


def cmd_sanity(B, T_short, kind="main"):
    """(i) T0-lin cells == an arm='base' ce_mgd.Toy in the same cell count, bit for bit, at T_short; (ii) step-0 KL of
    T2 / T2s equals T0's (float precision); (iii) imbalance and rebalance product error; (iv) peak memory."""
    B, T_short = int(B), int(T_short)
    lay = layout(B, kind=kind)
    tt, meta, names, treat = build(B, T_short, lay)
    kl0 = tt.kl(tt.init).view(len(names), -1)
    kl, trace, errs = run_hb(tt, meta, treat, [0, REBAL_STEP, T_short])
    kl = kl.view(len(names), -1)
    seeds = [s for _ in names for s in SEEDS]
    tb = mg.Toy(seeds, B, LR_STAR[B], arm="base", mode=MODE, a_=mg.g_namespace(N=T_FULL[B] * B), T=T_short)
    st_b, _, _ = tb.run([])
    klb = tb.kl(st_b).view(len(names), -1)
    i0 = names.index("T0_lin")
    res = dict(B=B, T=T_short, kind=kind, cells=tt.C, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
               T0lin_vs_base_maxdiff=(kl[i0] - klb[i0]).abs().max().item(),
               init_kl_T0=kl0[i0].tolist(),
               init_kl_maxdiff={tr: (kl0[names.index(f"{tr}_lin")] - kl0[i0]).abs().max().item()
                                for tr in sorted(set(treat))},
               lin_vs_T0lin_at_Tshort={tr: (kl[names.index(f"{tr}_lin")] - kl[i0]).abs().max().item()
                                       for tr in sorted(set(treat))},
               rebalance_rel_err_BA=errs)
    per_tr = {}
    for step, im in trace.items():
        for tr in sorted(set(treat)):
            j = names.index(f"{tr}_lin") * len(SEEDS)
            per_tr.setdefault(tr, {})[step] = {k: [round(im[s][k][j], 6) for s in range(2)]
                                               for k in ("scalar", "gram", "sqrtgram", "nA", "nB")}
    res["imbalance_seed100"] = per_tr
    res["pass"] = (res["T0lin_vs_base_maxdiff"] == 0.0 and max(res["init_kl_maxdiff"].values()) < 1e-5
                   and all(v < 1e-6 for v in errs.values()))
    log(os.path.join(OUT, "sanity.jsonl"), res)
    print("SANITY PASS" if res["pass"] else "SANITY FAIL", flush=True)
    if not res["pass"]:
        raise SystemExit(1)


@torch.no_grad()
def merged_kl(tt, M1, M2):
    """Held-out KL(p* || p) of a model with merged weights M1, M2 (as HBToy.kl)."""
    x, p = tt.pb["x_eval"].double(), tt.pb["p_eval"].double()
    ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1).mean()
    lp = torch.log_softmax((x @ M1.T) @ M2.T + tt.pb["b"].double()[None, :], -1)
    return (-(p * lp).sum(-1).mean() - ent).item()


@torch.no_grad()
def cmd_rankcheck():
    """Rank-floor check for the shifted-base inits. With the shifted base W0' = W0 - O (O = s B0 A0), the adapter must
    reach W* - W0' = DeltaW* + O, DeltaW* = teacher - W0 (rank kstar). Per treatment, seed and layer: Frobenius residual
    of the best rank-r fit, ||M - trunc_r(M)||_F / ||DeltaW*||_F for M = DeltaW* + O, and the held-out KL of the
    feasible model W0' + trunc_r(DeltaW* + O) minus the KL of the teacher weights (= W0 + DeltaW*, T0's rank-r optimum
    since rank DeltaW* = kstar <= r). The truncation is a feasible point, so its KL excess bounds the rank floor from
    above (an input-weighted fit can only do better)."""
    lay = [(f"{t}_lin", t, None) for t in SCALE_TREATS]
    tt, _, names, treat = build(128, 2, lay)
    r = tt.a_.r
    dW = [(tt.pb["T1"] - tt.pb["W1"]).double(), (tt.pb["T2"] - tt.pb["W2"]).double()]
    kl_teacher = merged_kl(tt, tt.pb["T1"].double(), tt.pb["T2"].double())
    Vx, sq = tt.pb["Vx"].double(), tt.pb["sq"].double()
    Cx = (Vx * sq ** 2) @ Vx.T
    Chid = tt.pb["T1"].double() @ Cx @ tt.pb["T1"].double().T

    def psd_pow(C, pw):
        w, V = torch.linalg.eigh(C)
        return (V * w.clamp_min(1e-12 * w.max()) ** pw) @ V.T
    Ch = [psd_pow(Cx, 0.5), psd_pow(Chid, 0.5)]
    Chi = [psd_pow(Cx, -0.5), psd_pow(Chid, -0.5)]
    out = dict(kl_teacher=kl_teacher, r=r, kstar=tt.a_.kstar,
               dW_fro=[d.norm().item() for d in dW], dW_rank_sv=[torch.linalg.svdvals(d)[r - 1:r + 2].tolist() for d in dW],
               rows={})
    seeds = [s for _ in names for s in SEEDS]
    for j, (tr, seed) in enumerate(zip(treat, seeds)):
        Ms, Mw, res, resw, offs = [], [], [], [], []
        for k in range(2):
            A0, B0 = tt.init[k][j].double(), tt.init[2 + k][j].double()
            O = tt.scale * B0 @ A0
            M = dW[k] + O
            U, S, Vh = torch.linalg.svd(M, full_matrices=False)
            Mr = (U[:, :r] * S[:r]) @ Vh[:r]
            # input-weighted fit: trunc_r(M C^1/2) C^-1/2, C = input covariance of the layer (teacher hidden for m2)
            Uw, Sw, Vw = torch.linalg.svd(M @ Ch[k], full_matrices=False)
            Mrw = ((Uw[:, :r] * Sw[:r]) @ Vw[:r]) @ Chi[k]
            Wp = (tt.W1 if k == 0 else tt.W2)[j].double()
            Ms.append(Wp + Mr)
            Mw.append(Wp + Mrw)
            res.append(((M - Mr).norm() / dW[k].norm()).item())
            resw.append(((M - Mrw) @ Ch[k]).norm().item() / (dW[k] @ Ch[k]).norm().item())
            offs.append(O.norm().item())
        out["rows"].setdefault(tr, []).append(dict(seed=seed, offset_fro=offs, resid_rel=res, resid_w_rel=resw,
                                                   kl_excess=merged_kl(tt, *Ms) - kl_teacher,
                                                   kl_excess_w=merged_kl(tt, *Mw) - kl_teacher))
    log(os.path.join(OUT, "rankcheck.jsonl"), out)


def cmd_run(B, kind="main"):
    B = int(B)
    T = T_FULL[B]
    lay = layout(B, kind=kind)
    tt, meta, names, treat = build(B, T, lay)
    rs = rec_steps_for(T)
    torch.cuda.synchronize()
    t0 = time.time()
    kl, trace, errs = run_hb(tt, meta, treat, rs)
    torch.cuda.synchronize()
    kl = kl.view(len(names), len(SEEDS)).tolist()
    log(os.path.join(OUT, f"run_B{B}.jsonl" if kind == "main" else f"run_{kind}_B{B}.jsonl"),
        dict(B=B, T=T, lr=LR_STAR[B], seeds=list(SEEDS), configs=names, layout=lay, kl=dict(zip(names, kl)),
             trace={str(k): v for k, v in trace.items()}, rebalance_rel_err_BA={str(k): v for k, v in errs.items()},
             sec=time.time() - t0, cells=tt.C, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9))


# ---- summary -----------------------------------------------------------------------------------------------------
def _last(path):
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    return rows[-1] if rows else None


def families(r):
    """{(treatment, h): [(mult, name)]} and {treatment: lin name}."""
    fam, lin = {}, {}
    for nm, tr, s in r["layout"]:
        if s is None:
            lin[tr] = nm
        else:
            fam.setdefault((tr, s[2]), []).append((s[1], nm))
    for v in fam.values():
        v.sort()
    return fam, lin


def best(r, items, sel, base):
    """Best multiplier by mean KL over seed slice `sel`; bracket status."""
    k = r["kl"]
    means = [sum(k[n][sel]) / len(k[n][sel]) for _, n in items]
    j = min(range(len(items)), key=lambda i: means[i])
    st = "bracketed" if 0 < j < len(items) - 1 else ("EDGE-LOW" if j == 0 else "EDGE-HIGH")
    return items[j], st


SL = {"FIT": slice(0, 3), "UNSEEN": slice(3, 6), "ALL": slice(0, 6)}


def fmt(m, se):
    return f"{m * 1e4:+7.2f} +- {se * 1e4:4.2f}"


def summary_B(r, out):
    k = r["kl"]
    fam, lin = families(r)
    base = k[lin["T0"]]
    treats = list(lin)
    out.append(f"### B{r['B']} T{r['T']} lr* {r['lr']}: {r['cells']} cells, {r['sec']:.0f} s, peak {r['peak_mem_gb']:.1f} GB")
    out.append("#### (a) Delta vs T0-lin (paired per seed, 1e-4) for every cell; best mult per family by FIT and by ALL")
    out.append(f"{'config':>22} {'KL FIT mean':>12} {'Delta FIT':>16} {'Delta UNSEEN':>16} {'Delta ALL6':>16}")
    for nm in r["configs"]:
        mf, sf, _ = paired(k[nm][SL['FIT']], base[SL['FIT']])
        mu, su, _ = paired(k[nm][SL['UNSEEN']], base[SL['UNSEEN']])
        ma, sa, _ = paired(k[nm], base)
        out.append(f"{nm:>22} {sum(k[nm][:3]) / 3:12.6f} {fmt(mf, sf):>16} {fmt(mu, su):>16} {fmt(ma, sa):>16}")
    out.append("")
    out.append("#### (b) tuned finals per treatment x schedule: best mult (selected on FIT -> read on UNSEEN; selected "
               "on ALL6 -> read on ALL6), Delta vs T0-lin")
    sel = {}
    for (tr, h), items in fam.items():
        (mF, nF), stF = best(r, items, SL["FIT"], base)
        (mA, nA), stA = best(r, items, SL["ALL"], base)
        sel[(tr, h)] = (nF, nA)
        mu, su, _ = paired(k[nF][SL["UNSEEN"]], base[SL["UNSEEN"]])
        ma, sa, _ = paired(k[nA], base)
        out.append(f"  {tr:>5} hsq h{h:<6g} FIT-best x{mF:.2f} ({stF:>9}) UNSEEN {fmt(mu, su)} | "
                   f"ALL6-best x{mA:.2f} ({stA:>9}) ALL6 {fmt(ma, sa)}")
    for tr in treats:
        if tr == "T0":
            continue
        mu, su, _ = paired(k[lin[tr]][SL["UNSEEN"]], base[SL["UNSEEN"]])
        ma, sa, _ = paired(k[lin[tr]], base)
        out.append(f"  {tr:>5} lin x1.00 vs T0-lin: UNSEEN {fmt(mu, su)} | ALL6 {fmt(ma, sa)}")
    out.append("")
    out.append("#### (c) hold advantage per treatment: KL(no-hold h0 at its best) - KL(hold h at its best), paired per "
               "seed; > 0 = hold better. 'FIT->UNSEEN' = both selected on FIT, read on UNSEEN; 'ALL6' = selected and read "
               "on all 6 seeds (optimistic)")
    adv = {}
    for tr in treats:
        for h in (0.25, 0.125):
            if (tr, h) not in sel:
                continue
            nh, n0 = sel[(tr, h)], sel[(tr, 0.0)]
            mu, su, du = paired(k[n0[0]][SL["UNSEEN"]], k[nh[0]][SL["UNSEEN"]])
            ma, sa, da = paired(k[n0[1]], k[nh[1]])
            adv[(tr, h)] = (mu, su, ma, sa)
            tag = lambda m, s: ">2SE" if m > 2 * s else ("<-2SE" if m < -2 * s else "within 2SE")
            out.append(f"  {tr:>5} h{h:<6g}: FIT->UNSEEN {fmt(mu, su)} ({tag(mu, su)}) | ALL6 {fmt(ma, sa)} "
                       f"({tag(ma, sa)})   per-seed ALL6 " + " ".join(f"{x * 1e4:+.2f}" for x in da))
    out.append("")
    out.append("#### (d) treatment contrasts at matched schedule (each side at its own best mult, ALL6 selection; "
               "> 0 = second treatment better)")
    pairs = [("T0", "T1"), ("T0", "T2"), ("T0", "T1s"), ("T0", "T2s"), ("T1s", "T1"), ("T2s", "T2"),
             ("T1", "T1p"), ("T1s", "T1sp"), ("T1sp", "T1p")]
    for a, b in pairs:
        if a not in lin or b not in lin:
            continue
        row = []
        ml, sl_, _ = paired(k[lin[a]], k[lin[b]])
        row.append(f"lin {fmt(ml, sl_)}")
        for h in (0.25, 0.0):
            ma, sa, _ = paired(k[sel[(a, h)][1]], k[sel[(b, h)][1]])
            row.append(f"h{h:g} {fmt(ma, sa)}")
        out.append(f"  {a:>5} -> {b:<5}: " + " | ".join(row))
    out.append("")
    out.append("#### (e) imbalance traces, linear-schedule cells: median over 6 seeds of [pair m1, pair m2]; "
               "scalar = (||A||^2-||B||^2)/(||A||^2+||B||^2), gram = ||AA^T-B^TB||/(||AA^T||+||B^TB||), "
               "sqrtgram = ||(AA^T)^1/2-(B^TB)^1/2||/(||A||_F+||B||_F); step 10 is after the rebalance")
    tr_ = r["trace"]
    steps = sorted(int(s) for s in tr_)
    out.append(f"{'treat':>6} {'step':>6} {'t/T':>6} {'scalar':>18} {'gram':>18} {'sqrtgram':>18} {'||A||':>16} {'||B||':>16}")
    for tr in treats:
        j0 = r["configs"].index(lin[tr]) * len(SEEDS)
        for s in steps:
            im = tr_[str(s)]
            cols = []
            for key in ("scalar", "gram", "sqrtgram", "nA", "nB"):
                v = []
                for p in range(2):
                    xs = sorted(im[p][key][j0:j0 + len(SEEDS)])
                    v.append((xs[2] + xs[3]) / 2)
                cols.append(f"[{v[0]:+.3f},{v[1]:+.3f}]" if key in ("scalar",) else f"[{v[0]:.3f},{v[1]:.3f}]")
            out.append(f"{tr:>6} {s:6d} {s / r['T']:6.3f} " + " ".join(f"{c:>18}" for c in cols[:3]) + " "
                       + " ".join(f"{c:>16}" for c in cols[3:]))
    out.append(f"  rebalance max rel err of BA per step: "
               + ", ".join(f"{s}: {v:.1e}" for s, v in list(r["rebalance_rel_err_BA"].items())[:4])
               + (" ..." if len(r["rebalance_rel_err_BA"]) > 4 else ""))
    out.append("")
    return adv


def summary_reduced(r, out):
    """Reduced sweep: treatments x {linear, no-hold (1-t/T)^2} x 3 peaks each; KL differences paired per seed."""
    k = r["kl"]
    base = k["T0_lin"]
    fams = {}
    for nm, tr, s in r["layout"]:
        sch = "lin" if (s is None or s[0] == "hlin") else "nohold"
        m = 1.0 if s is None else s[1]
        fams.setdefault((tr, sch), []).append((m, nm))
    for v in fams.values():
        v.sort()
    treats = list(dict.fromkeys(tr for tr, _ in fams))
    out.append(f"### B{r['B']} T{r['T']} lr* {r['lr']}: {r['cells']} cells, {r['sec']:.0f} s, peak "
               f"{r['peak_mem_gb']:.1f} GB")
    out.append("#### (a) every cell: Delta = KL - KL(T0 linear x1.00), paired per seed, 1e-4 (< 0 = better)")
    out.append(f"{'config':>18} {'Delta FIT':>16} {'Delta UNSEEN':>16} {'Delta ALL6':>16}")
    for nm in r["configs"]:
        cols = [fmt(*paired(k[nm][SL[w]], base[SL[w]])[:2]) for w in ("FIT", "UNSEEN", "ALL")]
        out.append(f"{nm:>18} " + " ".join(f"{c:>16}" for c in cols))
    out.append("")
    out.append("#### (b) tuned final per treatment x schedule: best peak selected on FIT (read UNSEEN) and on ALL6 "
               "(read ALL6); Delta vs T0's tuned final for the SAME schedule (T0 at its own best), paired, 1e-4")
    sel = {}
    for (tr, sch), items in fams.items():
        (mF, nF), stF = best(r, items, SL["FIT"], None)
        (mA, nA), stA = best(r, items, SL["ALL"], None)
        sel[(tr, sch)] = (nF, nA, mF, mA, stF, stA)
    for sch in ("lin", "nohold"):
        for tr in treats:
            nF, nA, mF, mA, stF, stA = sel[(tr, sch)]
            t0F, t0A = sel[("T0", sch)][:2]
            dU = paired(k[nF][SL["UNSEEN"]], k[t0F][SL["UNSEEN"]])
            dA = paired(k[nA], k[t0A])
            vsl = paired(k[nA], base)
            out.append(f"  {sch:>6} {tr:>5}: FIT-best x{mF:.2f} ({stF:>9}) vs T0 UNSEEN {fmt(*dU[:2])} | ALL6-best "
                       f"x{mA:.2f} ({stA:>9}) vs T0 ALL6 {fmt(*dA[:2])}  per-seed " +
                       " ".join(f"{x * 1e4:+.2f}" for x in dA[2]) + f" | vs T0-lin x1 ALL6 {fmt(*vsl[:2])}")
    out.append("")
    out.append("#### (c) same peak, treatment vs T0 (no peak selection): linear x1.00 and no-hold x1.50, ALL6, 1e-4")
    for tr in treats[1:]:
        a = paired(k[f"{tr}_lin"], k["T0_lin"])
        b = paired(k[f"{tr}_hsq1.50_h0"], k["T0_hsq1.50_h0"])
        out.append(f"  {tr:>5}: lin x1.00 {fmt(*a[:2])} | no-hold x1.50 {fmt(*b[:2])}")
    out.append("")
    out.append("#### (d) matrix vs scalar (and periodic): KL(first) - KL(second), each at its own ALL6-best peak; "
               "and at the same peak (lin x1.00, no-hold x1.50); ALL6, 1e-4 (< 0 = first better)")
    for a_, b_ in (("T1", "T1s"), ("T2", "T2s"), ("T1p", "T1sp"), ("T1p", "T1"), ("T1sp", "T1s"), ("T2", "T1"),
                   ("T2s", "T1s"), ("PIc1", "T2c1"), ("PIc0.3", "T2c0.3"), ("PIc0.1", "T2c0.1")):
        if a_ not in treats or b_ not in treats:
            continue
        row = []
        for sch in ("lin", "nohold"):
            row.append(f"{sch} tuned {fmt(*paired(k[sel[(a_, sch)][1]], k[sel[(b_, sch)][1]])[:2])}")
        row.append(f"lin x1 {fmt(*paired(k[f'{a_}_lin'], k[f'{b_}_lin'])[:2])}")
        row.append(f"no-hold x1.5 {fmt(*paired(k[f'{a_}_hsq1.50_h0'], k[f'{b_}_hsq1.50_h0'])[:2])}")
        out.append(f"  {a_:>5} - {b_:<5}: " + " | ".join(row))
    out.append("")
    out.append("#### (e) imbalance traces: median over 6 seeds of [pair m1, pair m2]; scalar = (||A||^2-||B||^2)/"
               "(||A||^2+||B||^2), gram = ||AA^T-B^TB||_F/(||AA^T||_F+||B^TB||_F), sqrtgram = ||(AA^T)^1/2-"
               "(B^TB)^1/2||_F/(||A||_F+||B||_F); step 10 = after the step-10 rebalance")
    tr_ = r["trace"]
    steps = sorted(int(s) for s in tr_)
    for cell in ("lin", "hsq1.50_h0"):
        out.append(f"  cells {cell} ({'linear x1.00' if cell == 'lin' else 'no-hold x1.50'})")
        out.append(f"{'treat':>6} {'step':>6} {'t/T':>6} {'scalar':>16} {'gram':>14} {'sqrtgram':>14} {'||A||_F':>14} "
                   f"{'||B||_F':>14}")
        for tr in treats:
            j0 = r["configs"].index(f"{tr}_{cell}") * len(SEEDS)
            for s in steps:
                im = tr_[str(s)]
                cols = []
                for key in ("scalar", "gram", "sqrtgram", "nA", "nB"):
                    v = []
                    for p in range(2):
                        xs = sorted(im[p][key][j0:j0 + len(SEEDS)])
                        v.append((xs[2] + xs[3]) / 2)
                    cols.append(f"[{v[0]:+.3f},{v[1]:+.3f}]" if key == "scalar" else f"[{v[0]:.3f},{v[1]:.3f}]")
                out.append(f"{tr:>6} {s:6d} {s / r['T']:6.3f} {cols[0]:>16} " + " ".join(f"{c:>14}" for c in cols[1:]))
    errs = r["rebalance_rel_err_BA"]
    out.append(f"  rebalance max rel err of BA over {len(errs)} rebalance steps: "
               f"{max(errs.values()) if errs else float('nan'):.1e}")
    out.append("")


def cmd_summary_reduced(kind="reduced"):
    out = ["# Balance treatments x {linear, no-hold (1-t/T)^2}, CE toy sweep G, dimuon_mfro, prod arithmetic; driver "
           "scripts/toy/lora_teacher_ce_hold_balance.py (layout kind '" + kind + "')",
           "# records results/lora_teacher_ce/hold_balance/{sanity,run_" + kind + "_B*}.jsonl; differences in 1e-4, mean +- "
           "paired SE over seeds (SE = sd/sqrt(n)); FIT 100-102, UNSEEN 200-202; one batch per B, all comparisons "
           "paired inside it.", ""]
    fps = set()
    for B in (128, 16):
        p = os.path.join(OUT, f"run_{kind}_B{B}.jsonl")
        if os.path.exists(p):
            fps |= {json.loads(l)["fingerprint"] for l in open(p)}
    out.append(f"# fingerprint(s): {sorted(fps)}")
    for l in open(os.path.join(OUT, "sanity.jsonl")):
        s = json.loads(l)
        if s.get("kind") != kind:
            continue
        out.append(f"# sanity B{s['B']} T{s['T']} cells {s['cells']}: pass={s['pass']} T0lin_vs_base_maxdiff "
                   f"{s['T0lin_vs_base_maxdiff']} init_kl_maxdiff " + json.dumps(
                       {k_: float(f'{v:.1e}') for k_, v in s['init_kl_maxdiff'].items()})
                   + f" rebalance_rel_err {json.dumps(s['rebalance_rel_err_BA'])} peak {s['peak_mem_gb']:.1f} GB")
    out.append("")
    for B in (128, 16):
        r = _last(os.path.join(OUT, f"run_{kind}_B{B}.jsonl"))
        if r is None:
            out.append(f"## B{B}: missing")
            continue
        out.append(f"## B{B}")
        summary_reduced(r, out)
    print("\n".join(out))


def summary_rankcheck():
    r = _last(os.path.join(OUT, "rankcheck.jsonl"))
    if r is None:
        return
    out = ["## RANK CHECK (cmd_rankcheck docstring): offset O = s B0 A0, M = DeltaW* + O; resid = ||M - trunc_r(M)||_F / "
           "||DeltaW*||_F per layer [m1, m2]; KL excess = KL(W0' + trunc_r(M)) - KL(teacher), 1e-4; mean [min, max] "
           "over the 6 seeds",
           f"# r {r['r']}, kstar {r['kstar']}, ||DeltaW*||_F {[round(x, 3) for x in r['dW_fro']]}, sigma_r..r+2(DeltaW*) "
           f"{[[float(f'{v:.1e}') for v in x] for x in r['dW_rank_sv']]}, KL(teacher) {r['kl_teacher']:.6f}",
           f"{'treat':>8} {'||O||_F m1':>11} {'||O||_F m2':>11} {'resid m1':>9} {'resid m2':>9} {'KL excess':>24}"
           f" {'residW m1':>9} {'residW m2':>9} {'KL excess W':>24}   (W = input-weighted fit; resid relative to "
           "||DeltaW* C^1/2||_F)"]
    for tr, rows in r["rows"].items():
        mean = lambda xs: sum(xs) / len(xs)
        ke = [x["kl_excess"] * 1e4 for x in rows]
        kw = [x["kl_excess_w"] * 1e4 for x in rows]
        out.append(f"{tr:>8} {mean([x['offset_fro'][0] for x in rows]):11.4f} {mean([x['offset_fro'][1] for x in rows]):11.4f}"
                   f" {mean([x['resid_rel'][0] for x in rows]):9.4f} {mean([x['resid_rel'][1] for x in rows]):9.4f} "
                   f"{mean(ke):8.2f} [{min(ke):.2f}, {max(ke):.2f}]"
                   f" {mean([x['resid_w_rel'][0] for x in rows]):9.4f} {mean([x['resid_w_rel'][1] for x in rows]):9.4f} "
                   f"{mean(kw):8.2f} [{min(kw):.2f}, {max(kw):.2f}]")
    print("\n".join(out))


def cmd_summary():
    out = ["# Hold vs balance, CE toy sweep G, dimuon_mfro, prod arithmetic; driver scripts/toy/lora_teacher_ce_hold_balance.py",
           "# records results/lora_teacher_ce/hold_balance/{premise_B*,sanity,run_B*}.jsonl; Delta and diffs in 1e-4, "
           "mean +- paired SE over seeds (SE = sd/sqrt(n)); FIT 100-102, UNSEEN 200-202.",
           ""]
    fps = set()
    for p in sorted(os.listdir(OUT)):
        if p.endswith(".jsonl"):
            for l in open(os.path.join(OUT, p)):
                fps.add(json.loads(l)["fingerprint"])
    out.append(f"# fingerprint(s): {sorted(fps)}")
    for l in open(os.path.join(OUT, "sanity.jsonl")):
        s = json.loads(l)
        out.append(f"# sanity B{s['B']} T{s['T']} cells {s['cells']}: pass={s['pass']} T0lin_vs_base_maxdiff "
                   f"{s['T0lin_vs_base_maxdiff']} init_kl_maxdiff " + json.dumps(
                       {k: float(f'{v:.1e}') for k, v in s['init_kl_maxdiff'].items()})
                   + f" peak {s['peak_mem_gb']:.1f} GB")
    out.append("")
    for tag, title in (("premise", "PREMISE: T0-only batch, hsq h in {1/4, 1/8, 0} x peak {0.85, 1, 1.15, 1.3, 1.5}"),
                       ("premiseext", "PREMISE EXTENSION: T0-only batch, peaks extended upward (h1/4: 0.85-1.15; "
                                      "h1/8: 1.15-1.5; h0: 1.3-2.3)")):
        for B in (128, 16):
            p = _last(os.path.join(OUT, f"{tag}_B{B}.jsonl"))
            if p is None:
                continue
            r = dict(p, lr=LR_STAR[B])
            out.append(f"## {title}; B{B} T{p['T']}, {p['cells']} cells, {p['sec']:.0f} s")
            k = p["kl"]
            base = k["T0_lin"]
            out.append(f"{'config':>20} {'Delta FIT':>16} {'Delta UNSEEN':>16} {'Delta ALL6':>16}   (vs T0-lin, 1e-4)")
            for nm in p["configs"][1:]:
                cols = [fmt(*paired(k[nm][SL[w]], base[SL[w]])[:2]) for w in ("FIT", "UNSEEN", "ALL")]
                out.append(f"{nm:>20} " + " ".join(f"{c:>16}" for c in cols))
            fam, lin = families(r)
            sel = {}
            for (tr, h), items in fam.items():
                (mF, nF), stF = best(r, items, SL["FIT"], None)
                (mA, nA), stA = best(r, items, SL["ALL"], None)
                sel[h] = (nF, nA)
                out.append(f"  hsq h{h:<6g} FIT-best x{mF:.2f} ({stF}) UNSEEN Delta "
                           f"{fmt(*paired(k[nF][SL['UNSEEN']], base[SL['UNSEEN']])[:2])} | ALL6-best x{mA:.2f} "
                           f"({stA}) ALL6 Delta {fmt(*paired(k[nA], base)[:2])}")
            for h in (0.25, 0.125):
                mu, su, _ = paired(k[sel[0.0][0]][SL["UNSEEN"]], k[sel[h][0]][SL["UNSEEN"]])
                ma, sa, da = paired(k[sel[0.0][1]], k[sel[h][1]])
                out.append(f"  hold advantage KL(h0 best) - KL(h{h:g} best) (> 0 = hold better): FIT->UNSEEN "
                           f"{fmt(mu, su)} | ALL6 {fmt(ma, sa)}  per-seed ALL6 "
                           + " ".join(f"{x * 1e4:+.2f}" for x in da))
            out.append("")
    for B in (128, 16):
        r = _last(os.path.join(OUT, f"run_B{B}.jsonl"))
        if r is None:
            out.append(f"## MAIN BATCH B{B}: not run (premise gate in .tmp_launch/hold_balance.sh: the hold advantage "
                       f"under T0 was not > 2 SE)")
            continue
        out.append(f"## MAIN BATCH B{B}")
        summary_B(r, out)
    print("\n".join(out))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if not cmd.startswith("summary"):
        setup()
    {"premise": cmd_premise, "sanity": cmd_sanity, "run": cmd_run, "summary": cmd_summary,
     "summary_reduced": cmd_summary_reduced, "rankcheck": cmd_rankcheck,
     "summary_scale": lambda: (cmd_summary_reduced("scale"), summary_rankcheck())}[cmd](*sys.argv[2:])
