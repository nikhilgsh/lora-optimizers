"""Training-level bound on r-side value by ZEROTH-ORDER search (antithetic evolution strategies) in the CE toy, sweep-G
setting (m=128 a=1.5 beta=0.15 N=144000), B128 T1125, base = dimuon_mfro at lr* = 0.55 (linear decay; the B128 grid
best in radius_runs_G.jsonl), production arithmetic (fp16 Polar Express, bf16 momentum: ce_mgd mode "prod").

The previous route (exact metagradient, scripts/toy/lora_teacher_ce_mgd.py, results/lora_teacher_ce/mgd_rside_summary.txt)
failed: the gradient grows ~e^0.5 per step. Here the metaparameters are searched with a smoothed zeroth-order gradient.

Arms (K = 5 keypoints, linear interpolation in t, ce_mgd.interp; shared by the two LoRA pairs):
  c1    ln c_k: the merged-rule step times c(t) (an lr-schedule multiplier). 5 dims; init 0 (= dimuon_mfro).
  kdir  (gamma_A, delta_A, gamma_B, delta_B)_k: per-singular-direction gains of each branch's merged step along
        W = s B A = U S V^T, k_i = (S_i / mean S)^gamma (h_i / mean h)^delta, h_i = exact minibatch Gauss-Newton
        curvature along the branch step's i-th rank-1 component (A branch: u_i q_i^T, B branch: a_i v_i^T), rescaled
        so each branch's merged-step Frobenius norm is unchanged (shape only). Mapped to the factors by the exact
        r x r transform of the svd arm (ce_mgd.transforms_from), so it is an r-side transform. 20 dims; init 0.
        Inactive at t = 0 (B = 0).

ES (antithetic, common random numbers): per meta-step, P directions eps_j ~ N(0, I); cells theta +/- sigma eps_j and
theta itself, each on the same FIT seeds (same init, same data stream); F = mean final held-out KL over FIT;
g = sum_j (F+_j - F-_j) eps_j / (2 sigma P); Adam(lr = sigma / 2). The population is one batched run (cells).
Every result record carries the GPU name and the CE-toy data fingerprint (ce_rng_device_check.fingerprint); the
driver refuses to run on anything but RTX PRO 6000 Blackwell and the summary refuses mixed fingerprints.

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_zo.py time <arm> <n_cfg> <T>
    ... equiv                                   # gate (a)
    ... noise                                   # gate (d)
    ... es <tag> <arm> <sigma> <steps> [init]   # ES run (init: "base" or "lr2" = ln c = ln 2 for c1); gate (c) at 5
    ... layout                                  # gate (a) in the fixed N_CELLS-cell ES layout
    ... trgrowth <arm> 5,10,20                  # |truncated metagradient| against K_tr
    ... xcheck <tag> <m> <K_tr>                 # truncated metagradient vs ES gradient vs realized objective
    ... summary > results/lora_teacher_ce/zo_rside_summary.txt
"""
import json
import math
import os
import sys
import time
import zlib

import torch

import ce_mgd as mg

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results",
                   "lora_teacher_ce")
OUT = os.path.join(RES, "zo")
B, LR_STAR, K, MODE = 128, 0.55, 5, "prod"
# Short-horizon machinery gates (b), (c): ZO_T sets the horizon (linear decay to 0 over it), ZO_LR the base lr
T_RUN = int(os.environ.get("ZO_T", 144000 // 128))
LR = float(os.environ.get("ZO_LR", LR_STAR))
FIT, UNSEEN = (100, 101, 102), (200, 201, 202)
POP = {"c1": 12, "kdir": 12}                     # antithetic pairs per meta-step (25 FIT configs: the N_CELLS layout)
DIM = {"c1": (K,), "kdir": (K, 4)}
SIGMAS = (0.03, 0.1)
GATE_C_STEP = 5
N_CELLS = 81                                    # fixed batch layout: 25 configs x 3 FIT + 2 x 3 UNSEEN
FP = None
# F9: the CE-toy data fingerprint on RTX PRO 6000 Blackwell (ce_rng_device_check.py; mgd_rside_summary.txt's x_eval)
REF_FP = ("NVIDIA RTX PRO 6000 Blackwell Server Edition x_eval 418.321441 p_eval 590.187863 x -3752.169022 "
          "y 1432653")

PREREG = """# Pre-registered reading (written in the driver before the main ES runs; B128 T1125, prod arithmetic, Blackwell):
#   g_X = KL(arm X, last ES iterate) - KL(dimuon_mfro), paired per UNSEEN seed (200, 201, 202; init and data stream
#   never used in the fit), SE = sd of the 3 paired differences / sqrt(3). Same for KDIR - C1 (paired per seed).
#   (R-value)  KDIR has r-side value iff g_KDIR - g_C1 < -2 SE(paired KDIR - C1).
#   (R-out)    otherwise r-side value is ruled out within this family (per-singular-direction power-law gains in the
#              singular values and GN curvatures of W, K = 5 keypoints), in this toy, at the resolvable size of gate (d).
#   Per sigma: the reading is made for each sigma in {0.03, 0.1}; the bound is the better (lower) unseen g_KDIR.
#   Gate (c) at meta-step 5 (unseen seeds): an arm worse than base by > 2 SE stops that run.
#   Fit-seed numbers are reported next to the unseen ones; only UNSEEN enters the reading.
# ADDENDUM 2026-11-19 (after an independent audit, before any main ES run; supersedes the lines it contradicts):
#   - sigma per arm is chosen on FIT seeds only: among the sigmas whose ES signal at the init is >= 3x the rounding-
#     chaos floor (floor.jsonl, F3), the one with the lowest final FIT objective. UNSEEN seeds are read once, at the
#     end; the reading above is made at that sigma only (other sigmas reported, not used).
#   - Gate (c) uses FIT seeds: at meta-step 5, theta must have moved and f_FIT must not have risen by > 2 SE (paired
#     over the 3 FIT seeds, theta_5 vs theta_0, same layout); 'harm' stops the run, 'vacuous' (no move) is reported.
#   - Gate (b) passes iff the c1 run started at ln c = ln 2 ends with mean ln c <= ln 2 / 2 AND its UNSEEN KL is
#     within 2 SE of the tuned base (paired, same batch).
#   - Update: SNR-gated sign step (es_update), not Adam (Adam random-walks on noise-only gradients).
# ADDENDUM 2026-11-19 (gates restructured to quick checks; before any main ES run):
#   - Gates (b), (c) test the machinery at T225 (base lr re-picked on FIT: x1.41 of 0.55 = 0.7755, bracketed); (b) starts
#     from 1.3x. The full-horizon premise check is the gate-(c) logic at meta-step 5 of every main run (FIT only).
#   - Gate (b) failed only its written criterion (mean ln c <= start / 2): linear decay at the tuned peak is not the
#     optimal C1 schedule at T225, so ES moved past the base instead of back to it (FIT f 0.131400 -> 0.130570 against
#     base 0.131142; UNSEEN learned - base -7.9e-4 +- 2.1e-4). Accepted as a machinery pass on the objective. KDIR is
#     read against the moving (learned) C1, as the reading above already states.
# ADDENDUM 2026-11-19 (correction of the reading, before any main-run result was read; supersedes R-value / R-out):
#   KDIR keeps each branch's merged size (and the pair's at lr_t), so it changes only the r-side shape, not the
#   schedule; the r-side question is KDIR vs BASE.
#   (R-value)   g_KDIR = KL(KDIR) - KL(base) < -2 SE (UNSEEN, paired, same batch).
#   (R-out)     g_KDIR >= -2 SE AND the C1 positive control has power: g_C1 < -2 SE at T1125 (C1 at its FIT-chosen
#               sigma; KDIR's sigmas are 0.3 / 1.0 because 0.03 / 0.1 were below SNR 3, so 'same sigma' is not possible).
#   (No-power)  g_KDIR >= -2 SE and g_C1 >= -2 SE.
#   KDIR - C1 (paired) is reported as a secondary number, and the learned C1 schedule shape at T1125 is reported."""


def setup():
    global FP
    torch.backends.cuda.matmul.allow_tf32 = False
    name = torch.cuda.get_device_name(0)
    if "RTX PRO 6000 Blackwell" not in name:
        raise SystemExit(f"refusing to run on {name}: CE-toy data depend on the GPU model; Blackwell only")
    from ce_rng_device_check import fingerprint
    FP = fingerprint()
    if FP != REF_FP:                                         # F9
        raise SystemExit(f"data fingerprint {FP!r} != reference {REF_FP!r}: refusing to mix CE-toy data streams")
    os.makedirs(OUT, exist_ok=True)


def log(path, rec):
    rec = dict(rec, gpu=torch.cuda.get_device_name(0), fingerprint=FP, t=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec)[:400], flush=True)


def pop_kl(arm, thetas, seeds, T=None):
    """Final held-out KL of every (config, seed) cell in one batched run. thetas (n_cfg, *DIM[arm]) or None for base
    (n_cfg ignored, one cell per seed). Returns (n_cfg, n_seeds)."""
    a_ = mg.g_namespace() if T is None else mg.g_namespace(N=T * B)
    if arm == "base":
        tt = mg.Toy(list(seeds), B, LR_STAR, arm="base", mode=MODE, a_=a_)
        return tt.kl(tt.run([])[0]).view(1, -1)
    n_cfg, ns = thetas.shape[0], len(seeds)
    tt = mg.Toy([s for _ in range(n_cfg) for s in seeds], B, LR_STAR, arm=arm, mode=MODE, a_=a_)
    meta = [thetas.to("cuda", tt.dt).repeat_interleave(ns, 0)]
    return tt.kl(tt.run(meta)[0]).view(n_cfg, ns)


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    m = sum(d) / n
    se = (sum((x - m) ** 2 for x in d) / (n - 1)) ** 0.5 / n ** 0.5
    return m, se, d


# ---- timing ----------------------------------------------------------------------------------------------------
def cmd_time(arm, n_cfg, T):
    n_cfg, T = int(n_cfg), int(T)
    th = torch.zeros((n_cfg,) + DIM[arm])
    torch.cuda.synchronize()
    t0 = time.time()
    kl = pop_kl(arm, th, FIT, T)
    torch.cuda.synchronize()
    dt = time.time() - t0
    full = mg.g_namespace().N // B
    log(os.path.join(OUT, "timing.jsonl"), dict(arm=arm, n_cfg=n_cfg, cells=n_cfg * len(FIT), T=T, sec=dt,
                                                 proj_sec_T1125=dt * full / T, kl0=kl[0].tolist(),
                                                 peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9))


# ---- gate (a): every arm at init = dimuon_mfro, bit for bit -------------------------------------------------------
def cmd_equiv():
    import lora_teacher_ce_batched as lb
    a_ = mg.g_namespace()
    cells = [lb.cell_namespace(a_, opt="dimuon_mfro", B=B, lr=LR_STAR, seed=s, beta1=None, step_compile=False)
             for s in UNSEEN]
    runner = [r["final"] for r in lb.run_batch(cells)]
    res = dict(runner=runner, base=pop_kl("base", None, UNSEEN)[0].tolist())
    for arm in ("c1", "kdir"):
        n_cfg = 2 * POP[arm] + 1                                     # the ES population layout
        kl = pop_kl(arm, torch.zeros((n_cfg,) + DIM[arm]), UNSEEN)
        res[f"{arm}_init_cells{n_cfg * 3}_maxdiff"] = (kl - torch.tensor(runner, device=kl.device)).abs().max().item()
        res[f"{arm}_init_first"] = kl[0].tolist()
    res["base_maxdiff"] = max(abs(a - b) for a, b in zip(res["base"], runner))
    res["pass"] = all(v == 0.0 for k, v in res.items() if k.endswith("maxdiff"))
    # the arms are live: a nonzero point moves the KL
    res["c1_lnc0.1"] = pop_kl("c1", torch.full((1, K), 0.1), UNSEEN)[0].tolist()
    res["kdir_all0.3"] = pop_kl("kdir", torch.full((1, K, 4), 0.3), UNSEEN)[0].tolist()
    log(os.path.join(OUT, "gate_a.jsonl"), res)


def layout_kl(arm, thetas, seeds_per_cfg):
    """Final KL of cells given as (config, seed) lists: thetas (n_cells, *DIM) or None for base; one batched run."""
    tt = mg.Toy(list(seeds_per_cfg), B, LR, arm=arm, mode=MODE, a_=mg.g_namespace(N=T_RUN * B))
    meta = [] if arm == "base" else [thetas.to("cuda", tt.dt)]
    return tt.kl(tt.run(meta)[0])


def cmd_layout():
    """Gate (a) in a fixed layout: N_CELLS cells (the ES layout), every cell at the init, seeds tiled; per arm the
    spread over positions of the same seed, and the max |arm - base| at equal positions."""
    seeds = [FIT[i % 3] if i < N_CELLS - 6 else UNSEEN[i % 3] for i in range(N_CELLS)]
    res = {}
    for arm in ("base", "c1", "kdir"):
        th = None if arm == "base" else torch.zeros((N_CELLS,) + DIM[arm])
        res[arm] = layout_kl(arm, th, seeds).tolist()
    sp = {}
    for arm in res:
        by = {}
        for s_, v in zip(seeds, res[arm]):
            by.setdefault(s_, []).append(v)
        sp[arm] = max(max(v) - min(v) for v in by.values())
    out = dict(n_cells=N_CELLS, T=T_RUN, lr=LR, seeds=seeds, kl=res, position_spread=sp,
               maxdiff_c1_base=max(abs(a - b) for a, b in zip(res["c1"], res["base"])),
               maxdiff_kdir_base=max(abs(a - b) for a, b in zip(res["kdir"], res["base"])))
    out["pass"] = out["maxdiff_c1_base"] == 0 and out["maxdiff_kdir_base"] == 0 and max(sp.values()) == 0
    log(os.path.join(OUT, "gate_a_layout.jsonl"), out)


# ---- gate (d): noise floor ----------------------------------------------------------------------------------------
def cmd_noise(n_dir=4):
    n_dir = int(n_dir)
    for arm in ("c1", "kdir"):
        for sigma in (0.03, 0.1):
            gen = torch.Generator().manual_seed(9000 + int(sigma * 1000))
            eps = torch.randn((n_dir,) + DIM[arm], generator=gen)
            th = torch.cat([sigma * eps, -sigma * eps, torch.zeros((1,) + DIM[arm])])
            for seeds, which in ((UNSEEN, "unseen"), (FIT, "fit")):
                kl = pop_kl(arm, th, seeds).tolist()
                base = kl[-1]
                rows = []
                for j in range(2 * n_dir):
                    m, se, d = paired(kl[j], base)
                    rows.append(dict(m=m, se=se, d=d))
                fd = [sum(kl[j]) / 3 - sum(kl[n_dir + j]) / 3 for j in range(n_dir)]   # F(+) - F(-), the ES signal
                log(os.path.join(OUT, "gate_d.jsonl"), dict(arm=arm, sigma=sigma, which=which, seeds=list(seeds),
                                                            kl=kl, pert_vs_base=rows, f_plus_minus=fd))


# ---- ES ---------------------------------------------------------------------------------------------------------------
def es_batch(arm, theta, ref, eps, sigma):
    """One batched run in the fixed N_CELLS layout: configs theta +/- sigma eps_j and theta on the FIT seeds, then
    theta and ref (dimuon_mfro) on the UNSEEN seeds. Every comparison (F+ vs F-, theta vs ref) is inside this batch,
    or between batches of this identical composition: the CE toy's final KL depends on the batch layout at the ~2e-5
    level (gate_a.jsonl: 3-cell runner vs 51 / 99-cell batches), not on the other cells' contents within one layout
    (gate_a_layout.jsonl: position spread 0, arms at init = base bit for bit). The UNSEEN cells are run every
    meta-step only to keep the layout fixed; they are read once, at the end (F4).
    Returns (F per FIT config (2P+1,), per-seed FIT KL of every config (2P+1, 3), unseen dict)."""
    P = eps.shape[0]
    cfg = torch.cat([theta + sigma * eps, theta - sigma * eps, theta[None]])
    seeds = [s for _ in range(2 * P + 1) for s in FIT] + list(UNSEEN) * 2
    thetas = torch.cat([cfg.repeat_interleave(len(FIT), 0), theta[None].expand(3, *theta.shape),
                        ref[None].expand(3, *ref.shape)])
    assert len(seeds) == N_CELLS, (len(seeds), N_CELLS)
    kl = layout_kl(arm, thetas, seeds)
    kfit = kl[:(2 * P + 1) * len(FIT)].view(2 * P + 1, len(FIT))
    ku, kr = kl[-6:-3].tolist(), kl[-3:].tolist()
    m, se, d = paired(ku, kr)
    return kfit.mean(1), kfit, dict(kl=ku, kl_ref=kr, diff=m, se=se, per_seed=d)


def require_layout_gate():
    """F1: refuse to run ES unless gate (a) passed in THIS layout on this hardware fingerprint."""
    ok = [r for r in _rows("gate_a_layout.jsonl") if r["n_cells"] == N_CELLS and r["pass"] and r["fingerprint"] == REF_FP
          and r.get("T", 1125) == T_RUN and r.get("lr", LR_STAR) == LR]
    if not ok:
        raise SystemExit(f"gate (a) has not passed in the {N_CELLS}-cell layout at T{T_RUN} lr {LR} on {REF_FP}: "
                         "run `layout` first")


def cmd_floor(arms="c1,kdir", sigmas=None):
    """Gate (d) / F3: the ES signal against the rounding-chaos floor, in the ES layout at the init. For each arm,
    |F+ - F-| over the P pairs at delta = 1e-6 (the floor: KL changes that are not a smooth function of theta) and at
    each sigma (the signal); SNR = rms(signal) / rms(floor). A sigma with SNR < 3 is not run (F3)."""
    sig = (1e-6,) + SIGMAS if sigmas is None else tuple(float(x) for x in sigmas.split(","))
    for arm in arms.split(","):
        th0 = torch.zeros(DIM[arm]).cuda()
        for sigma in sig:
            gen = torch.Generator().manual_seed(7000 + int(sigma * 1e6) % 100000)
            eps = torch.randn((POP[arm],) + DIM[arm], generator=gen).cuda()
            F, kfit, _ = es_batch(arm, th0, th0, eps, sigma)
            P = POP[arm]
            dF = (F[:P] - F[P:2 * P]).tolist()
            log(os.path.join(OUT, "floor.jsonl"), dict(arm=arm, sigma=sigma, dF=dF,
                                                       rms=(sum(x * x for x in dF) / P) ** 0.5,
                                                       f_centre=F[-1].item()))


def es_update(F, eps, sigma, P):
    """ES gradient g = mean_j G_j, G_j = (F+_j - F-_j) eps_j / (2 sigma), and the update (F6): a sign step of size
    sigma / 2 on the coordinates whose per-coordinate SNR |g| / SE_j(G_j) exceeds 2, zero elsewhere (no momentum,
    so a pure-noise gradient moves only the ~5% of coordinates that cross 2 SE by chance)."""
    dF = F[:P] - F[P:2 * P]
    G = dF.view((P,) + (1,) * (eps.dim() - 1)) * eps / (2 * sigma)
    g = G.mean(0)
    se = G.std(0) / P ** 0.5
    mask = (g.abs() > 2 * se).to(g.dtype)
    return g, se, -(sigma / 2) * torch.sign(g) * mask, dF


def init_theta(arm, init):
    """'base' = the init (dimuon_mfro); 'lr2' = ln c = ln 2; 'x<f>' = ln c = ln f (c1 only)."""
    if init == "base":
        return torch.zeros(DIM[arm])
    assert arm == "c1", init
    return torch.full(DIM[arm], math.log(2.0 if init == "lr2" else float(init[1:])))


def cmd_lrscan(mults="0.5,0.71,1,1.41,2"):
    """FIT-seed final KL of the base at lr x c (c1 arm at constant ln c), one batch: re-picks the base lr for a
    short horizon (ZO_T) only if c = 1 is not the best."""
    cs = [float(x) for x in mults.split(",")]
    kl = pop_kl_T("c1", torch.stack([torch.full((K,), math.log(c)) for c in cs]), FIT)
    log(os.path.join(OUT, "lrscan.jsonl"), dict(T=T_RUN, lr=LR, mults=cs, kl=kl.tolist(), f=kl.mean(1).tolist()))


def pop_kl_T(arm, thetas, seeds):
    tt = mg.Toy([s for _ in range(thetas.shape[0]) for s in seeds], B, LR, arm=arm, mode=MODE,
                a_=mg.g_namespace(N=T_RUN * B))
    kl = tt.kl(tt.run([thetas.to("cuda", tt.dt).repeat_interleave(len(seeds), 0)])[0])
    return kl.view(thetas.shape[0], len(seeds))


def cmd_es(tag, arm, sigma, steps, init="base"):
    require_layout_gate()
    sigma, steps, P = float(sigma), int(steps), POP[arm]
    path = os.path.join(OUT, f"es_{tag}.jsonl")
    theta0 = torch.zeros(DIM[arm])
    theta = init_theta(arm, init)
    theta = theta.cuda()
    ref = theta0.cuda()                                     # dimuon_mfro (tuned lr), a base copy inside every batch
    gen = torch.Generator().manual_seed(zlib.crc32(tag.encode()))
    ckpt = os.path.join(OUT, f"es_{tag}.ckpt.pt")
    start, f_init = 0, None
    if os.path.exists(ckpt):                                # resume (allocations are capped at 2 h)
        c = torch.load(ckpt)
        assert (c["arm"], c["sigma"], c["init"]) == (arm, sigma, init), "resume config mismatch"
        theta = c["theta"].cuda()
        gen.set_state(c["gen"])
        start, f_init = c["k"], c["f_init"]
        log(path, dict(kind="resume", mstep=start, theta=theta.tolist()))
    else:
        log(path, dict(kind="config", tag=tag, arm=arm, sigma=sigma, steps=steps, init=init, P=P, K=K,
                       update="snr-gated sign step sigma/2", T=T_RUN, lr_base=LR, fit=FIT, unseen=UNSEEN, B=B, lr=LR, mode=MODE,
                       n_cells=N_CELLS, theta0=theta.tolist(), argv=sys.argv))
    for k in range(start, steps + 1):
        t0 = time.time()
        last = k == steps                                    # final batch: no perturbation; the one unseen read
        eps = torch.randn((P,) + DIM[arm], generator=gen).cuda() if not last else torch.zeros((P,) + DIM[arm]).cuda()
        th = theta.clone()
        F, kfit, ev = es_batch(arm, th, ref, eps, sigma)
        kc = kfit[-1].tolist()
        if k == 0:
            f_init = kc
        if k == GATE_C_STEP:                                 # gate (c), FIT seeds only (F4, F5)
            th_init = init_theta(arm, init)
            moved = (th - th_init.cuda()).norm().item()
            m, se, d = paired(kc, f_init)
            verdict = "harm" if m > 2 * se else ("vacuous (theta did not move)" if moved == 0 else
                                                 ("pass" if m < 0 else "no decrease"))
            log(path, dict(kind="gate_c", mstep=k, moved=moved, fit_diff=m, fit_se=se, per_seed=d, verdict=verdict))
            if verdict == "harm":
                return
        if last:
            log(path, dict(kind="final", mstep=k, theta=th.tolist(), f_centre=F[-1].item(), kl_centre=kc,
                           unseen=ev))
            break
        g, se, delta, dF = es_update(F, eps, sigma, P)
        theta = theta + delta
        log(path, dict(kind="step", mstep=k + 1, f_centre=F[-1].item(), kl_centre=kc,
                       f_pop_mean=F[:2 * P].mean().item(), dF_abs_mean=dF.abs().mean().item(),
                       gnorm=g.norm().item(), g=g.tolist(), g_se=se.tolist(), n_active=int((delta != 0).sum()),
                       theta=theta.tolist(), sec=time.time() - t0))
        torch.save(dict(arm=arm, sigma=sigma, init=init, theta=theta.cpu(), gen=gen.get_state(), k=k + 1,
                        f_init=f_init), ckpt)
    torch.save(dict(tag=tag, arm=arm, init=init, theta=theta.cpu(), sigma=sigma, steps=steps),
               os.path.join(OUT, f"es_{tag}.pt"))


# ---- cross-check: truncated metagradient vs ES gradient vs realized objective -----------------------------------------
def trunc_grad(arm, theta, k_tr, T=None):
    """Truncated metagradient (ce_mgd.Toy.metagrad trunc=True, segments of k_tr steps) of the mean FIT-seed final KL,
    in fp32 arithmetic (prod casts are not differentiable), at theta (*DIM[arm])."""
    a_ = mg.g_namespace() if T is None else mg.g_namespace(N=T * B)
    tt = mg.Toy(list(FIT), B, LR_STAR, arm=arm, mode="fp32", a_=a_)
    f, _, g = tt.metagrad([theta.to("cuda", tt.dt)[None]], seg=k_tr, trunc=True)
    return f.item(), g[0][0]


def cmd_trgrowth(arm, ktrs="5,10,20"):
    """|g_trunc| at the init against K_tr (full horizon), to choose K_tr where the gradient stays bounded."""
    for k_tr in [int(x) for x in ktrs.split(",")]:
        t0 = time.time()
        f, g = trunc_grad(arm, torch.zeros(DIM[arm]), k_tr)
        log(os.path.join(OUT, "trgrowth.jsonl"), dict(arm=arm, k_tr=k_tr, f=f, gnorm=g.norm().item(), g=g.tolist(),
                                                      sec=time.time() - t0))


def cmd_xcheck(tag, mstep, k_tr, eps="0.03,0.1"):
    """At theta_m of ES run `tag` (m = 0: its init), the truncated metagradient g_tr and the ES estimate g_es made at
    theta_m (the step-(m+1) record). Reports cos(g_tr, g_es) and, along u = g / |g| for each, the predicted slope of
    the mean FIT KL (-|g_tr| along -u_tr; g_tr . u_es and -|g_es| along -u_es) against the realized central difference
    (f(theta - e u) - f(theta + e u)) / (2 e) in prod arithmetic (one batched run, all points in one layout)."""
    mstep, k_tr = int(mstep), int(k_tr)
    rows = _rows(f"es_{tag}.jsonl")
    arm = rows[0]["arm"]
    st = {r["mstep"]: r for r in rows if r["kind"] == "step"}
    theta = torch.tensor(rows[0]["theta0"] if mstep == 0 else st[mstep]["theta"])
    g_es = torch.tensor(st[mstep + 1]["g"])
    t0 = time.time()
    f_tr, g_tr = trunc_grad(arm, theta, k_tr)
    g_tr = g_tr.cpu().to(theta.dtype)
    sec = time.time() - t0
    u_tr, u_es = g_tr / g_tr.norm(), g_es / g_es.norm()
    es_ = [float(e) for e in eps.split(",")]
    pts = [theta]
    for e in es_:
        pts += [theta - e * u_tr, theta + e * u_tr, theta - e * u_es, theta + e * u_es]
    kl = pop_kl(arm, torch.stack(pts), FIT).mean(1).tolist()
    out = dict(tag=tag, arm=arm, mstep=mstep, k_tr=k_tr, sec_trunc=sec, f_fp32=f_tr, f_prod=kl[0],
               g_tr=g_tr.tolist(), g_es=g_es.tolist(), gnorm_tr=g_tr.norm().item(), gnorm_es=g_es.norm().item(),
               cos=(u_tr * u_es).sum().item(), fd=[])
    for i, e in enumerate(es_):
        fm_tr, fp_tr, fm_es, fp_es = kl[1 + 4 * i: 5 + 4 * i]
        out["fd"].append(dict(eps=e,
                              tr_slope_realized=(fp_tr - fm_tr) / (2 * e), tr_slope_pred=g_tr.norm().item(),
                              tr_decrease_realized=kl[0] - fm_tr, tr_decrease_pred=e * g_tr.norm().item(),
                              es_slope_realized=(fp_es - fm_es) / (2 * e), es_slope_pred_es=g_es.norm().item(),
                              es_slope_pred_tr=(g_tr * u_es).sum().item(),
                              es_decrease_realized=kl[0] - fm_es, es_decrease_pred=e * g_es.norm().item()))
    log(os.path.join(OUT, "xcheck.jsonl"), out)


# ---- summary -------------------------------------------------------------------------------------------------------------
def _rows(name):
    p = os.path.join(OUT, name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def cmd_summary():
    P_ = print
    allrows = [r for f in sorted(os.listdir(OUT)) if f.endswith(".jsonl") for r in _rows(f)]
    fps = sorted({r["fingerprint"] for r in allrows})
    if len(fps) > 1:
        raise SystemExit(f"mixed GPU fingerprints in {OUT}: {fps}")
    P_("# CE toy, training-level r-side bound by zeroth-order search (antithetic ES, common random numbers): sweep G")
    P_(f"# (m=128 a=1.5 beta=0.15 N=144000), B{B} T1125, base dimuon_mfro at lr* {LR_STAR} (linear decay), prod arithmetic")
    P_(f"# (fp16 Polar Express, bf16 momentum). K = {K} keypoints; FIT seeds {FIT}, UNSEEN seeds {UNSEEN}; pairs per")
    P_(f"# meta-step {POP}; SNR-gated sign step sigma/2. KL = held-out KL(p* || p) after step T on the fixed eval set.")
    P_("# Driver scripts/toy/lora_teacher_ce_zo.py; arms in scripts/toy/ce_mgd.py (c1, kdir); tests tests/test_ce_mgd.py.")
    P_(f"# Hardware fingerprint (every record): {fps[0] if fps else 'none'}")
    P_(PREREG)
    P_("\n## Timing")
    for r in _rows("timing.jsonl"):
        P_(f"  {r['arm']:5s} cells {r['cells']:4d} T{r['T']}: {r['sec']:.1f} s -> {r['proj_sec_T1125']:.0f} s at T1125, "
           f"peak {r['peak_mem_gb']:.1f} GB")
    P_("\n## Gate (a): every arm at init = dimuon_mfro (runner, step_compile off), UNSEEN seeds")
    for r in _rows("gate_a.jsonl"):
        P_("  runner " + " ".join(f"{v:.6f}" for v in r["runner"]))
        for k, v in r.items():
            if k.endswith("maxdiff"):
                P_(f"  {k}: {v:.2e}")
        P_(f"  live check: c1 ln c = 0.1 -> " + " ".join(f"{v:.6f}" for v in r["c1_lnc0.1"]) +
           "; kdir all 0.3 -> " + " ".join(f"{v:.6f}" for v in r["kdir_all0.3"]))
        P_(f"  PASS = {r['pass']}")
    P_("\n## Gate (d), first pass (superseded by the floor table below; layouts of 27 cells, different from the ES):")
    P_("## noise floor. Random perturbation sigma * eps (eps ~ N(0, I) in the metaparameters), paired vs")
    P_("##   base per seed; 'diff ± SE' over 3 seeds; F+ - F- = the ES signal (fit-seed mean of +eps minus -eps)")
    for r in _rows("gate_d.jsonl"):
        dd = " ".join(f"{x['m']:+.2e}±{x['se']:.1e}" for x in r["pert_vs_base"])
        P_(f"  {r['arm']:5s} sigma {r['sigma']:g} {r['which']:6s}: {dd}")
        P_(f"        |F+ - F-| " + " ".join(f"{abs(x):.2e}" for x in r["f_plus_minus"]) +
           f"; median paired SE {sorted(x['se'] for x in r['pert_vs_base'])[len(r['pert_vs_base']) // 2]:.1e}")
    P_("\n## Gate (a) in the ES layout (F1, F2): N_CELLS cells at the init, seeds tiled; position spread of equal seeds and")
    P_("##   |arm - base| at equal positions. cmd_es refuses to run unless this passed for its layout and fingerprint.")
    for r in _rows("gate_a_layout.jsonl"):
        P_(f"  {r['n_cells']} cells T{r.get('T', 1125)} lr {r.get('lr', LR_STAR)}: position spread {r['position_spread']}; |c1 - base| {r['maxdiff_c1_base']:.1e} "
           f"|kdir - base| {r['maxdiff_kdir_base']:.1e}; PASS = {r['pass']}")
    P_("\n## Gate (d) / F3: ES signal vs rounding-chaos floor at the init, in the ES layout. rms |F+ - F-| over the pairs;")
    P_("##   floor = delta 1e-6 (a non-smooth KL response); SNR = rms(sigma) / rms(floor); sigma with SNR < 3 is not run.")
    fl = {}
    for r in _rows("floor.jsonl"):
        fl[(r["arm"], r["sigma"])] = r["rms"]
    snr_ok = {}
    for (arm, sg), rms in sorted(fl.items()):
        flo = fl.get((arm, 1e-6))
        snr = rms / flo if flo else float("nan")
        if sg != 1e-6:
            snr_ok[(arm, sg)] = snr >= 3
        P_(f"  {arm:5s} sigma {sg:g}: rms |F+ - F-| {rms:.2e}" + ("" if sg == 1e-6 else f"  SNR {snr:.1f}"))
    P_("\n## Short-horizon lr check (FIT seeds, base at lr x c): picks the base lr for the T225 machinery gates")
    for r in _rows("lrscan.jsonl"):
        P_(f"  T{r['T']} lr {r['lr']}: " + " ".join(f"x{c:g}:{f:.6f}" for c, f in zip(r["mults"], r["f"])))
    P_("\n## ES runs (FIT seeds only until the final batch). f = FIT-mean final KL of theta_m (centre cells; every batch")
    P_("##   has the same composition, so f is comparable across m). realized decrease per meta-step = f(m) - f(m+1).")
    runs = {}
    for f in sorted(os.listdir(OUT)):
        if not (f.startswith("es_") and f.endswith(".jsonl")):
            continue
        rows = _rows(f)
        cfg = rows[0]
        steps = [r for r in rows if r["kind"] == "step"]
        fin = [r for r in rows if r["kind"] == "final"]
        gc = [r for r in rows if r["kind"] == "gate_c"]
        P_(f"  {cfg['tag']}: T{cfg.get('T', 1125)} lr {cfg['lr']} arm {cfg['arm']} sigma {cfg['sigma']} init {cfg['init']} pairs {cfg['P']}, "
           f"{len(steps)} meta-steps" + (f", {sum(r['sec'] for r in steps) / len(steps):.0f} s each" if steps else ""))
        fs = [r["f_centre"] for r in steps] + [r["f_centre"] for r in fin]
        if fs:
            P_("     f(m): " + " ".join(f"{m}:{v:.6f}" for m, v in enumerate(fs) if m % 5 == 0 or m == len(fs) - 1))
            dec = [fs[i] - fs[i + 1] for i in range(len(fs) - 1)]
            if dec:
                P_(f"     realized decrease per meta-step: mean {sum(dec) / len(dec):+.2e}, positive in {sum(d > 0 for d in dec)}"
                   f" of {len(dec)}; total f(0) - f(end) {fs[0] - fs[-1]:+.2e}")
            P_("     coords updated per step: " + " ".join(str(r["n_active"]) for r in steps))
        for r in gc:
            P_(f"     gate (c) m{r['mstep']}: moved {r['moved']:.3f}, f(5) - f(0) {r['fit_diff']:+.2e} ± {r['fit_se']:.1e} "
               f"-> {r['verdict']}")
        if fin:
            runs[cfg["tag"]] = (cfg, fin[-1])
    P_("\n## Final batch (last iterate): the one UNSEEN read, paired with the base copy in the same batch")
    bases = {tuple(r["unseen"]["kl_ref"]) for _, r in runs.values()}
    P_(f"  distinct base vectors across runs (same layout -> expect 1): {len(bases)}")
    for t, (c, r) in runs.items():
        u = r["unseen"]
        P_(f"  {t:14s} FIT f {r['f_centre']:.6f} | UNSEEN " + " ".join(f"{v:.6f}" for v in u["kl"]) +
           f" - base {u['diff']:+.6f} ± {u['se']:.6f}")
    # gate (b)
    lr2 = [(t, c, r) for t, (c, r) in runs.items() if c["init"] != "base"]
    if not lr2:
        P_("  gate (b): MISSING (no finished mistuned-start run)")
    for t, c, r in lr2:
        mlnc = sum(r["theta"]) / len(r["theta"])
        start = sum(c["theta0"]) / len(c["theta0"])
        u = r["unseen"]
        ok = mlnc <= start / 2 and u["diff"] <= 2 * u["se"]
        P_(f"  gate (b) {t} (T{c.get('T', 1125)}): mean ln c {mlnc:+.3f} (start {start:.3f}); UNSEEN - tuned base "
           f"{u['diff']:+.6f} ± {u['se']:.6f} -> {'PASS' if ok else 'FAIL'} (criterion: mean ln c <= start / 2 and "
           f"diff <= 2 SE)")
    # sigma selection on FIT (F4), then the reading
    pick = {}
    for arm in ("c1", "kdir"):
        cand = [(r["f_centre"], t) for t, (c, r) in runs.items()
                if c["arm"] == arm and c["init"] == "base" and c.get("T", 1125) == 1125
                and snr_ok.get((arm, c["sigma"]), False)]
        if cand:
            pick[arm] = min(cand)[1]
            P_(f"  sigma chosen on FIT for {arm}: {pick[arm]} (FIT f " + ", ".join(f"{t} {v:.6f}" for v, t in sorted(cand)) + ")")
        else:
            P_(f"  sigma for {arm}: MISSING (no finished init=base run with SNR >= 3)")
    if "c1" in pick and "kdir" in pick:
        rk, rc = runs[pick["kdir"]][1]["unseen"], runs[pick["c1"]][1]["unseen"]
        kv = rk["diff"] < -2 * rk["se"]
        cp = rc["diff"] < -2 * rc["se"]
        verdict = "R-value" if kv else ("R-out" if cp else "No-power")
        P_(f"  READING (addendum 3): g_KDIR = {pick['kdir']} - base {rk['diff']:+.6f} ± {rk['se']:.6f}; "
           f"g_C1 = {pick['c1']} - base {rc['diff']:+.6f} ± {rc['se']:.6f} -> {verdict}")
        m, se, d = paired(rk["kl"], rc["kl"])
        P_(f"  secondary: {pick['kdir']} - {pick['c1']} (UNSEEN, paired): {m:+.6f} ± {se:.6f} (per seed " +
           " ".join(f"{x:+.6f}" for x in d) + ")")
    else:
        P_("  READING: MISSING (needs a chosen sigma for both c1 and kdir)")
    P_("\n## Learned schedules (last iterate), per keypoint k = 0..4 at t / (T - 1) = k / 4")
    for t, (c, r) in runs.items():
        th = r["theta"]
        if c["arm"] == "c1":
            P_(f"  {t}: c_k = " + " ".join(f"{math.exp(v):.3f}" for v in th))
        else:
            for i, nm in enumerate(("gamma_A", "delta_A", "gamma_B", "delta_B")):
                P_(f"  {t}: {nm}(t) = " + " ".join(f"{row[i]:+.3f}" for row in th))
    P_("\n## Truncated-metagradient cross-check (fp32 gradient of the FIT-mean final KL, segments of K_tr steps, final")
    P_("##   adjoint carried unchanged; realized slopes = central differences in prod arithmetic, one batch per row)")
    for r in _rows("trgrowth.jsonl"):
        P_(f"  growth {r['arm']:5s} K_tr {r['k_tr']:3d}: |g_tr| {r['gnorm']:.3e} ({r['sec']:.0f} s)")
    for r in _rows("xcheck.jsonl"):
        P_(f"  {r['tag']} m{r['mstep']} K_tr {r['k_tr']}: cos(g_tr, g_ES) {r['cos']:+.3f}; |g_tr| {r['gnorm_tr']:.2e} "
           f"|g_ES| {r['gnorm_es']:.2e}")
        for x in r["fd"]:
            P_(f"     eps {x['eps']:g}: along -g_tr decrease pred {x['tr_decrease_pred']:+.2e} realized "
               f"{x['tr_decrease_realized']:+.2e} (slope pred {x['tr_slope_pred']:+.2e} realized {x['tr_slope_realized']:+.2e}); "
               f"along -g_ES pred {x['es_decrease_pred']:+.2e} realized {x['es_decrease_realized']:+.2e} "
               f"(slope realized {x['es_slope_realized']:+.2e}, g_tr.u_ES {x['es_slope_pred_tr']:+.2e})")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    if cmd != "summary":
        setup()
    dict(time=cmd_time, equiv=cmd_equiv, layout=cmd_layout, floor=cmd_floor, lrscan=cmd_lrscan, trgrowth=cmd_trgrowth, xcheck=cmd_xcheck, noise=cmd_noise, es=cmd_es, 
         summary=cmd_summary)[cmd](*rest)
