"""Training-level oracle on the r side: metagradient descent (MGD) on K = 10 keypoint schedules of r x r transforms of
dimuon_mfro's directions, objective = final held-out KL, in the CE toy at the sweep-G setting (m=128 a=1.5 beta=0.15
N=144000, linear decay, lr* = dimuon_mfro's tuned lr from radius_runs_G.jsonl). Math, arms and the differentiable
re-implementation of the training run: scripts/toy/ce_mgd.py.

Arms: rside (X(t), Y(t) r x r per pair), C1 = scalar (c(t) per pair, an lr-schedule multiplier), C2 = dside (diagonal
x(t), y(t) per pair). Fit on seeds FIT (mean objective), evaluate the last MGD iterate on unseen seeds EVAL.

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_mgd.py fd {fp64|fp32} [T]   # sanity 1
    ... smooth                                       # sanity 2 (paper Def. 2 at the init, each arm)
    ... equiv                                        # sanity 4 (init = dimuon_mfro; functional = runner)
    ... metalr <arm> <meta_lr,...> <T> <steps>       # meta-lr tuning / sanity 3 (short horizon) + premise check
    ... fit <arm> <meta_lr> <steps> [T]              # main MGD run; writes OUT/<arm>_T<T>.pt and .jsonl
    ... evalfit <arm> [T]                            # learned schedule on EVAL seeds at lr*, lr*/sqrt2, lr*sqrt2
    ... summary > results/lora_teacher_ce/mgd_rside_summary.txt
"""
import json
import math
import os
import sys
import time

import torch

import ce_mgd as mg

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results",
                   "lora_teacher_ce")
OUT = os.path.join(RES, "mgd")
B, LR_STAR, K = 128, 0.55, 10          # lr*: dimuon_mfro B128 grid best in radius_runs_G.jsonl (0.3 / 1.0 both worse)
FIT, EVAL = (100, 101), (0, 1, 2)
ARMS = ("rside", "scalar", "dside", "svd")
SEG = 25

PREREG = """# Pre-registered reading (written in the driver before the main MGD runs; B128, T = 1125, last MGD iterate):
#   g_X = KL(arm X learned) - KL(dimuon_mfro), paired per EVAL seed (3 unseen seeds), same mode and hardware;
#   SE = sd of the 3 paired differences / sqrt(3).
#   (R-value)   r side has value iff g_rside - g_C1 < -2 SE(paired rside - C1 over the EVAL seeds).
#   (R-out)     r side ruled out (in this toy, within K=10 keypoint r x r schedules) iff g_rside - g_C1 >= -2 SE AND
#               g_C2 - g_C1 < -2 SE (the machinery finds gains beyond the scalar schedule on the d side).
#   (No-power)  g_rside - g_C1 >= -2 SE and g_C2 - g_C1 >= -2 SE -> 'no power beyond schedule'.
#   The fit-seed numbers are reported next to the EVAL ones; only EVAL enters the reading.
#   Size check: rside / dside learned at lr* are also evaluated at lr*/sqrt2 and lr*·sqrt2 (base too); a gain that
#   is matched by the base at one of those rates is an lr re-tuning artefact, not a shape effect."""


def setup():
    torch.backends.cuda.matmul.allow_tf32 = False
    os.makedirs(OUT, exist_ok=True)


def gpu():
    return torch.cuda.get_device_name(0)


def toy(arm, seeds, T=None, mode="fp32", lr_scale=1.0):
    a_ = mg.g_namespace() if T is None else mg.g_namespace(N=T * B)
    return mg.Toy(list(seeds), B, LR_STAR, arm=arm, mode=mode, a_=a_, lr_scale=lr_scale)


def log(path, rec):
    rec = dict(rec, gpu=gpu(), t=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def flat(ts):
    return torch.cat([t.reshape(-1).double() for t in ts])


# ---- sanity 1: metagradient vs central finite differences ---------------------------------------------------------
def cmd_fd(mode, T=50):
    T = int(T)
    for arm in ARMS:
        tt = toy(arm, FIT, T, mode)
        meta = mg.init_meta(arm, K, tt.a_.r, tt.dims, "cuda", tt.dt)
        gen = torch.Generator(device="cuda").manual_seed(7)
        # a random metaparameter point near the init (so off-identity entries matter), then directions
        z = [m + 0.05 * torch.randn(m.shape, generator=gen, device="cuda", dtype=tt.dt) for m in meta]
        t0 = time.time()
        f, _, g = tt.metagrad(z, seg=SEG)
        tg = time.time() - t0
        rows = []
        for k in range(3):
            u = [torch.randn(m.shape, generator=gen, device="cuda", dtype=tt.dt) for m in z]
            nu = flat(u).norm().item()
            u = [x / nu for x in u]
            gu = (flat(g) * flat(u)).sum().item()
            fds = []
            for eps in ((1e-2, 1e-3, 1e-4) if mode == "fp64" else (1e-1, 3e-2, 1e-2)):
                fp = tt.kl(tt.run([m + eps * x for m, x in zip(z, u)])[0]).mean().item()
                fm = tt.kl(tt.run([m - eps * x for m, x in zip(z, u)])[0]).mean().item()
                fd = (fp - fm) / (2 * eps)
                fds.append(dict(eps=eps, fd=fd, rel=abs(gu - fd) / max(abs(fd), 1e-300)))
            rows.append(dict(gu=gu, fds=fds))
        log(os.path.join(OUT, "sanity_fd.jsonl"), dict(arm=arm, mode=mode, T=T, f=f.item(), grad_sec=tg,
                                                       gnorm=flat(g).norm().item(), dirs=rows))


# ---- sanity 2: empirical metasmoothness (paper Def. 2) at the init ------------------------------------------------
def cmd_smooth(T=None):
    T = int(T) if T else None
    out = []
    for arm in ARMS:
        for h in (1e-2, 1e-3):
            # one cell per metaparameter point z0, z0 + h v, z0 + 2h v (same seed: same data and init)
            tt = toy(arm, (FIT[0],) * 3, T)
            meta = mg.init_meta(arm, K, tt.a_.r, tt.dims, "cuda", tt.dt, n_cfg=3)
            gen = torch.Generator(device="cuda").manual_seed(11)
            v = [torch.randn(m.shape[1:], generator=gen, device="cuda", dtype=tt.dt) for m in meta]
            for m, vv in zip(meta, v):
                m[1] += h * vv
                m[2] += 2 * h * vv
            st, _, _ = tt.run(meta)
            fac = [torch.cat([p[j].reshape(-1) for p in st[:4]]) for j in range(3)]
            mer = [torch.cat([(st[2][j] @ st[0][j]).reshape(-1), (st[3][j] @ st[1][j]).reshape(-1)]) for j in range(3)]
            kl = tt.kl(st).tolist()
            rec = dict(arm=arm, h=h, T=tt.T, S_factors=mg.metasmoothness(*fac, h), S_merged=mg.metasmoothness(*mer, h),
                       kl=kl, Def1=((kl[2] - kl[1]) - (kl[1] - kl[0])) / h ** 2)
            log(os.path.join(OUT, "sanity_smooth.jsonl"), rec)
            out.append(rec)


# ---- sanity 4: X = Y = I reproduces dimuon_mfro -------------------------------------------------------------------
def cmd_equiv():
    import lora_teacher_ce_batched as lb
    a_ = mg.g_namespace()
    cells = [lb.cell_namespace(a_, opt="dimuon_mfro", B=B, lr=LR_STAR, seed=s, beta1=None, step_compile=False)
             for s in EVAL]
    runner = [r["final"] for r in lb.run_batch(cells)]
    res = dict(runner_prod=runner)
    for mode in ("prod", "fp32"):
        for arm in ("base",) + ARMS:
            tt = toy(arm, EVAL, None, mode)
            st, _, _ = tt.run(mg.init_meta(arm, K, tt.a_.r, tt.dims, "cuda", tt.dt))
            res[f"{mode}_{arm}"] = tt.kl(st).tolist()
    G = {}
    for l in open(os.path.join(RES, "radius_runs_G.jsonl")):
        r = json.loads(l)
        if r["opt"] == "dimuon_mfro" and r["B"] == B and r["lr"] == LR_STAR:
            G[r["seed"]] = r["final"]
    res["G_record"] = [G[s] for s in EVAL]
    res["maxdiff_prod_vs_runner"] = max(abs(a - b) for arm in ("base",) + ARMS
                                        for a, b in zip(res[f"prod_{arm}"], runner))
    res["maxdiff_fp32_init_vs_fp32_base"] = max(abs(a - b) for arm in ARMS
                                                for a, b in zip(res[f"fp32_{arm}"], res["fp32_base"]))
    log(os.path.join(OUT, "sanity_equiv.jsonl"), res)


# ---- MGD -------------------------------------------------------------------------------------------------------------
def mgd(arm, meta_lr, steps, T, tag, eval_every=0, eval_seeds=EVAL):
    tt = toy(arm, FIT, T)
    meta = [m.requires_grad_() for m in mg.init_meta(arm, K, tt.a_.r, tt.dims, "cuda", tt.dt)]
    opt = torch.optim.Adam(meta, lr=meta_lr)
    path = os.path.join(OUT, f"{tag}.jsonl")
    ev = toy(arm, eval_seeds, T) if eval_every else None
    hist = []
    for k in range(steps + 1):
        t0 = time.time()
        f, kls, g = tt.metagrad([m.detach() for m in meta], seg=SEG)
        rec = dict(arm=arm, meta_lr=meta_lr, T=tt.T, mstep=k, f=f.item(), kl_fit=kls.tolist(),
                   gnorm=flat(g).norm().item(), sec=time.time() - t0)
        if ev is not None and (k % eval_every == 0 or k == steps):
            rec["kl_eval"] = ev.kl(ev.run([m.detach() for m in meta])[0]).tolist()
        log(path, rec)
        hist.append(rec)
        if k == steps:
            break
        for m, gm in zip(meta, g):
            m.grad = gm
        opt.step()
        if k % 5 == 4 or k == steps - 1:
            torch.save(dict(arm=arm, meta=[m.detach().cpu() for m in meta], mstep=k + 1, meta_lr=meta_lr, T=tt.T),
                       os.path.join(OUT, f"{tag}.pt"))
    torch.save(dict(arm=arm, meta=[m.detach().cpu() for m in meta], mstep=steps, meta_lr=meta_lr, T=tt.T),
               os.path.join(OUT, f"{tag}.pt"))
    return hist


def cmd_metalr(arm, lrs, T, steps):
    for lr in [float(x) for x in lrs.split(",")]:
        mgd(arm, lr, int(steps), int(T), f"metalr_{arm}_T{T}_lr{lr:g}", eval_every=int(steps))
        # premise check: learned schedule vs dimuon_mfro on held-out seeds at this horizon
        d = torch.load(os.path.join(OUT, f"metalr_{arm}_T{T}_lr{lr:g}.pt"))
        base = toy("base", EVAL, int(T))
        kb = base.kl(base.run([])[0]).tolist()
        log(os.path.join(OUT, f"metalr_{arm}_T{T}_lr{lr:g}.jsonl"), dict(arm=arm, meta_lr=lr, T=int(T), kind="premise",
                                                                          kl_base_eval=kb))


def cmd_fit(arm, meta_lr, steps, T=None):
    T = int(T) if T else mg.g_namespace().N // B
    mgd(arm, float(meta_lr), int(steps), T, f"fit_{arm}_T{T}", eval_every=10)


def cmd_evalfit(arm, T=None):
    """The last MGD iterate on EVAL and FIT seeds, fp32 (the objective's arithmetic) and prod (fp16 Polar Express,
    bf16 momentum); base at the same rates. lr_scale 1 for every arm; also 1/sqrt2 and sqrt2 for rside / dside."""
    T = int(T) if T else mg.g_namespace().N // B
    d = torch.load(os.path.join(OUT, f"fit_{arm}_T{T}.pt"))
    scales = (1.0, 2 ** -0.5, 2 ** 0.5) if arm in ("rside", "dside", "svd") else (1.0,)
    for mode in ("fp32", "prod"):
        for sc in scales:
            for seeds, name in ((EVAL, "eval"), (FIT, "fit")):
                tt = toy(arm, seeds, T, mode, lr_scale=sc)
                meta = [m.to("cuda", tt.dt) for m in d["meta"]]
                kl = tt.kl(tt.run(meta)[0]).tolist()
                bb = toy("base", seeds, T, mode, lr_scale=sc)
                kb = bb.kl(bb.run([])[0]).tolist()
                log(os.path.join(OUT, f"evalfit_{arm}_T{T}.jsonl"), dict(arm=arm, mode=mode, lr_scale=sc, seeds=list(seeds),
                                                                         which=name, kl=kl, kl_base=kb, mstep=d["mstep"]))


def cmd_growth(arm, Ts="5,10,15,20,30,50", detach="0"):
    """Diagnostic: metagradient size against the horizon T (init, fit seeds), exact or with the DiMuon directions
    detached in the backward (detach=1); plus a macroscopic central difference along the normalised gradient."""
    for T in [int(x) for x in Ts.split(",")]:
        a_ = mg.g_namespace(N=T * B)
        tt = mg.Toy(list(FIT), B, LR_STAR, arm=arm, mode="fp32", a_=a_, detach_dirs=detach == "1")
        z = mg.init_meta(arm, K, tt.a_.r, tt.dims, "cuda", tt.dt)
        f, _, g = tt.metagrad(z, seg=SEG)
        gn = flat(g).norm().item()
        u = [x / gn for x in g]
        fds = {}
        for eps in (0.1, 0.03, 0.01):
            fp = tt.kl(tt.run([m + eps * x for m, x in zip(z, u)])[0]).mean().item()
            fm = tt.kl(tt.run([m - eps * x for m, x in zip(z, u)])[0]).mean().item()
            fds[eps] = (fp - fm) / (2 * eps)
        log(os.path.join(OUT, "growth.jsonl"), dict(arm=arm, T=T, detach=detach == "1", f=f.item(), gnorm=gn,
                                                    fd_along_g=fds))


def _rows(name):
    p = os.path.join(OUT, name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def _paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    m = sum(d) / n
    se = (sum((x - m) ** 2 for x in d) / (n - 1)) ** 0.5 / n ** 0.5 if n > 1 else float("nan")
    return m, se, d


def describe_meta(arm, meta):
    """Per pair and keypoint: rside -> polar X_k = U_k P_k: dist from I ||X - I||_F / sqrt r, rotation ||U - I||_F /
    sqrt r, scale tr P / r, anisotropy ||P / (tr P / r) - I||_F / sqrt r (same for Y); dside -> mean and sd over
    coordinates of ln x, ln y; scalar -> c_k."""
    lines = []
    if arm == "scalar":
        for k in range(2):
            lines.append(f"  pair {k + 1} c_k: " + " ".join(f"{v:.3f}" for v in meta[k][0].tolist()))
        return lines
    for k in range(2):
        for side, Z in (("X (A side)", meta[2 * k][0]), ("Y (B side)", meta[2 * k + 1][0])):
            Z = Z.double()
            if arm == "rside":
                r = Z.shape[-1]
                eye = torch.eye(r, dtype=Z.dtype)
                Uu, S, Vh = torch.linalg.svd(Z)
                U = Uu @ Vh
                P = Vh.mT @ torch.diag_embed(S) @ Vh
                sc = P.diagonal(dim1=-2, dim2=-1).sum(-1) / r
                cols = dict(dist=(Z - eye).flatten(1).norm(dim=1) / r ** 0.5,
                            rot=(U - eye).flatten(1).norm(dim=1) / r ** 0.5, scale=sc,
                            aniso=(P / sc[:, None, None] - eye).flatten(1).norm(dim=1) / r ** 0.5)
            else:
                lz = Z.clamp_min(1e-12).log()
                cols = {"mean ln": lz.mean(1), "sd ln": lz.std(1), "min": Z.min(1).values}
            lines.append(f"  pair {k + 1} {side}: " + "; ".join(
                f"{nm} " + " ".join(f"{v:.3f}" for v in val.tolist()) for nm, val in cols.items()))
    return lines


def cmd_summary(T=None):
    T = int(T) if T else mg.g_namespace().N // B
    P = print
    P(f"# CE toy, training-level oracle by metagradient descent: sweep G setting (m=128 a=1.5 beta=0.15 N=144000),")
    P(f"# B{B} T{T}, dimuon_mfro at lr* = {LR_STAR} (linear decay), K = {K} keypoints; fit seeds {FIT}, eval seeds {EVAL}.")
    P("# Driver scripts/toy/lora_teacher_ce_mgd.py, math scripts/toy/ce_mgd.py, tests tests/test_ce_mgd.py.")
    P("# KL = held-out KL(p* || p) after step T (ce.evaluate). fp32 = Polar Express and momentum in fp32 (the objective MGD")
    P("# differentiates); prod = fp16 Polar Express, bf16 momentum (production DiMuon defaults; forward only).")
    P(PREREG)
    P("\n## Sanity 4: init = dimuon_mfro")
    for r in _rows("sanity_equiv.jsonl"):
        P(f"gpu {r['gpu']}")
        for k in ("runner_prod", "prod_base", "fp32_base", "G_record"):
            P(f"  {k:12s} " + " ".join(f"{v:.6f}" for v in r[k]))
        P(f"  max |prod functional (base and every arm at init) - runner| = {r['maxdiff_prod_vs_runner']:.2e}")
        P(f"  max |fp32 arm at init - fp32 base| = {r['maxdiff_fp32_init_vs_fp32_base']:.2e}")
    P("\n## Sanity 1: metagradient vs central finite differences (3 random unit directions, z = init + 0.05 noise)")
    for r in _rows("sanity_fd.jsonl"):
        P(f"  -- T {r['T']}")
        best = [min(f["rel"] for f in d["fds"]) for d in r["dirs"]]
        P(f"  {r['arm']:6s} {r['mode']}: f {r['f']:.6f} |g| {r['gnorm']:.3e} grad {r['grad_sec']:.1f}s; per dir g.u / fd(eps) rel:")
        for d in r["dirs"]:
            P(f"     g.u {d['gu']:+.5e}  " + "  ".join(f"eps {f['eps']:g}: {f['fd']:+.5e} ({f['rel']:.1e})" for f in d["fds"]))
        P(f"     best rel error per dir: " + " ".join(f"{b:.1e}" for b in best))
    P("\n## Sanity 2: empirical metasmoothness (paper Def. 2) at the init, one fit seed, full horizon")
    P("  S_factors over (A1, A2, B1, B2) entries, S_merged over (B1 A1, B2 A2) entries; Def1 = second difference of KL / h^2")
    seen = set()
    for r in _rows("sanity_smooth.jsonl"):
        if (r["arm"], r["h"], r["T"]) in seen:     # reruns are bit-identical (deterministic); print once
            continue
        seen.add((r["arm"], r["h"], r["T"]))
        P(f"  {r['arm']:6s} h {r['h']:g}: S_factors {r['S_factors']:+.3f}  S_merged {r['S_merged']:+.3f}  "
          f"KL(z0, z0+hv, z0+2hv) " + " ".join(f"{v:.7f}" for v in r["kl"]) + f"  Def1 {r['Def1']:+.3e}")
    P("\n## Diagnostic: metagradient size against the horizon T (init, fit seeds, fp32)")
    P("  |g| = norm of the metagradient; fd(eps) = central difference of the mean fit KL along g / |g| at step eps.")
    P("  A gradient that predicts macroscopic changes has fd(eps) ~ +|g| for eps 0.01-0.1.")
    P("  exact = full backward; det = DiMuon directions (momentum, conditioners, Polar Express) held constant in the backward")
    for r in sorted(_rows("growth.jsonl"), key=lambda r: (r["arm"], r["detach"], r["T"])):
        P(f"  {r['arm']:6s} {'det  ' if r['detach'] else 'exact'} T {r['T']:4d}: |g| {r['gnorm']:.3e}  fd(0.1/0.03/0.01) " +
          " ".join(f"{v:+.2e}" for v in r["fd_along_g"].values()))
    P("\n## Sanity 3 + premise: short-horizon meta-runs (meta-lr tuning)")
    for f in sorted(os.listdir(OUT)):
        if f.startswith("metalr_") and f.endswith(".jsonl"):
            rows = _rows(f)
            ms = [r for r in rows if "mstep" in r]
            prem = [r for r in rows if r.get("kind") == "premise"]
            if not ms:
                continue
            last = ms[-1]
            line = f"  {f[:-6]}: f {ms[0]['f']:.6f} -> {last['f']:.6f} over {last['mstep']} meta-steps (min {min(r['f'] for r in ms):.6f})"
            if prem and "kl_eval" in last:
                m, se, _ = _paired(last["kl_eval"], prem[-1]["kl_base_eval"])
                line += f"; eval seeds learned - base {m:+.6f} ± {se:.6f}"
            P(line)
    P(f"\n## Main: MGD at T{T}")
    res = {}
    for arm in ARMS:
        ms = [r for r in _rows(f"fit_{arm}_T{T}.jsonl") if "mstep" in r]
        if not ms:
            continue
        P(f"  {arm}: meta lr {ms[0]['meta_lr']:g}, f(fit) {ms[0]['f']:.6f} -> {ms[-1]['f']:.6f} over {ms[-1]['mstep']} "
          f"meta-steps; {sum(r['sec'] for r in ms) / len(ms):.0f} s per meta-step")
        P("     eval-seed mean KL by meta-step: " + " ".join(f"{r['mstep']}:{sum(r['kl_eval']) / 3:.6f}" for r in ms
                                                        if "kl_eval" in r))
        res[arm] = _rows(f"evalfit_{arm}_T{T}.jsonl")
    for mode in ("fp32", "prod"):
        P(f"\n### Learned schedule (last iterate) vs dimuon_mfro, {mode}")
        g = {}
        for arm, rows in res.items():
            for r in rows:
                if r["mode"] != mode:
                    continue
                m, se, d = _paired(r["kl"], r["kl_base"])
                P(f"  {arm:6s} lr x{r['lr_scale']:.3f} {r['which']:4s}: learned " + " ".join(f"{v:.6f}" for v in r["kl"]) +
                  f" | base " + " ".join(f"{v:.6f}" for v in r["kl_base"]) + f" | diff {m:+.6f} ± {se:.6f}")
                if r["which"] == "eval" and r["lr_scale"] == 1.0:
                    g[arm] = (r["kl"], r["kl_base"])
        if "scalar" in g:
            for arm in ("rside", "dside"):
                if arm in g:
                    m, se, d = _paired(g[arm][0], g["scalar"][0])
                    P(f"  {arm} - C1 (eval, paired): {m:+.6f} ± {se:.6f}  (per seed " + " ".join(f"{x:+.6f}" for x in d) + ")")
    P("\n## Learned metaparameters (last iterate), per keypoint k = 0..9")
    for arm in ARMS:
        p = os.path.join(OUT, f"fit_{arm}_T{T}.pt")
        if os.path.exists(p):
            d = torch.load(p)
            P(f" {arm} (meta-step {d['mstep']}):")
            for line in describe_meta(arm, d["meta"]):
                P(line)


if __name__ == "__main__":
    setup()
    cmd, *rest = sys.argv[1:]
    dict(fd=cmd_fd, smooth=cmd_smooth, equiv=cmd_equiv, metalr=cmd_metalr, fit=cmd_fit, evalfit=cmd_evalfit,
         summary=cmd_summary, growth=cmd_growth)[cmd](*rest)
