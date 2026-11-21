"""CE LoRA toy: output-side curvature as a knob. Does matching the LLM's S_out spectrum fix gamma_B / p_B / s_pi?

S_out = E[δδᵀ] with labels sampled from the model (the dense K-FAC output factor): LLM = sigma_curvature.py part 4
(lam_B per matrix, results/sigma_curvature/wsd_b128/task_*/p4_*.npz); toy = E[diag p - p pᵀ] (m2, logits) and
W2ᵀ E[diag p - p pᵀ] W2 (m1, hidden), lora_teacher_ce_batched sigcurv probe pp_B / cmd_gamma0_ab.

Spectrum statistics of the sorted eigenvalues λ_(1) ≥ ... ≥ λ_(d) (d = d_out; negatives clipped to 0):
  alpha  = -(OLS slope of log λ_(j) on log j) over j = 1 .. ceil(d/4)   (power-law decay of the head)
  PR/d   = (Σλ)² / (d Σλ²)                                             (participation ratio / d_out)
  top1   = λ_(1) / Σλ

Commands
  llm_spec <out.json>                 LLM stats per module type (median over layers and tasks) per step, + gamma_B
  screen <out.json> <spec>...         CPU, init only (B = 0): toy S_out stats of m1 / m2 and gamma_A / gamma_B
                                      (gamma0_ab definitions, same generator), spec = harden knobmap spec 'name:k=v,...'
  knobmap <out_dir> [seeds=..] <spec>...  = lora_teacher_ce_harden knobmap with V accepted as an integer knob
                                      (Blackwell only; the shared driver is used unchanged)
  report <out.txt>                    outcurv_summary.txt: spectrum table (LLM vs toy at init / mid-run / end), the
                                      knob -> observable rows (knobmap_report format), checks

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_outcurv.py screen results/lora_teacher_ce/outcurv/screen.json G bs0.5:base_scale=0.5
"""
import glob
import json
import math
import os
import sys

import numpy as np

import lora_teacher_ce_harden as hd

hd.INT_KNOBS = tuple(hd.INT_KNOBS) + ("V",)     # process-local: V is a class count (int); shared driver unchanged

RES = hd.RES
ROOT = os.path.dirname(os.path.dirname(RES))
LLM_P4 = os.path.join(ROOT, "results", "sigma_curvature", "wsd_b128")
LLM_NAMES = os.path.join(LLM_P4, "task_0", "llm_t0_s112_step112.npz")
LLM_LAM_FLOOR = 1e-6           # sigma_curvature.LAM_FLOOR (part 4 gamma fits)
TOY_LAM_FLOOR = 1e-7           # toy_llm_scorecard.TOY_PP_FLOOR
OC_DIR = os.path.join(RES, "outcurv")
OC_S3 = os.path.join(RES, "outcurv_s3")
G_S3 = os.path.join(RES, "knobmap_s3")
TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def spec_stats(lam):
    """(alpha, PR/d, top1) of an eigenvalue list (definitions in the module docstring)."""
    lam = np.clip(np.sort(np.asarray(lam, dtype=np.float64))[::-1], 0, None)
    d, s = lam.size, lam.sum()
    k = max(4, math.ceil(d / 4))
    j = np.arange(1, k + 1)
    keep = lam[:k] > 0
    alpha = -np.polyfit(np.log(j[keep]), np.log(lam[:k][keep]), 1)[0]
    return dict(alpha=float(alpha), pr_d=float(s ** 2 / (lam ** 2).sum() / d), top1=float(lam[0] / s), d=int(d))


def _fit_gamma(lam, g, floor):
    lam, g = np.asarray(lam, float), np.asarray(g, float)
    m = (lam > floor * lam.max()) & (g > 0)
    return hd._ols(np.log(lam[m]), np.log(g[m]))


def cmd_llm_spec(out):
    names = list(np.load(LLM_NAMES)["names"])
    types = [n.split(".")[-1].split("[")[0] for n in names]
    rows = {}
    for f in sorted(glob.glob(os.path.join(LLM_P4, "task_*", "p4_*.npz"))):
        step = int(f.rsplit("step", 1)[1].split(".")[0])
        z = np.load(f)
        for i, t in enumerate(types):
            st = spec_stats(z[f"{i}/lam_B"])
            st["gammaB"] = _fit_gamma(z[f"{i}/lam_B"], z[f"{i}/g_B"], LLM_LAM_FLOOR)
            rows.setdefault(str(step), {}).setdefault(t, []).append(st)
            rows[str(step)].setdefault("all", []).append(st)
    med = {s: {t: {k: float(np.median([x[k] for x in v])) for k in ("alpha", "pr_d", "top1", "gammaB", "d")}
               | dict(n=len(v)) for t, v in by.items()} for s, by in rows.items()}
    json.dump(dict(src=os.path.relpath(LLM_P4, ROOT), lam_floor_gamma=LLM_LAM_FLOOR, median=med), open(out, "w"),
              indent=1)
    for s in sorted(med, key=int):
        for t in TYPES + ("all",):
            v = med[s][t]
            print(f"step {s:>5s} {t:10s} d {v['d']:5.0f} alpha {v['alpha']:.2f} PR/d {v['pr_d']:.4f} "
                  f"top1 {v['top1']:.3f} gammaB {v['gammaB']:+.2f} (n {v['n']})")


def cmd_screen(out, specs, n=65536):
    """Init-only screen (CPU): cmd_gamma0_ab's merged-weight population gradient and S_out (same generator 123, same
    n), plus the S_out spectrum statistics of m1 and m2 and the initial KL on the held-out set."""
    import torch
    import ce_mgd as mg
    import lora_teacher_ce as ce
    res = []
    for spec in specs:
        name, over, _ = hd.parse_km_spec(spec)
        a_ = mg.g_namespace(n_eval=4096, **over)
        pb = ce.make_problem(a_, "cpu")
        W1, W2 = pb["W1"].clone().requires_grad_(True), pb["W2"].clone().requires_grad_(True)
        g = torch.Generator().manual_seed(123)
        acc, H, ent, kl = [0, 0], 0, 0.0, 0.0
        for _ in range(n // 16384):
            x, p = ce.sample(pb, a_, 16384, g, "cpu")
            h = x @ W1.T
            lq = torch.log_softmax(h @ W2.T + pb["b"], -1)
            L = -(p * lq).sum() / n
            for i, gg in enumerate(torch.autograd.grad(L, [W1, W2])):
                acc[i] = acc[i] + gg
            qd = lq.detach().exp().double()
            H = H + (torch.diag(qd.sum(0)) - qd.T @ qd) / n
            pd = p.double()
            ent += float(-(pd * torch.log(pd.clamp_min(1e-300))).sum()) / n
            kl += float((pd * (torch.log(pd.clamp_min(1e-300)) - lq.detach().double())).sum()) / n
        W2d = W2.detach().double()
        Sx = (pb["Vx"] * pb["sq"] ** 2) @ pb["Vx"].T
        Sh = W1.detach() @ Sx @ W1.detach().T
        o = dict(setting=name, over=over, n=n, teacher_entropy=ent, kl0=kl, top1_p_mean=None)
        for nm, G, Sin, Sout in (("m1", acc[0].double(), Sx.double(), W2d.T @ H @ W2d),
                                 ("m2", acc[1].double(), Sh.double(), H)):
            la, Ea = torch.linalg.eigh(0.5 * (Sin + Sin.T))
            lb, Eb = torch.linalg.eigh(0.5 * (Sout + Sout.T))
            o[f"gammaA_{nm}"] = _fit_gamma(la.numpy(), ((G @ Ea) ** 2).sum(0).numpy(), TOY_LAM_FLOOR)
            o[f"gammaB_{nm}"] = _fit_gamma(lb.numpy(), ((Eb.T @ G) ** 2).sum(1).numpy(), TOY_LAM_FLOOR)
            o[f"spec_{nm}"] = spec_stats(lb.numpy())
        res.append(o)
        print(json.dumps(o), flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(dict(n=n, rows=res), open(out, "w"), indent=1)


def cmd_knobmap(out_dir, rest):
    sd = next((tuple(int(x) for x in a.split("=")[1].split(",")) for a in rest if a.startswith("seeds=")), (0,))
    hd.cmd_knobmap(out_dir, [a for a in rest if not a.startswith("seeds=")], sd)


def probe_spec(rec, fracs=(0.5, 1.0)):
    """Trained-state S_out stats from a km_probe record: median over probe cells (nys_mfro, dimuon_mfro x seeds) of
    spec_stats(pp_B lam) per module (m1, mL) at the sigcurv step nearest each frac."""
    out = {}
    for r in rec["runs"]:
        if r["final"] is None:
            continue
        L = r["knobs"].get("n_layers") or 2
        sc_ = [p for p in r["probes"] if p.get("kind") == "sigcurv"]
        for f in fracs:
            p = min(sc_, key=lambda p: abs(p["frac"] - f))
            for m in ("m1", f"m{L}"):
                out.setdefault((f, m), []).append(spec_stats(p[m]["pp_B"]["lam"]))
    return {k: {s: float(np.median([x[s] for x in v])) for s in ("alpha", "pr_d", "top1", "d")} for k, v in out.items()}


def shape_dist(st, ref):
    """|Δ alpha| + |ln(PR/d ratio)| + |ln(top1 ratio)| of a toy spectrum against a reference (LLM) spectrum."""
    return abs(st["alpha"] - ref["alpha"]) + abs(math.log(st["pr_d"] / ref["pr_d"])) + abs(math.log(st["top1"] / ref["top1"]))


def _fmt(st):
    return f"{st['alpha']:5.2f} {st['pr_d']:7.4f} {st['top1']:6.3f}"


def cmd_report(out):
    import io
    import contextlib
    llm = json.load(open(os.path.join(OC_DIR, "llm_spec.json")))["median"]
    scr = json.load(open(os.path.join(OC_DIR, "screen.json")))["rows"]
    L = ["# CE LoRA toy: output-side curvature knob (scripts/toy/lora_teacher_ce_outcurv.py report)",
         "# S_out = E[δδᵀ], labels sampled from the model. Stats of its sorted eigenvalues λ_(j), d = d_out:",
         "#   alpha = -slope of log λ_(j) on log j over j <= d/4; PR/d = (Σλ)²/(d Σλ²); top1 = λ_(1)/Σλ.",
         "#   gammaB = slope of log ||G_B v_j||² on log λ_j (LLM: held-out true-label gradient, λ > 1e-6 λ_max;"
         " toy init: population gradient, λ > 1e-7 λ_max).",
         "",
         "## 1. LLM S_out (Llama-3.2-1B OpenMath r256, mfro WSD50 B128 trajectory, 3 tasks x 16 layers; median)",
         f"  {'type':10s} {'d_out':>5s} | step 562: {'alpha':>5s} {'PR/d':>7s} {'top1':>6s} gammaB | step 1125:"
         f" {'alpha':>5s} {'PR/d':>7s} {'top1':>6s} gammaB"]
    for t in TYPES + ("all",):
        a, b = llm["562"][t], llm["1125"][t]
        L.append(f"  {t:10s} {a['d']:5.0f} |          {_fmt(a)}  {a['gammaB']:+.2f} |           {_fmt(b)}  "
                 f"{b['gammaB']:+.2f}")
    from scipy.stats import spearmanr
    names = list(np.load(LLM_NAMES)["names"])
    cors = []
    for f in sorted(glob.glob(os.path.join(LLM_P4, "task_*", "p4_*step1125.npz"))):
        z = np.load(f)
        st = [spec_stats(z[f"{i}/lam_B"]) for i in range(len(names))]
        gb = [_fit_gamma(z[f"{i}/lam_B"], z[f"{i}/g_B"], LLM_LAM_FLOOR) for i in range(len(names))]
        cors.append([spearmanr([s[k] for s in st], gb)[0] for k in ("alpha", "pr_d", "top1")])
    c = np.mean(cors, 0)
    L.append(f"  within the LLM (112 matrices, step 1125, mean over 3 tasks): Spearman(gammaB, alpha) {c[0]:+.2f}, "
             f"(gammaB, PR/d) {c[1]:+.2f}, (gammaB, top1) {c[2]:+.2f}")
    L += ["", "## 2. Toy S_out at the init (CPU screen, B = 0; m1 output = hidden h, d_h 256; m2 output = logits, d = V)",
          f"  {'setting':12s} {'KL0':>6s} {'H(p*)':>6s} | m1: {'alpha':>5s} {'PR/d':>7s} {'top1':>6s} gB    gA   |"
          f" m2: {'alpha':>5s} {'PR/d':>7s} {'top1':>6s} gB    gA   | dist (mean m1,m2) to LLM all / o+down / q+k"]
    ref = {k: llm["1125"][k] for k in ("all", "o_proj", "down_proj", "q_proj", "k_proj")}
    mean = lambda a, b: {s: 0.5 * (a[s] + b[s]) for s in ("alpha", "pr_d", "top1")}
    refs = (ref["all"], mean(ref["o_proj"], ref["down_proj"]), mean(ref["q_proj"], ref["k_proj"]))
    for r in scr:
        L.append(f"  {r['setting']:12s} {r['kl0']:6.3f} {r['teacher_entropy']:6.3f} |     {_fmt(r['spec_m1'])} "
                 f"{r['gammaB_m1']:+.2f} {r['gammaA_m1']:+.2f} |     {_fmt(r['spec_m2'])} {r['gammaB_m2']:+.2f} "
                 f"{r['gammaA_m2']:+.2f} | " + " / ".join(
                     f"{0.5 * (shape_dist(r['spec_m1'], x) + shape_dist(r['spec_m2'], x)):.2f}" for x in refs))
    data = {}
    for d, keep in ((os.path.join(RES, "knobmap"), ("G", "z0.5", "z1.5", "tau4", "oe3")), (G_S3, ("G",)),
                    (OC_DIR, None), (OC_S3, None)):
        if os.path.isdir(d):
            for n, v in hd.km_load([d]).items():
                if keep is None or n in keep:
                    data[(n, os.path.basename(d))] = v
    L += ["", "## 3. Toy S_out in training and the output-side observables (probe cells nys_mfro + dimuon_mfro at their"
          " tuned linear lr. Spectrum: median over cells at t/T 0.5. Observables as knobmap_report: median over the two"
          " opts and modules m1, mL at t/T 1; s_pi: median over factor sides. knobmap = earlier 1-seed screen records)",
          f"  {'setting (record dir)':26s} | m1: {'alpha':>5s} {'PR/d':>7s} {'top1':>6s} | m2: {'alpha':>5s} {'PR/d':>7s}"
          f" {'top1':>6s} | dist | gammaB    pB  s_pi | gammaA    pA | rho_end",
          f"  {'LLM, all 112 (step 1125)':26s} |     {_fmt(ref['all'])} |     {'':20s} |      |  +0.58 +0.26 -0.11 |"
          f"  +1.02 +0.43 |   +0.63"]
    for (n, d), v in sorted(data.items(), key=lambda x: (x[0][1], x[0][0])):
        if v.get("probe") is None:
            continue
        ps = probe_spec(v["probe"], fracs=(0.5,))
        ob = hd.km_observables(v)
        sv = lambda k: hd.km_scalar(ob, k)
        dist = 0.5 * (shape_dist(ps[(0.5, "m1")], ref["all"]) + shape_dist(ps[(0.5, "m2")], ref["all"]))
        L.append(f"  {n + ' (' + d + ')':26s} |     {_fmt(ps[(0.5, 'm1')])} |     {_fmt(ps[(0.5, 'm2')])} |"
                 f" {dist:4.2f} |  {sv('O7 gammaB'):+.2f} {sv('O7 pB'):+.2f} {sv('O6 s_pi'):+.2f} |"
                 f"  {sv('O7 gammaA'):+.2f} {sv('O7 pA'):+.2f} |   {sv('O5 rho t/T 1'):+.2f}")
    for title, dirs in (("SCREEN: 1 seed (lr grid centred on sweep G's tuned lr, or re-centred)", [OC_DIR]),
                        ("CONFIRMATION: seeds 0-2, G = knobmap_s3/G (3 seeds), G_rerun = this driver's re-run of G",
                         [G_S3, OC_S3])):
        dd = [x for x in dirs if os.path.isdir(x)]
        if not dd:
            continue
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            if G_S3 in dd:          # G only from knobmap_s3 (its other settings are not part of this map)
                import tempfile
                tmp = tempfile.mkdtemp(prefix="outcurv_G_")
                os.symlink(os.path.join(G_S3, "G.jsonl.gz"), os.path.join(tmp, "G.jsonl.gz"))
                dd = [tmp] + [x for x in dd if x != G_S3]
            hd.cmd_knobmap_report(os.devnull, dd)
        L += ["", "#" * 120, f"# {title}", "#" * 120, buf.getvalue()]
    txt = "\n".join(L) + "\n"
    open(out, "w").write(txt)
    print(txt)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "llm_spec":
        cmd_llm_spec(sys.argv[2])
    elif cmd == "screen":
        cmd_screen(sys.argv[2], sys.argv[3:])
    elif cmd == "knobmap":
        cmd_knobmap(sys.argv[2], sys.argv[3:])
    elif cmd == "report":
        cmd_report(sys.argv[2])
    else:
        raise SystemExit(__doc__)
