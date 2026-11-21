"""Hardening the CE LoRA toy against LLM facts: where does the teacher's signal live in input space?

Hypothesis H: the toy's rho(sigma, h^GN) < 0 and strong cancellation (s_pi ~ -1) come from a teacher whose input-side
weight lives on low-variance directions of Sigma_x (make_problem: Q energy ~ i^(1-beta), beta 0.15). Knob:
lora_teacher_ce --teacher_input_align (0 = today's teacher bit for bit; 1 = input singular vectors inside Sigma_x's
top-k eigenspace, output signal energy held). The source exponent beta moves the same axis without the rotation
(beta 1 = isotropic in Sigma_x's eigenbasis, beta < 0.15 = further toward flat directions).

Commands (Blackwell only: data fingerprint = lora_teacher_ce_zo.REF_FP)
  sanity <out.json>   sweep-G dimuon_mfro B128 27-cell batch (radius_runs_G worker 34, file order) with the knob at its
                      default: the lr-0.55 finals must equal ramp_runs_dimuon_mfro_B128.jsonl's linear cells bit for bit
  probe <out.jsonl>   PROBE_SETTINGS x {dimuon_mfro, nys_mfro} x lr {0.5, 1, 2} x the arm's sweep-G tuned lr, seed 0,
                      sweep G B128, sigcurv (rho, gamma, p) + persist (s_pi, s_E, s_N) probes, ONE batch
  rows <out.jsonl> [k=v,...]  scorecard rows T1-T4 at one setting (cmd_rows)
  summary <jsonl...>  tables -> stdout

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_harden.py sanity results/lora_teacher_ce/harden/sanity.json
"""
import json
import math
import os
import sys
import time

import numpy as np

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results",
                   "lora_teacher_ce")
G_RUNS = os.path.join(RES, "radius_runs_G.jsonl")
RAMP_LIN = os.path.join(RES, "ramp_runs_dimuon_mfro_B128.jsonl")
NEW_KNOB_DEFAULTS = dict(teacher_input_align=0.0, n_layers=2, teacher_flat_frac=None, teacher_out_exp=0.0)
TUNED = {"dimuon_mfro": 0.55, "nys_mfro": 1.0, "nys_onesided_mfro": 0.71}       # sweep-G B128 tuned linear lr
SC_FRACS = (0.05, 0.25, 0.5, 0.75, 1.0)
LR_MULTS = (0.5, 1.0, 2.0)
# name -> problem overrides from sweep G
PROBE_SETTINGS = {"align0": dict(teacher_input_align=0.0), "align0.5": dict(teacher_input_align=0.5),
                  "align1": dict(teacher_input_align=1.0), "beta-1": dict(beta=-1.0)}


def label(knobs):
    """Setting name from a record's knobs (beta, teacher_input_align, kstar), sweep G otherwise."""
    return f"b{knobs['beta']:g}_al{knobs.get('teacher_input_align', 0.0):g}_k{knobs['kstar']}"


def parse_settings(specs):
    """['kstar=64', 'beta=-1,teacher_input_align=0.5'] -> {spec: overrides}; empty -> PROBE_SETTINGS."""
    if not specs:
        return PROBE_SETTINGS
    out = {}
    for sp in specs:
        d = {}
        for kv in sp.split(","):
            k, v = kv.split("=")
            d[k] = int(v) if k in INT_KNOBS else float(v)
        out[sp] = d
    return out


INT_KNOBS = ("kstar", "m", "N", "n_layers", "r")
GRID = (0.35, 0.5, 0.71, 1.0, 1.41, 2.0, 2.83)
SEEDS = (0, 1, 2)
# rows: (arm, schedule overrides, lr centre at sweep G); WSD centre = the onesided linear centre
ROW_ARMS = [("nys_mfro", dict(schedule="linear"), 1.0), ("nys_mfro", dict(schedule="cos"), 1.0),
            ("nys_mfro", dict(schedule="poly", poly_p=2.0), 1.0),
            ("nys_onesided_mfro", dict(schedule="linear"), 0.71), ("nys_onesided_mfro", dict(schedule="wsd", wsd_frac=0.5), 0.71),
            ("nys", dict(schedule="linear"), 0.55), ("dimuon", dict(schedule="linear"), 0.055),
            ("dimuon_mfro", dict(schedule="linear"), 0.55)]
BN = dict(K=512, b=4096, groups=16)                  # lora_teacher_ce_snr_schedule.BN
BN_FRACS = (0.1, 0.25, 0.5, 0.75, 1.0)


def cmd_rows(out, specs):
    """Scorecard rows T1-T4 at one setting: every ROW_ARMS (arm, schedule) x GRID x SEEDS in ONE batch (paired seeds,
    identical composition); B_noise probes on the seed-0 onesided WSD cells at GRID mults 0.71, 1, 1.41."""
    import ce_mgd as mg
    import lora_teacher_ce_batched as tb
    gpu, fp = setup()
    (name, over), = parse_settings(specs).items() if specs else [("G", {})]
    base = mg.g_namespace(**over)
    cells = []
    for op, sd, centre in ROW_ARMS:
        for mult in GRID:
            for s in SEEDS:
                d = dict(opt=op, B=128, m=base.m, lr=round(centre * mult, 6), seed=s, beta1=None, step_compile=False,
                         **sd)
                if sd["schedule"] == "wsd" and s == 0 and mult in (0.71, 1.0, 1.41):
                    d.update(bn_fracs=list(BN_FRACS), **BN)
                cells.append(tb.cell_namespace(base, **d))
    t0 = time.time()
    res = tb.run_batch(cells, "cuda", log_every=250)
    sec = time.time() - t0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "a") as f:
        f.write(json.dumps(dict(cmd="rows", setting=name, knobs=over, gpu=gpu, fingerprint=fp, sec=round(sec, 1),
                                cells=len(cells), argv=sys.argv, runs=res, t=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    print(json.dumps(dict(sec=round(sec, 1), cells=len(cells))), flush=True)


def setup():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    from ce_rng_device_check import fingerprint
    from lora_teacher_ce_zo import REF_FP
    fp = fingerprint()
    if fp != REF_FP:
        raise SystemExit(f"data fingerprint {fp!r} != reference {REF_FP!r} (Blackwell only)")
    return torch.cuda.get_device_name(0), fp


def cmd_sanity(out):
    import ce_mgd as mg
    import lora_teacher_ce_batched as tb
    gpu, fp = setup()
    rows = [r for r in map(json.loads, open(G_RUNS)) if r["opt"] == "dimuon_mfro" and r["B"] == 128 and r["worker"] == 34]
    assert len(rows) == rows[0]["batch_size"] == 27
    base = mg.g_namespace(**NEW_KNOB_DEFAULTS)      # every knob added since sweep G passed explicitly at its default
    assert base.teacher_input_align == 0.0
    cells = [tb.cell_namespace(base, opt=r["opt"], B=r["B"], m=r["m"], lr=r["lr"], seed=r["seed"], beta1=None,
                               step_compile=False) for r in rows]
    t0 = time.time()
    res = tb.run_batch(cells, "cuda")
    sec = time.time() - t0
    ramp = {(r["lr"], r["seed"]): r["final"] for r in map(json.loads, open(RAMP_LIN))
            if r["knobs"].get("schedule") == "linear" or (r["knobs"].get("schedule") == "ramp" and r["knobs"].get("ramp_w") == 0.0)}
    pairs = [(a["lr"], a["seed"], a["final"], ramp[(a["lr"], a["seed"])]) for a in res if (a["lr"], a["seed"]) in ramp]
    ok = len(pairs) == 3 and all(x[2] == x[3] for x in pairs)
    rep = dict(gpu=gpu, fingerprint=fp, cells=len(cells), sec=round(sec, 1), pairs=pairs, bitwise=ok)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps(rep), "\nSANITY", "PASS" if ok else "FAIL", flush=True)
    if not ok:
        raise SystemExit(1)


def cmd_probe(out, specs=()):
    import ce_mgd as mg
    import lora_teacher_ce_batched as tb
    gpu, fp = setup()
    settings = parse_settings(specs)
    cells = []
    for name, over in settings.items():
        base = mg.g_namespace(**over)
        for op in ("dimuon_mfro", "nys_mfro"):
            for mult in LR_MULTS:
                cells.append(tb.cell_namespace(base, opt=op, B=128, m=base.m, lr=round(TUNED[op] * mult, 6), seed=0,
                                               beta1=None, step_compile=False, sc_fracs=list(SC_FRACS), pers=True))
    t0 = time.time()
    res = tb.run_batch(cells, "cuda", log_every=250)
    sec = time.time() - t0
    for r in res:
        r["setting"] = label(r["knobs"])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "a") as f:
        f.write(json.dumps(dict(cmd="probe", gpu=gpu, fingerprint=fp, sec=round(sec, 1), cells=len(cells),
                                settings=settings, argv=sys.argv, runs=res,
                                t=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    print(json.dumps(dict(sec=round(sec, 1), finals={f"{r['setting']}/{r['opt']}@{r['lr']}": r["final"] for r in res})),
          flush=True)


# ------------------------------------------------------------------------------------------------ readouts
def _ols(x, y):
    xc, yc = x - x.mean(), y - y.mean()
    return float((xc * yc).sum() / (xc * xc).sum())


def persist_slopes(pr, ref="1"):
    """{side: (s_E, s_pi, s_N)} over the full window [0, T] in the ref basis (summary_persist definitions)."""
    out = {}
    n = pr["windows"][-1]["n"]
    for side, sd in pr["refs"][ref]["sides"].items():
        lam = np.asarray(sd["lam"])
        w = sd["windows"][-1]
        E, N = np.asarray(w["E"]), np.asarray(w["N"])
        pi = N / np.maximum(n * E, 1e-300)
        m = (lam > 1e-7 * lam.max()) & (E > 0) & (N > 0)
        x = np.log(lam[m])
        out[side] = (_ols(x, np.log(E[m])), _ols(x, np.log(pi[m])), _ols(x, np.log(N[m])))
    return out


def run_readout(r):
    """rho per module at first / last sigcurv step, gamma_A / p_A per module (mean over sigcurv steps 0.25..1),
    persistence slopes, final KL and CE."""
    import lora_teacher_ce_sigma_curv as sc
    scs = sorted([p for p in r.get("probes", []) if p.get("kind") == "sigcurv"], key=lambda p: p["frac"])
    pr = next((p for p in r.get("probes", []) if p.get("kind") == "persist"), None)
    o = dict(final=r["final"], ce=r.get("ce"))
    for m in ("m1", "m2"):
        o[f"rho_{m}"] = [round(p[m]["rho_gn"], 3) for p in scs]
        for side in ("A", "B"):
            fits = [sc.pp_fit(**p[m][f"pp_{side}"]) for p in scs if f"pp_{side}" in p[m]]
            o[f"gamma{side}_{m}"] = [round(f["gamma"], 3) for f in fits]
            o[f"p{side}_{m}"] = [round(f["p"], 3) for f in fits]
    o["fracs"] = [round(p["frac"], 3) for p in scs]
    if pr is not None:
        o["persist"] = {k: [round(v, 3) for v in t] for k, t in persist_slopes(pr).items()}
    return o


def cmd_summary(paths):
    for path in paths:
        for line in open(path):
            rec = json.loads(line)
            print(f"### {path} cmd={rec['cmd']} cells={rec['cells']} sec={rec['sec']} gpu={rec['gpu'][-30:]}")
            print("  setting   opt          lr     final KL | rho m1 (t/T 0.05 -> 1)   rho m2         | gammaA m1  m2 "
                  "(t/T 0.05, 0.5, 1) | pA m1 m2 (0.05, 1) | s_pi m1A m1B m2A m2B | s_E m1A m1B m2A m2B")
            for r in rec["runs"]:
                o = run_readout(r)
                ps = o.get("persist", {})
                g = lambda k: f"{o[k][0]:+.2f},{o[k][2]:+.2f},{o[k][-1]:+.2f}" if o[k] else "n/a"
                print(f"  {label(r['knobs']):11s} {r['opt']:12s} {r['lr']:<6g} "
                      f"{'div' if r['final'] is None else format(r['final'], '.5f')} | "
                      f"{o['rho_m1'][0]:+.2f} -> {o['rho_m1'][-1]:+.2f}            {o['rho_m2'][0]:+.2f} -> "
                      f"{o['rho_m2'][-1]:+.2f}   | {g('gammaA_m1')}  {g('gammaA_m2')} | "
                      f"{o['pA_m1'][0]:+.2f},{o['pA_m1'][-1]:+.2f} {o['pA_m2'][0]:+.2f},{o['pA_m2'][-1]:+.2f} | "
                      + " ".join(f"{ps[s][1]:+.2f}" for s in ("m1A", "m1B", "m2A", "m2B")) + " | "
                      + " ".join(f"{ps[s][0]:+.2f}" for s in ("m1A", "m1B", "m2A", "m2B")))
            print()


GAMMA0_SETTINGS = [dict(teacher_input_align=0.0), dict(teacher_input_align=0.5), dict(teacher_input_align=1.0),
                   dict(beta=1.0), dict(beta=-0.5), dict(beta=-1.0)]


def cmd_gamma0(out, n=131072):
    """CPU: gamma (OLS slope of log ||G v_j||^2 on log lam_j) of the merged-weight population gradient at the init
    (B = 0, so merged W = base and the student seed does not enter), m1 over Sigma_x's eigvecs, m2 over Sigma_h =
    W1 Sigma_x W1^T's; soft labels on n fresh x (generator 123). Teacher-only quantity: no data-stream dependence."""
    import torch
    import ce_mgd as mg
    import lora_teacher_ce as ce

    def fit(lam, g):
        m = lam > 1e-7 * lam.max()
        return _ols(np.log(lam[m]), np.log(g[m]))
    res = []
    for over in GAMMA0_SETTINGS:
        a_ = mg.g_namespace(n_eval=64, **over)
        pb = ce.make_problem(a_, "cpu")
        W1, W2 = pb["W1"].clone().requires_grad_(True), pb["W2"].clone().requires_grad_(True)
        g = torch.Generator().manual_seed(123)
        acc = [0, 0]
        for _ in range(n // 16384):
            x, p = ce.sample(pb, a_, 16384, g, "cpu")
            L = -(p * torch.log_softmax((x @ W1.T) @ W2.T + pb["b"], -1)).sum() / n
            for i, gg in enumerate(torch.autograd.grad(L, [W1, W2])):
                acc[i] = acc[i] + gg
        lam1 = (pb["sq"] ** 2).double().numpy()
        g1 = ((acc[0] @ pb["Vx"]) ** 2).sum(0).double().numpy()
        Sh = W1.detach() @ (pb["Vx"] * pb["sq"] ** 2) @ pb["Vx"].T @ W1.detach().T
        lam2, E2 = torch.linalg.eigh(Sh.double())
        g2 = ((acc[1].double() @ E2) ** 2).sum(0).numpy()
        res.append(dict(over=over, gamma_m1=round(fit(lam1, g1), 3), gamma_m2=round(fit(lam2.numpy(), g2), 3)))
        print(json.dumps(res[-1]), flush=True)
    json.dump(dict(n=n, rows=res), open(out, "w"), indent=1)


def cmd_gamma0_ab(out, specs, n=65536):
    """CPU: gamma_A AND gamma_B of the merged-weight population gradient at the init (B = 0) per setting, m1 and m2
    (n_layers 2). Input side as cmd_gamma0; output side: eigvecs of S_out = E[diag p - p pᵀ] (m2) or M2ᵀ E[...] M2 (m1),
    g_j = ||e_jᵀ G||². Same fit floor as the probes (lam > 1e-7 lam_max)."""
    import torch
    import ce_mgd as mg
    import lora_teacher_ce as ce

    def fit(lam, g):
        m = lam > 1e-7 * lam.max()
        return _ols(np.log(lam[m]), np.log(g[m]))
    res = []
    for spec in specs:
        name, over, _ = parse_km_spec(spec)
        a_ = mg.g_namespace(n_eval=64, **over)
        pb = ce.make_problem(a_, "cpu")
        W1, W2 = pb["W1"].clone().requires_grad_(True), pb["W2"].clone().requires_grad_(True)
        g = torch.Generator().manual_seed(123)
        acc, H, Sx, Sh = [0, 0], 0, 0, 0
        for _ in range(n // 16384):
            x, p = ce.sample(pb, a_, 16384, g, "cpu")
            h = x @ W1.T
            q = torch.softmax(h @ W2.T + pb["b"], -1)
            L = -(p * torch.log_softmax(h @ W2.T + pb["b"], -1)).sum() / n
            for i, gg in enumerate(torch.autograd.grad(L, [W1, W2])):
                acc[i] = acc[i] + gg
            qd = q.detach().double()
            H = H + (torch.diag(qd.sum(0)) - qd.T @ qd) / n
        W2d = W2.detach().double()
        Sx = (pb["Vx"] * pb["sq"] ** 2) @ pb["Vx"].T
        Sh = W1.detach() @ Sx @ W1.detach().T
        o = dict(setting=name, over=over)
        for nm, G, Sin, Sout in (("m1", acc[0].double(), Sx.double(), W2d.T @ H @ W2d), ("m2", acc[1].double(), Sh.double(), H)):
            la, Ea = torch.linalg.eigh(0.5 * (Sin + Sin.T))
            lb, Eb = torch.linalg.eigh(0.5 * (Sout + Sout.T))
            o[f"gammaA_{nm}"] = round(fit(la.numpy(), ((G @ Ea) ** 2).sum(0).numpy()), 3)
            o[f"gammaB_{nm}"] = round(fit(lb.numpy(), ((Eb.T @ G) ** 2).sum(1).numpy()), 3)
        res.append(o)
        print(json.dumps(o), flush=True)
    json.dump(dict(n=n, rows=res), open(out, "w"), indent=1)


def cmd_report(out):
    """harden_summary.txt: sanity, the probe tables, and the T1-T7 scorecard for sweep G (before) next to the candidate
    settings (after: probe-only rows; T1-T4 need a rows batch at that setting)."""
    import io
    import contextlib
    import toy_llm_scorecard as sc
    H = os.path.join(RES, "harden")
    sets = [("sweep G", os.path.join(H, "rows_G.jsonl"), os.path.join(H, "probe.jsonl"), "b0.15_al0_k16"),
            ("align 1", None, os.path.join(H, "probe.jsonl"), "b0.15_al1_k16"),
            ("beta -1", None, os.path.join(H, "probe.jsonl"), "b-1_al0_k16"),
            ("kstar 64", None, os.path.join(H, "probe_kstar.jsonl"), "b0.15_al0_k64")]
    txt, _, _ = sc.harden_text(sets)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cmd_summary([os.path.join(H, "probe.jsonl"), os.path.join(H, "probe_kstar.jsonl")])
    head = open(os.path.join(H, "summary_head.txt")).read() if os.path.exists(os.path.join(H, "summary_head.txt")) else ""
    g0 = json.load(open(os.path.join(H, "gamma0.json")))
    head += "\n## gamma at the init (merged-weight population gradient, CPU, gamma0 command; LLM gamma_A 1.02 at every " \
        "checkpoint)\n" + "\n".join(f"  {r['over']}: m1 {r['gamma_m1']:+.2f}, m2 {r['gamma_m2']:+.2f}" for r in g0["rows"]) + "\n"
    san = json.load(open(os.path.join(H, "sanity.json")))
    body = [head, f"## SANITY (knob default, 27-cell sweep-G dimuon_mfro B128 batch, {san['sec']} s): bit-exact vs "
            f"ramp_runs_dimuon_mfro_B128.jsonl linear cells: {san['bitwise']} {san['pairs']}", "",
            "## Probe tables (sweep G B128, seed 0, lr = {0.5, 1, 2} x the arm's sweep-G tuned lr; sigcurv + persist)",
            buf.getvalue(), "## Scorecard rows T1-T7: before (sweep G) and candidate settings (after; '—' rows need a "
            "rows batch at that setting)", "", txt, ""]
    open(out, "w").write("\n".join(body))
    print("\n".join(body))


# ------------------------------------------------------------------------------------------------ knob -> observable map
# Arms per setting (arm, schedule overrides, lr centre = the sweep-G tuned lr); O1 onesided linear / WSD50 / cosine and
# whitened cosine (the LLM's cosine run is whitened), O2 whitened vs onesided linear, O3 merged vs standard rule.
KM_ARMS = [("nys_onesided_mfro", dict(schedule="linear"), 0.71), ("nys_onesided_mfro", dict(schedule="wsd", wsd_frac=0.5), 0.71),
           ("nys_onesided_mfro", dict(schedule="cos"), 0.71), ("nys_mfro", dict(schedule="linear"), 1.0),
           ("nys_mfro", dict(schedule="cos"), 1.0), ("nys", dict(schedule="linear"), 0.55),
           ("dimuon", dict(schedule="linear"), 0.055), ("dimuon_mfro", dict(schedule="linear"), 0.55)]
KM_PROBE_OPTS = ("nys_mfro", "dimuon_mfro")          # O5-O7 probes at each one's tuned linear lr
KM_DIR = os.path.join(RES, "knobmap")
# arm sets (spec key arms=<name>): (rows arms, probe opts, extra probe-cell attrs). "rside" = O2 only (identity vs
# whitened r side, linear). "rsmech" = mechanism test M: toy-local r-side direction whiteners (lora_teacher_ce_batched
# nys_mfro_top{k} / nys_mfro_damp{δ}, product estimator) next to the two O2 arms; arms absent from the recentre
# record are centred on nys_mfro's tuned lr. Probes add the rsnr probe (per-direction SNR / step energy).
_RS = [("nys_onesided_mfro", dict(schedule="linear"), 0.71), ("nys_mfro", dict(schedule="linear"), 1.0)]
KM_ARMSETS = {"km": (KM_ARMS, KM_PROBE_OPTS, {}),
              "rside": (_RS, ("nys_mfro", "nys_onesided_mfro"), {}),
              "rsmech": (_RS + [(o, dict(schedule="linear"), 1.0) for o in
                                ("nys_mfro_top0", "nys_mfro_top4", "nys_mfro_top8", "nys_mfro_damp0.1", "nys_mfro_damp1")],
                         ("nys_mfro", "nys_mfro_top0", "nys_mfro_top4"), dict(rsnr_fracs=[0.25, 1.0]))}
RR_GRID = (0.5, 0.71, 1.0, 1.41, 2.0)                # rank-ratio sweep: 5-point bracket per arm


def _open_rec(path):
    import gzip
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def parse_km_spec(spec):
    """'name:k=v,k=v' (or 'G') -> (name, problem overrides, lr scale). Key lrx scales every arm's lr centre."""
    name, _, kv = spec.partition(":")
    over, lrx = {}, 1.0
    for item in filter(None, kv.split(",")):
        k, v = item.split("=")
        if k == "lrx":
            lrx = float(v)
        elif k == "recentre":                         # per-arm centres = tuned lr of a previous record (path)
            over["_recentre"] = v
        elif k == "arms":                             # KM_ARMSETS key
            over["_arms"] = v
        else:
            over[k] = int(v) if k in INT_KNOBS else float(v)
    return name, over, lrx


def km_tuned(runs, opt, sched="linear"):
    """lr with the lowest seed-mean final KL (diverged = inf) for (opt, schedule)."""
    by = {}
    for r in runs:
        if r["opt"] == opt and r["knobs"]["schedule"] == sched:
            by.setdefault(r["lr"], []).append(r["final"] if r["final"] is not None else math.inf)
    return min(by, key=lambda l: sum(by[l]) / len(by[l]))


def cmd_knobmap(out_dir, specs, seeds=(0,), grid=GRID):
    """Per setting: (A) KM_ARMS x grid x seeds in ONE batch (identical composition across arms; B_noise probes on the
    seed-0 onesided WSD cells at grid mults 0.71, 1, 1.41), then (B) sigcurv + persist probes on KM_PROBE_OPTS at their
    tuned linear lr, seeds as in (A), one batch. Appends records to <out_dir>/<name>.jsonl; skips a phase present."""
    import ce_mgd as mg
    import lora_teacher_ce_batched as tb
    gpu, fp = setup()
    os.makedirs(out_dir, exist_ok=True)
    for spec in specs:
        name, over, lrx = parse_km_spec(spec)
        path = os.path.join(out_dir, f"{name}.jsonl")
        have = {x["cmd"]: x for x in map(json.loads, open(path))} if os.path.exists(path) else {}
        centres = {}
        rc = over.pop("_recentre", None)
        armset = over.pop("_arms", "km")
        arms, probe_opts, probe_extra = KM_ARMSETS[armset]
        if rc is not None:                            # re-centre every arm's grid on its tuned lr in that record
            prev = next(x for x in map(json.loads, _open_rec(rc)) if x["cmd"] == "km_rows")["runs"]
            have_arms = {(r["opt"], r["knobs"]["schedule"]) for r in prev}
            centres = {(op, sd["schedule"]): km_tuned(prev, op, sd["schedule"]) for op, sd, _ in arms
                       if (op, sd["schedule"]) in have_arms}
        base = mg.g_namespace(**over)
        meta = dict(setting=name, knobs=over, lrx=lrx, seeds=list(seeds), grid=list(grid), gpu=gpu, fingerprint=fp,
                    argv=sys.argv, recentre=rc, arms=armset,
                    centres={f"{k[0]}/{k[1]}": v for k, v in centres.items()})
        if "km_rows" not in have:
            cells = []
            for op, sd, centre in arms:
                centre = centres.get((op, sd["schedule"]),
                                     centres.get(("nys_mfro", "linear"), centre) if armset == "rsmech" else centre)
                for mult in grid:
                    for s in seeds:
                        d = dict(opt=op, B=128, m=base.m, lr=round(centre * lrx * mult, 6), seed=s, beta1=None,
                                 step_compile=False, **sd)
                        if sd["schedule"] == "wsd" and s == 0 and mult in (0.71, 1.0, 1.41):
                            d.update(bn_fracs=list(BN_FRACS), **BN)
                        cells.append(tb.cell_namespace(base, **d))
            t0 = time.time()
            res = tb.run_batch(cells, "cuda", log_every=250)
            rec = dict(cmd="km_rows", sec=round(time.time() - t0, 1), cells=len(cells), runs=res,
                       t=time.strftime("%Y-%m-%d %H:%M:%S"), **meta)
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            have["km_rows"] = rec
            print(json.dumps(dict(setting=name, phase="rows", sec=rec["sec"], cells=len(cells))), flush=True)
        if "km_probe" not in have:
            runs = have["km_rows"]["runs"]
            cells = [tb.cell_namespace(base, opt=op, B=128, m=base.m, lr=km_tuned(runs, op), seed=s, beta1=None,
                                       step_compile=False, schedule="linear", sc_fracs=list(SC_FRACS), pers=True,
                                       **probe_extra)
                     for op in probe_opts for s in seeds]
            t0 = time.time()
            res = tb.run_batch(cells, "cuda", log_every=250)
            rec = dict(cmd="km_probe", sec=round(time.time() - t0, 1), cells=len(cells), runs=res,
                       t=time.strftime("%Y-%m-%d %H:%M:%S"), **meta)
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(dict(setting=name, phase="probe", sec=rec["sec"], cells=len(cells))), flush=True)


KM_OBS = ["O1 WSD50−lin (1s)", "O1 cos−lin (1s)", "O1 cos−lin (wh)", "O2 1s−wh (lin)", "O3 merged−std Nys",
          "O3 merged−std DiMuon", "O4 SNR f0.25", "O4 SNR f1", "O5 rho t/T 0.25", "O5 rho t/T 1", "O6 s_E", "O6 s_pi",
          "O6 s_N", "O7 pA", "O7 pB", "O7 gammaA", "O7 gammaB"]
KM_GAP_ARMS = {"O1 WSD50−lin (1s)": (("nys_onesided_mfro", "wsd"), ("nys_onesided_mfro", "linear")),
               "O1 cos−lin (1s)": (("nys_onesided_mfro", "cos"), ("nys_onesided_mfro", "linear")),
               "O1 cos−lin (wh)": (("nys_mfro", "cos"), ("nys_mfro", "linear")),
               "O2 1s−wh (lin)": (("nys_onesided_mfro", "linear"), ("nys_mfro", "linear")),
               "O3 merged−std Nys": (("nys_mfro", "linear"), ("nys", "linear")),
               "O3 merged−std DiMuon": (("dimuon_mfro", "linear"), ("dimuon", "linear"))}


def km_load(dirs):
    """{setting: {'rows': rec, 'probe': rec, 'dir': d}} over record dirs (a later dir overrides an earlier one)."""
    import gzip
    out = {}
    for d in dirs:
        for f in sorted(os.listdir(d)):
            if f.endswith((".jsonl", ".jsonl.gz")):  # committed records are gzipped
                fh = gzip.open(os.path.join(d, f), "rt") if f.endswith(".gz") else open(os.path.join(d, f))
                recs = {x["cmd"]: x for x in map(json.loads, fh)}
                if "km_rows" in recs:
                    out[f.split(".jsonl")[0]] = dict(rows=recs["km_rows"], probe=recs.get("km_probe"), dir=d)
    return out


def km_observables(rec):
    """Toy side of every KM_OBS entry for one setting. Gaps: paired over seeds, each arm at its own tuned lr
    (seed-mean KL): value = Δ/KL, with Δ/CE, the paired seed sd of Δ (n>1) and edge flags. Probes (seed-mean over
    probe cells): per probe opt and module (m1, mL) at the sigcurv steps nearest t/T 0.25 and 1; s_* median over the
    factor sides (window [0, T], basis at T)."""
    import toy_llm_scorecard as sc
    runs = rec["rows"]["runs"]
    o = dict(init_kl=float(np.mean([r["curve"][0][1] for r in runs])), tuned={}, edge=[])
    for name, (a, b) in KM_GAP_ARMS.items():
        ta, tb_ = sc.toy_tune(runs, *a), sc.toy_tune(runs, *b)
        ss = sorted(set(ta["seeds"]) & set(tb_["seeds"]))
        d = [ta["seeds"][s][0] - tb_["seeds"][s][0] for s in ss]
        dlt, rce, rkl, H = sc.toy_rel(ta, tb_)
        o[name] = dict(v=rkl, ce=rce, d=dlt, sd=float(np.std(d, ddof=1)) if len(d) > 1 else None,
                       signs=[int(np.sign(x)) for x in d], lr=(ta["lr"], tb_["lr"]),
                       edge=[f"{k[0]}/{k[1]}" for k, t in ((a, ta), (b, tb_)) if not t["bracketed"]])
        for k, t in ((a, ta), (b, tb_)):
            o["tuned"][f"{k[0]}/{k[1]}"] = (t["lr"], t["best"], t["bracketed"])
    o["H"] = H
    # O4: B_noise on the seed-0 onesided WSD cell nearest the tuned lr
    t = sc.toy_tune(runs, "nys_onesided_mfro", "wsd")
    cand = [r for r in runs if r["opt"] == "nys_onesided_mfro" and r["knobs"]["schedule"] == "wsd"
            and any(p.get("kind") == "bnoise" for p in r.get("probes", []))]
    if cand:
        r = min(cand, key=lambda r: abs(math.log(r["lr"] / t["lr"])))
        pts = {round(p["frac"], 3): p["B_over_Bnoise"] for p in r["probes"] if p.get("kind") == "bnoise"}
        ref = pts[min(pts)]
        near = lambda f: pts[min(pts, key=lambda x: abs(x - f))]        # T = N/B need not divide by 4
        o["O4 SNR f0.25"], o["O4 SNR f1"] = dict(v=near(0.25) / ref), dict(v=near(1.0) / ref)
    pr = rec.get("probe")
    if pr is None:
        return o
    for opt in KM_PROBE_OPTS:
        cells = [r for r in pr["runs"] if r["opt"] == opt and r["final"] is not None]
        if not cells:
            continue
        L = cells[0]["knobs"].get("n_layers") or 2
        mods = ("m1", f"m{L}")
        acc = {}
        for r in cells:
            sc_ = sorted([p for p in r["probes"] if p.get("kind") == "sigcurv"], key=lambda p: p["frac"])
            at = lambda f: min(sc_, key=lambda p: abs(p["frac"] - f))
            for m in mods:
                acc.setdefault(("O5 rho t/T 0.25", m), []).append(at(0.25)[m]["rho_gn"])
                acc.setdefault(("O5 rho t/T 1", m), []).append(at(1.0)[m]["rho_gn"])
                for side in "AB":
                    f = sc.pp_fit(**{k: at(1.0)[m][f"pp_{side}"][k] for k in ("lam", "g", "d")}, floor=sc.TOY_PP_FLOOR)
                    acc.setdefault((f"O7 p{side}", m), []).append(f["p"])
                    acc.setdefault((f"O7 gamma{side}", m), []).append(f["gamma"])
            ps = persist_slopes(next(p for p in r["probes"] if p.get("kind") == "persist"))
            for k, i in (("O6 s_E", 0), ("O6 s_pi", 1), ("O6 s_N", 2)):
                acc.setdefault((k, "med"), []).append(float(np.median([v[i] for v in ps.values()])))
                for m in mods:
                    acc.setdefault((k, m), []).append(float(np.median([ps[m + sd][i] for sd in "AB"])))
        for (k, m), v in acc.items():
            o.setdefault(k, {}).setdefault(opt, {})[m] = float(np.mean(v))
        o.setdefault("final", {})[opt] = float(np.mean([r["final"] for r in cells]))
    return o


def km_scalar(o, k):
    """One toy number per observable for the aligned column: gaps -> Δ/KL; SNR -> value; probes -> median over the
    probe opts and the two modules (m1, mL); s_* -> median over the probe opts of the all-side median."""
    v = o.get(k)
    if v is None:
        return None
    if "v" in v:
        return v["v"]
    vals = [x for opt in v.values() for m, x in opt.items() if (m == "med") == k.startswith("O6")]
    return float(np.median(vals)) if vals else None


def km_cell(o, k):
    v = o.get(k)
    if v is None:
        return "—"
    if k in KM_GAP_ARMS:
        sd = f" sd{v['sd'] * 100 / max(o['tuned'][next(iter(o['tuned']))][1], 1e-30):.2f}" if v.get("sd") else ""
        return (f"{v['v'] * 100:+.2f}% (CE {v['ce'] * 100:+.3f}%; lr* {v['lr'][0]:g}/{v['lr'][1]:g}"
                + (f"; signs {''.join('+' if x > 0 else '-' for x in v['signs'])}" if len(v['signs']) > 1 else "")
                + (f"; EDGE {v['edge']}" if v["edge"] else "") + ")")
    if "v" in v:
        return f"{v['v']:.3g}"
    return "; ".join(f"{opt[:6]} " + "/".join(f"{x:+.2f}" for m, x in sorted(d.items()) if (m == "med") == k.startswith("O6"))
                     for opt, d in v.items())


def km_aligned(k, tv, lv):
    import toy_llm_scorecard as sc
    if tv is None or lv is None:
        return "n/a"
    if k in KM_GAP_ARMS:                              # sign is the requirement; size is Δ/KL vs the LLM's Δ/CE
        return "sign yes" if (tv > 0) == (lv > 0) else "sign NO"
    return sc.aligned(tv, lv)


def cmd_knobmap_report(out, dirs):
    """knobmap_summary.txt: per observable one table (rows = settings: toy value, LLM target, aligned), then the knob ->
    observable move table (sign and size relative to G), then the learning / bracket checks."""
    import toy_llm_scorecard as sc
    data = km_load(dirs)
    llm = sc.knobmap_llm_targets()
    obs = {n: km_observables(r) for n, r in data.items()}
    order = (["G"] if "G" in obs else []) + sorted(n for n in obs if n != "G")
    L = ["# CE LoRA toy: knob -> observable map (sweep G B128 T1125; one knob moved at a time unless the name says so)",
         "# Driver scripts/toy/lora_teacher_ce_harden.py knobmap / knobmap_report; records " + ", ".join(
             os.path.relpath(d, RES) for d in dirs) + "; LLM targets toy_llm_scorecard.knobmap_llm_targets().",
         "# Gaps: Δ/KL in % (toy), each arm at its own tuned lr (grid 0.35..2.83 x the sweep-G tuned lr), paired seeds;"
         " LLM column is Δ/CE. aligned for gaps = same sign; otherwise same sign and |toy/LLM| within 2x.",
         "# Probe values: nys_mfro / dimuon_mfro at their tuned linear lr, columns m1/mL (s_*: median over all factor"
         " sides). The aligned column uses the median over the two opts and the two modules.", ""]
    for k in KM_OBS:
        L.append(f"## {k}   LLM {llm[k]['v'] * (100 if k in KM_GAP_ARMS else 1):+.3g}{'% (Δ/CE)' if k in KM_GAP_ARMS else ''}")
        L.append(f"  {'setting':14s} {'aligned':18s} toy")
        for n in order:
            tv = km_scalar(obs[n], k)
            L.append(f"  {n:14s} {km_aligned(k, tv, llm[k]['v']):18s} {km_cell(obs[n], k)}")
        L.append("")
    # move table relative to G
    L.append("## Knob -> observable: move relative to G (gap rows in Δ/KL percentage points; '*' = sign flips TO the"
             " LLM's sign, 'x' = sign flips AWAY from it; probe rows: change of the aligned-column scalar)")
    L.append("  " + "setting".ljust(14) + "".join(k.split(" ", 1)[1][:14].ljust(15) for k in KM_OBS))
    g = obs.get("G")
    for n in order:
        if n == "G" or g is None:
            continue
        row = []
        for k in KM_OBS:
            a, b = km_scalar(g, k), km_scalar(obs[n], k)
            if a is None or b is None:
                row.append("—")
                continue
            lv = llm[k]["v"]
            flag = "*" if (a > 0) != (lv > 0) and (b > 0) == (lv > 0) else "x" if (a > 0) == (lv > 0) and (b > 0) != (lv > 0) else ""
            row.append((f"{(b - a) * 100:+.2f}" if k in KM_GAP_ARMS else f"{b - a:+.2f}") + flag)
        L.append("  " + n.ljust(14) + "".join(c.ljust(15) for c in row))
    L.append("")
    L.append("## Checks per setting: initial KL -> final KL (tuned nys_mfro / dimuon_mfro), tuned lr and bracketing")
    for n in order:
        o = obs[n]
        tl = " ".join(f"{k}={v[0]:g}{'' if v[2] else '(EDGE)'}" for k, v in o["tuned"].items())
        fin = o.get("final", {})
        L.append(f"  {n:14s} KL0 {o['init_kl']:.4f} -> " + " ".join(f"{k} {v:.4f}" for k, v in fin.items())
                 + f" | H {o['H']:.3f} | {tl} | rows {data[n]['rows']['sec']}s/{data[n]['rows']['cells']} cells")
    txt = "\n".join(L) + "\n"
    open(out, "w").write(txt)
    print(txt)
    return obs, llm


RR_DIR = os.path.join(RES, "rankratio")
RR_SANITY = {"k16": ("G", 0.0009, (0.71, 0.71)), "k4": ("k4", -0.0016, (0.176435, 0.2485))}   # knobmap_s3 anchors


def eff_rank(s):
    """(stable rank Σσ²/σ_max², participation ratio (Σσ²)²/Σσ⁴) of a singular-value list."""
    s2 = np.asarray(s, dtype=float) ** 2
    return float(s2.sum() / s2.max()), float(s2.sum() ** 2 / (s2 ** 2).sum())


def rr_observables(rec):
    """r-side gap (nys_onesided_mfro − nys_mfro, linear, each at its own tuned lr, paired seeds) and, on the probed cells
    (seed means), rho(sigma, h_GN) at t/T 0.25 and 1 and the effective rank of sigma (merged dW's top-r singular values)
    at t/T 1, per probe opt and module (m1, m2)."""
    import toy_llm_scorecard as sc
    runs = rec["rows"]["runs"]
    a, b = sc.toy_tune(runs, "nys_onesided_mfro", "linear"), sc.toy_tune(runs, "nys_mfro", "linear")
    ss = sorted(set(a["seeds"]) & set(b["seeds"]))
    d = [a["seeds"][s][0] - b["seeds"][s][0] for s in ss]
    dlt, rce, rkl, H = sc.toy_rel(a, b)
    o = dict(gap_kl=rkl, gap_ce=rce, d=dlt, sd=float(np.std(d, ddof=1)) if len(d) > 1 else None,
             signs="".join("+" if x > 0 else "-" for x in d), lr=(a["lr"], b["lr"]),
             bracketed=(a["bracketed"], b["bracketed"]), kl=(a["best"], b["best"]),
             lrs={op: sorted({r["lr"] for r in runs if r["opt"] == op}) for op in ("nys_onesided_mfro", "nys_mfro")},
             knobs={k: runs[0]["knobs"][k] for k in ("kstar", "r")})
    pr = rec.get("probe")
    if pr is not None:
        acc = {}
        for r in pr["runs"]:
            if r["final"] is None:
                continue
            scs = sorted([p for p in r["probes"] if p.get("kind") == "sigcurv"], key=lambda p: p["frac"])
            at = lambda f: min(scs, key=lambda p: abs(p["frac"] - f))
            for m in ("m1", "m2"):
                acc.setdefault(("rho25", r["opt"], m), []).append(at(0.25)[m]["rho_gn"])
                acc.setdefault(("rho1", r["opt"], m), []).append(at(1.0)[m]["rho_gn"])
                sr, prr = eff_rank(at(1.0)[m]["sigma"])
                acc.setdefault(("sr", r["opt"], m), []).append(sr)
                acc.setdefault(("pr", r["opt"], m), []).append(prr)
        o["probe"] = {k: float(np.mean(v)) for k, v in acc.items()}
    return o


def cmd_rankratio_report(out, dirs):
    """rankratio_summary.txt: r-side gap, rho and W effective rank against k* (r = 16) and against r (k* = 4)."""
    data = km_load(dirs)
    obs = {n: rr_observables(r) for n, r in data.items()}
    ref = km_load([os.path.join(RES, "knobmap_s3")])
    L = ["# CE LoRA toy: r-side gap and rho(sigma, h_GN) against the teacher-to-adapter rank ratio k*/r",
         "# Sweep G B128 T1125 (m 128, a 1.5, beta 0.15, N 144k), Blackwell (data fingerprint = REF). Driver "
         "scripts/toy/lora_teacher_ce_harden.py knobmap arms=rside grid=" + ",".join(f"{x:g}" for x in RR_GRID)
         + " seeds=0,1,2; records " + ", ".join(os.path.relpath(d, RES) for d in dirs) + ".",
         "# gap = L(nys_onesided_mfro) − L(nys_mfro), linear decay, each arm at its own tuned lr (seed-mean final KL over"
         " a 5-point x√2 grid), paired over seeds 0-2; Δ/KL and Δ/CE in %, signs = per-seed sign of Δ, sd = paired seed sd"
         " of Δ/KL in pp. LLM (Llama r256, Δ/CE): −0.23%.",
         "# rho = Spearman rho(sigma_i, h_GN,i) over the merged dW's top-r singular directions, seed mean, at t/T 0.25 and"
         " 1; 'med' = median over {nys_mfro, nys_onesided_mfro} x {m1, m2}; 'wh m1/m2' = nys_mfro alone. LLM +0.83 / +0.63.",
         "# W effective rank of sigma at t/T 1 (nys_mfro, seed mean, m1/m2): stable rank Σσ²/σ_max², participation"
         " ratio PR = (Σσ²)²/Σσ⁴. Both are bounded by r.",
         "# PREDICTION (written before the run): gap < 0 (identity better) for k*/r < 1, shrinking to 0 or > 0 as k*/r -> 1+;"
         " rho > 0 below 1 and < 0 at or above; PR ~ min(k*, r).", ""]
    # sanity
    L.append("## SANITY vs the knob map's 3-seed records (knobmap_s3; nys_mfro rho per module, same definition)")
    for n, (rn, _, _) in RR_SANITY.items():
        if n not in obs or rn not in ref:
            continue
        o, ro = obs[n], ref[rn]
        rt = km_observables(ro)
        rg = rt["O2 1s−wh (lin)"]
        rp = rt["O5 rho t/T 1"]["nys_mfro"]
        L.append(f"  {n:4s} gap here {o['gap_kl'] * 100:+.3f}% ({o['signs']}, lr* {o['lr'][0]:g}/{o['lr'][1]:g}) vs "
                 f"knob map {rg['v'] * 100:+.3f}% ({''.join('+' if x > 0 else '-' for x in rg['signs'])}, lr* "
                 f"{rg['lr'][0]:g}/{rg['lr'][1]:g}); paired seed sd here {o['sd'] / o['kl'][1] * 100:.3f} pp | rho_end "
                 f"wh m1/m2 here {o['probe'][('rho1', 'nys_mfro', 'm1')]:+.2f}/{o['probe'][('rho1', 'nys_mfro', 'm2')]:+.2f}"
                 f" vs {rp['m1']:+.2f}/{rp['m2']:+.2f}")
    L.append("")

    def row(n):
        o = obs[n]
        p = o.get("probe", {})
        med = lambda k: float(np.median([p[(k, op, m)] for op in ("nys_mfro", "nys_onesided_mfro") for m in ("m1", "m2")
                                         if (k, op, m) in p]))
        edge = "" if all(o["bracketed"]) else " EDGE:" + "/".join(
            nm for nm, bb in zip(("1s", "wh"), o["bracketed"]) if not bb)
        return (f"{o['knobs']['kstar']:>3d} {o['knobs']['r']:>3d} {o['knobs']['kstar'] / o['knobs']['r']:>6.3f} | "
                f"{o['gap_kl'] * 100:+7.3f} {o['gap_ce'] * 100:+8.4f} {o['signs']:>4s} {o['sd'] / o['kl'][1] * 100:6.3f} | "
                f"{med('rho25'):+6.2f} {med('rho1'):+6.2f} {p[('rho1', 'nys_mfro', 'm1')]:+6.2f}/{p[('rho1', 'nys_mfro', 'm2')]:+5.2f} | "
                f"{p[('sr', 'nys_mfro', 'm1')]:5.2f}/{p[('sr', 'nys_mfro', 'm2')]:5.2f} "
                f"{p[('pr', 'nys_mfro', 'm1')]:5.2f}/{p[('pr', 'nys_mfro', 'm2')]:5.2f} | "
                f"{o['lr'][0]:<8g} {o['lr'][1]:<8g}{edge or ' bracketed'} | KL* {o['kl'][1]:.4f}")
    hdr = (" k*   r   k*/r |  gap Δ/KL%  Δ/CE%  signs  sd pp | rho .25  rho 1  rho1 wh m1/m2 |  SR m1/m2   PR m1/m2  "
           "| lr* 1s   lr* wh   bracket | KL* wh")
    for title, keep, key in (("## Table 1: vs k* at r = 16", lambda o: o["knobs"]["r"] == 16, lambda o: o["knobs"]["kstar"]),
                             ("## Table 2: vs r at k* = 4", lambda o: o["knobs"]["kstar"] == 4, lambda o: o["knobs"]["r"])):
        L += [title, hdr]
        L += [row(n) for n in sorted((n for n in obs if keep(obs[n])), key=lambda n: key(obs[n]))]
        L.append("")
    L.append("## lr grids per setting (onesided | whitened)")
    for n in sorted(obs, key=lambda n: (obs[n]["knobs"]["r"], obs[n]["knobs"]["kstar"])):
        o = obs[n]
        L.append(f"  {n:5s} " + " ".join(f"{x:g}" for x in o["lrs"]["nys_onesided_mfro"]) + " | "
                 + " ".join(f"{x:g}" for x in o["lrs"]["nys_mfro"]) + f" | dir {os.path.relpath(data[n]['dir'], RES)}")
    txt = "\n".join(L) + "\n"
    open(out, "w").write(txt)
    print(txt)
    return obs


RS_SPLIT = 4                                           # rsnr readout: top-4 C eigendirections vs the other r - 4


def cmd_rsmech_report(dirs):
    """Mechanism test M text (appended to rankratio_summary.txt by the caller): (1) per arm the tuned lr, bracket,
    seed-mean final KL and the paired Δ against full whitening (nys_mfro) and identity (nys_onesided_mfro); (2) rsnr
    probe: step-energy share and median per-direction SNR in the top-RS_SPLIT vs the remaining eigendirections of
    C_B (A side) / C_A (B side), seed mean, per probed arm, t/T 0.25 and 1, modules m1 / m2."""
    import toy_llm_scorecard as sc
    data = km_load(dirs)
    L = ["## MECHANISM TEST M (r = 16, B128, 3 seeds; toy-local r-side direction whiteners, product estimator;"
         " lora_teacher_ce_batched nys_mfro_top{k} / nys_mfro_damp{δ}, CPU test tests/test_toy_ce_rside_ops.py)",
         "# top{k}: whiten the top-k eigendirections of C, constant (identity) on the rest; top0 = identity direction with"
         " the product estimator (== --cw_rside_direction identity, bit for bit); damp{δ}: (C + (δ0+δ) λ_max I)^-1/2;"
         " nys_mfro = full C^-1/2; nys_onesided_mfro = identity direction AND identity estimator.",
         "# (1) Δ = L(arm) − L(ref) at each arm's own tuned lr (5-point x√2 grid), paired seeds, Δ/KL in %; signs per seed.", ""]
    for n in sorted(data):
        runs = data[n]["rows"]["runs"]
        kst = runs[0]["knobs"]["kstar"]
        opts = []
        for r in runs:
            if r["opt"] not in opts:
                opts.append(r["opt"])
        T = {o: sc.toy_tune(runs, o, "linear") for o in opts}
        L.append(f"### {n}: k* = {kst}, r = {runs[0]['knobs']['r']}")
        L.append("  arm                  lr*       bracket  KL* (seed mean) | Δ vs full (nys_mfro)   | Δ vs identity (1s)")
        for o in opts:
            t = T[o]
            cells = []
            for ref in ("nys_mfro", "nys_onesided_mfro"):
                if o == ref:
                    cells.append("—".ljust(22))
                    continue
                ss = sorted(set(t["seeds"]) & set(T[ref]["seeds"]))
                d = [t["seeds"][s][0] - T[ref]["seeds"][s][0] for s in ss]
                cells.append(f"{np.mean(d) / T[ref]['best'] * 100:+.3f}% ({''.join('+' if x > 0 else '-' for x in d)})".ljust(22))
            L.append(f"  {o:20s} {t['lr']:<9g} {'yes' if t['bracketed'] else 'EDGE':8s} {t['best']:.5f}         | "
                     + " | ".join(cells))
        pr = data[n].get("probe")
        if pr is None:
            L.append("")
            continue
        L.append(f"  (2) rsnr: e_low = share of the realized step's energy outside the top-{RS_SPLIT} C eigendirections"
                 f" (uniform = {(16 - RS_SPLIT) / 16:.2f}); SNR = per-direction ||μ_j||²/s_j² of the B128 minibatch factor"
                 " gradient, median over the top-4 | over the rest. A side: C_B basis; B side: C_A basis. Seed mean.")
        L.append("  arm              t/T  | m1 A: e_low  SNR top|rest   | m1 B: e_low  SNR top|rest   | m2 A: e_low  SNR "
                 "top|rest   | m2 B: e_low  SNR top|rest")
        acc = {}
        for r in pr["runs"]:
            for p in r["probes"]:
                if p.get("kind") != "rsnr":
                    continue
                for m in ("m1", "m2"):
                    for sd in "AB":
                        e, s_ = np.asarray(p[m][f"e{sd}"]), np.asarray(p[m][f"snr{sd}"])
                        key = (r["opt"], round(p["frac"], 2), m, sd)
                        acc.setdefault(key, []).append((e[RS_SPLIT:].sum(), np.median(s_[:RS_SPLIT]),
                                                        np.median(s_[RS_SPLIT:])))
        for o in ("nys_mfro", "nys_mfro_top0", "nys_mfro_top4"):
            for f in (0.25, 1.0):
                if (o, f, "m1", "A") not in acc:
                    continue
                row = []
                for m in ("m1", "m2"):
                    for sd in "AB":
                        v = np.mean(acc[(o, f, m, sd)], axis=0)
                        row.append(f"{v[0]:.2f}  {v[1]:7.3g}|{v[2]:<8.3g}".ljust(27))
                L.append(f"  {o:16s} {f:<4g} | " + " | ".join(row))
        L.append("")
    return "\n".join(L) + "\n"


def cmd_knobmap_summary(out):
    """results/lora_teacher_ce/knobmap_summary.txt: sanity, gamma at init, then cmd_knobmap_report for the 1-seed screen
    (knobmap/), the pairwise interactions (knobmap/interact/, 1 seed) and the 3-seed confirmations (knobmap_s3/)."""
    import io
    import contextlib
    K = os.path.join(RES, "knobmap")
    san = json.load(open(os.path.join(K, "sanity.json")))
    g0 = json.load(open(os.path.join(K, "gamma0_ab.json")))
    parts = ["# CE LoRA toy knob -> observable map: summary (scripts/toy/lora_teacher_ce_harden.py knobmap_summary)",
             f"# SANITY: every new knob passed at its default, 27-cell sweep-G dimuon_mfro batch, bit-exact vs "
             f"ramp_runs_dimuon_mfro_B128 lr-0.55 linear cells: {san['bitwise']} {san['pairs']}",
             "# CPU tests: tests/test_toy_ce_knobmap.py (defaults bit-identical per knob; L = 4 batched == single-cell).",
             "# gamma at the init (merged-weight population gradient, CPU, gamma0_ab; LLM gamma_A 1.02, gamma_B 0.58):"]
    parts += [f"#   {r['setting']:7s} gammaA m1 {r['gammaA_m1']:+.2f} m2 {r['gammaA_m2']:+.2f} | gammaB m1 "
              f"{r['gammaB_m1']:+.2f} m2 {r['gammaB_m2']:+.2f}" for r in g0["rows"]]
    parts.append("")
    for title, d in (("SCREEN: one knob at a time, seed 0", K), ("INTERACTIONS: pairs, seed 0", os.path.join(K, "interact")),
                     ("CONFIRMATIONS: seeds 0-2 (paired; 'signs' = per-seed sign of Δ)", os.path.join(RES, "knobmap_s3"))):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cmd_knobmap_report(os.devnull, [d])
        parts += ["#" * 120, f"# {title}", "#" * 120, buf.getvalue()]
    open(out, "w").write("\n".join(parts))
    print(f"wrote {out}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sanity":
        cmd_sanity(sys.argv[2])
    elif cmd == "probe":
        cmd_probe(sys.argv[2], sys.argv[3:])
    elif cmd == "gamma0":
        cmd_gamma0(sys.argv[2])
    elif cmd == "gamma0_ab":
        cmd_gamma0_ab(sys.argv[2], sys.argv[3:])
    elif cmd == "report":
        cmd_report(sys.argv[2])
    elif cmd == "rows":
        cmd_rows(sys.argv[2], sys.argv[3:])
    elif cmd == "knobmap":                            # knobmap <out_dir> [seeds=0,1,2] [grid=0.5,...] <spec>...
        rest = sys.argv[3:]
        sd = next((tuple(int(x) for x in a.split("=")[1].split(",")) for a in rest if a.startswith("seeds=")), (0,))
        gr = next((tuple(float(x) for x in a.split("=")[1].split(",")) for a in rest if a.startswith("grid=")), GRID)
        cmd_knobmap(sys.argv[2], [a for a in rest if not a.startswith(("seeds=", "grid="))], sd, gr)
    elif cmd == "knobmap_report":                     # knobmap_report <out.txt> <record dir>...
        cmd_knobmap_report(sys.argv[2], sys.argv[3:])
    elif cmd == "rankratio_report":                   # rankratio_report <out.txt> <record dir>... (later dir wins)
        cmd_rankratio_report(sys.argv[2], sys.argv[3:])
    elif cmd == "rankratio_summary":                  # results/lora_teacher_ce/rankratio_summary.txt
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cmd_rankratio_report(os.path.join(RES, "rankratio_summary.txt"), [RR_DIR, os.path.join(RR_DIR, "pass2")])
        with open(os.path.join(RES, "rankratio_summary.txt"), "a") as f:
            f.write("\n" + cmd_rsmech_report([os.path.join(RR_DIR, "mech")]))
        print(open(os.path.join(RES, "rankratio_summary.txt")).read())
    elif cmd == "rsmech_report":                      # rsmech_report <out.txt> <record dir>...
        txt = cmd_rsmech_report(sys.argv[3:])
        open(sys.argv[2], "w").write(txt)
        print(txt)
    elif cmd == "knobmap_summary":
        cmd_knobmap_summary(sys.argv[2])
    elif cmd == "summary":
        cmd_summary(sys.argv[2:])
    else:
        raise SystemExit(__doc__)
