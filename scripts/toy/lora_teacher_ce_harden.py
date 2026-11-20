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


INT_KNOBS = ("kstar", "m", "N", "n_layers")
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


def parse_km_spec(spec):
    """'name:k=v,k=v' (or 'G') -> (name, problem overrides, lr scale). Key lrx scales every arm's lr centre."""
    name, _, kv = spec.partition(":")
    over, lrx = {}, 1.0
    for item in filter(None, kv.split(",")):
        k, v = item.split("=")
        if k == "lrx":
            lrx = float(v)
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
        base = mg.g_namespace(**over)
        meta = dict(setting=name, knobs=over, lrx=lrx, seeds=list(seeds), grid=list(grid), gpu=gpu, fingerprint=fp,
                    argv=sys.argv)
        if "km_rows" not in have:
            cells = []
            for op, sd, centre in KM_ARMS:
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
                                       step_compile=False, schedule="linear", sc_fracs=list(SC_FRACS), pers=True)
                     for op in KM_PROBE_OPTS for s in seeds]
            t0 = time.time()
            res = tb.run_batch(cells, "cuda", log_every=250)
            rec = dict(cmd="km_probe", sec=round(time.time() - t0, 1), cells=len(cells), runs=res,
                       t=time.strftime("%Y-%m-%d %H:%M:%S"), **meta)
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(dict(setting=name, phase="probe", sec=rec["sec"], cells=len(cells))), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sanity":
        cmd_sanity(sys.argv[2])
    elif cmd == "probe":
        cmd_probe(sys.argv[2], sys.argv[3:])
    elif cmd == "gamma0":
        cmd_gamma0(sys.argv[2])
    elif cmd == "report":
        cmd_report(sys.argv[2])
    elif cmd == "rows":
        cmd_rows(sys.argv[2], sys.argv[3:])
    elif cmd == "knobmap":                            # knobmap <out_dir> [seeds=0,1,2] <spec>...
        rest = sys.argv[3:]
        sd = next((tuple(int(x) for x in a.split("=")[1].split(",")) for a in rest if a.startswith("seeds=")), (0,))
        cmd_knobmap(sys.argv[2], [a for a in rest if not a.startswith("seeds=")], sd)
    elif cmd == "knobmap_report":
        import lora_teacher_ce_knobmap_report as kr
        kr.main(sys.argv[2:])
    elif cmd == "summary":
        cmd_summary(sys.argv[2:])
    else:
        raise SystemExit(__doc__)
