"""Global gradient SNR trajectory B/B_noise(t) and the lr-schedule ranking (linear vs cosine vs no-hold (1-t/T)^2) of
the CE LoRA toy, at sweep G and at one-knob moves from it, to find a setting whose SNR(t) shape and schedule ranking
match the LLM's (Llama-3.2-1B r256 OpenMathInstruct, Nystrom + merged rule).

SNR (results/alignment/scorecard.md row 5): B_noise = tr Sigma / ||gbar||^2 per toy EXAMPLE (sampled labels), from K
minibatch gradients of b fresh examples on a generator the training stream never sees (jackknife over `groups`;
lora_teacher_ce_abmap_cell.bnoise via the batched runner's bn_fracs probe; f = 0 via the same function on the init).
Per-step SNR at the run's batch = B m / B_noise_ex (B sequences of m independent examples; a toy sequence's noise is
1/m of an example's, so B_noise_seq = B_noise_ex / m and B / B_noise_seq is the same number). The LLM's B_noise is per
packed 2048-token sequence. Shape = SNR(f) / SNR(0.1).

Batched runner (lora_teacher_ce_batched.run_batch), eager optimizer steps, beta1 0.9, Blackwell only (data
fingerprint = lora_teacher_ce_zo.REF_FP). Schedules: linear (HF decay to 0), cos (lr (1+cos(pi t/T))/2), poly p = 2
(lr (1-t/T)^2, no hold), constant (SNR reference only).

Commands
  sanity <out.json>           (1) sweep-G dimuon_mfro B128 27-cell batch rebuilt in the G file order, B_noise probes
                              on its 3 lr-0.55 cells: finals equal the ramp sweep's linear cells bit for bit (a probe-
                              free 84-cell layout, so neither layout nor probe moves a trajectory) and radius_runs_G
                              within 1e-4 at lr <= 1 (that file's environment differs at the 1e-5 level); (2) the M2 B_noise record polora B128 m128
                              a1.5 lr1 seed0 f0.25 (abmap_m2_bn.jsonl, 3-cell compiled batch) re-measured with the
                              existing estimator (K 1024, b 16) -> same number; (3) the same state with this driver's
                              estimator (K, b below) -> within the existing SE; (4) cos / poly2 lr traces.
  snr <B> <out.jsonl>         STEP 1: nys_mfro and dimuon_mfro at their sweep-G tuned lr, seeds 0-2 linear + seed 0
                              constant, B_noise at BN_FRACS, plus f = 0 per seed.
  scan <name> <out.jsonl>     STEP 2: setting SETTINGS[name] (sweep G + overrides), B128, nys_mfro: {linear, cos,
                              poly2} x GRID x lr centre x seeds 0-2 in ONE batch (paired), B_noise on the seed-0 linear
                              cells and on a seed-0 constant cell at the centre lr, f = 0 on seed 0. Optional arm
                              override via env SNR_OPT (e.g. dimuon_mfro, centre SNR_CENTRE).
  summary                     tables -> stdout (results/lora_teacher_ce/snr_schedule_summary.txt)

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_snr_schedule.py sanity results/lora_teacher_ce/snr_schedule/sanity.json
"""
import json
import math
import os
import sys
import time

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results",
                   "lora_teacher_ce")
OUT = os.path.join(RES, "snr_schedule")
G_RUNS = os.path.join(RES, "radius_runs_G.jsonl")
M2_BN = os.path.join(RES, "abmap_m2_bn.jsonl")
RAMP_LIN = os.path.join(RES, "ramp_runs_dimuon_mfro_B128.jsonl")
TUNED = {("nys_mfro", 128): 1.0, ("nys_mfro", 16): 0.3, ("dimuon_mfro", 128): 0.55, ("dimuon_mfro", 16): 0.18}
SEEDS = (0, 1, 2)
BN_FRACS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
BN = dict(K=512, b=4096, groups=16)            # 2.1M examples per probe (the M2 probes: K 1024 x b 16 = 16k)
GRID = (0.35, 0.5, 0.71, 1.0, 1.41, 2.0, 2.83)
SCHEDS = {"lin": dict(schedule="linear"), "cos": dict(schedule="cos"), "quad": dict(schedule="poly", poly_p=2.0)}
# One-knob moves from sweep G (m 128, a 1.5, beta 0.15, kstar 16 = r, N 144000); value = (overrides, lr centre)
SETTINGS = {
    "G": ({}, 1.0),
    "k32": (dict(kstar=32), 1.0),
    "k64": (dict(kstar=64), 1.0),
    "b005": (dict(beta=0.05), 1.0),
    "bm01": (dict(beta=-0.1), 1.0),
    "a1": (dict(a=1.0), 1.0),
    "a2": (dict(a=2.0), 1.0),
    "m32": (dict(m=32), 0.71),
    "N72": (dict(N=72000), 1.0),
    "N288": (dict(N=288000), 1.0),
}
LLM = dict(  # results/alignment/scorecard.md row 5 / bnoise_llm.jsonl: per-step B/B_noise at B = 128 sequences
    f=[0.0, 0.056, 0.111, 1.0], snr=[14.1, 0.3271, 0.1752, 0.1843],
    note="LLM states: base; B16 linear trunk (lr 0.055 / 9000) steps 500, 1000; const-lr 0.03 B16 step 9000 (train "
         "tail; never-trained eval docs give ~2.3x larger B_noise, i.e. SNR ~0.08)")
LLM_SCHED = dict(lin=(0.34, 0.34823), cos=(0.34, 0.35260), quad=(0.51, 0.35707))
FP = None


def setup(dev_ok=False):
    global FP
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    name = torch.cuda.get_device_name(0)
    from ce_rng_device_check import fingerprint
    from lora_teacher_ce_zo import REF_FP
    FP = fingerprint()
    if not dev_ok:
        if "RTX PRO 6000 Blackwell" not in name:
            raise SystemExit(f"refusing to run on {name}: CE-toy data depend on the GPU model; Blackwell only")
        if FP != REF_FP:
            raise SystemExit(f"data fingerprint {FP!r} != reference {REF_FP!r}")
    os.makedirs(OUT, exist_ok=True)


def base_ns(**over):
    import ce_mgd as mg
    return mg.g_namespace(**over)


def spec(base, d):
    import lora_teacher_ce_batched as tb
    return tb.cell_namespace(base, **d)


def bn_init(base, seed, K, b, groups):
    """B_noise at the init (B = 0 adapter) of seed `seed`, probe generator 7_000_000 + seed (the runner's rule at t = 0)."""
    import torch
    import lora_teacher_ce as ce
    from lora_teacher_ce_abmap_cell import bnoise
    pb = ce.make_problem(base, "cuda")
    net = ce.Net(base.d_in, base.d_h, base.V, base.r, seed).cuda()
    params = [net.m1.lora_A["default"].weight, net.m2.lora_A["default"].weight,
              net.m1.lora_B["default"].weight, net.m2.lora_B["default"].weight]
    gen = torch.Generator(device="cuda").manual_seed(7_000_000 + seed)
    r = bnoise(net, pb, base, params, K, b, groups, gen)
    r.update(kind="bnoise", step=0, frac=0.0, kl=ce.evaluate(net, pb)[0], seed=seed, K=K, b=b)
    return r


def log(path, rec):
    import torch
    rec = dict(rec, gpu=torch.cuda.get_device_name(0), fingerprint=FP, t=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def cmd_sanity(out_path, dev_ok=False):
    import torch
    import lora_teacher_ce_batched as tb
    setup(dev_ok)
    rep = dict(gpu=torch.cuda.get_device_name(0), fingerprint=FP, checks={})
    ok = True
    # (1) sweep-G dimuon_mfro B128 batch (worker 34), file order, eager; probes on the lr-0.55 cells
    g = [json.loads(l) for l in open(G_RUNS)]
    rows = [r for r in g if r["opt"] == "dimuon_mfro" and r["B"] == 128 and r["worker"] == 34]
    assert len(rows) == rows[0]["batch_size"] == 27
    base = base_ns()
    cells = []
    for r in rows:
        d = dict(opt=r["opt"], B=r["B"], m=r["m"], lr=r["lr"], seed=r["seed"], beta1=None, step_compile=False)
        if r["lr"] == 0.55:
            d.update(bn_fracs=[0.25], K=1024, b=16, groups=16)
        cells.append(spec(base, d))
    t0 = time.time()
    res = tb.run_batch(cells, "cuda")
    sec = time.time() - t0
    # The G file was written in an environment whose fp results differ from today's (the code AT the G commit
    # bbe02fab gives today's numbers, not the file's: logs/dbg_*.log), so bit-for-bit is checked against the later
    # ramp-sweep linear cells (ramp_runs_dimuon_mfro_B128.jsonl, w = 0, an 84-cell layout) and G diffs are reported.
    ramp = {(r["lr"], r["seed"]): r for r in map(json.loads, open(RAMP_LIN))
            if r["knobs"].get("schedule") == "linear" or (r["knobs"].get("schedule") == "ramp" and r["knobs"].get("ramp_w") == 0.0)}
    hit = [(a, ramp[(a["lr"], a["seed"])]) for a in res if (a["lr"], a["seed"]) in ramp]
    bn = [p for a in res for p in a.get("probes", []) if p.get("kind") == "bnoise"]
    rep["checks"]["g_repro"] = dict(
        cells=len(rows), sec=round(sec, 1), ramp_cells=len(hit),
        ramp_finals_bitwise=bool(hit) and all(a["final"] == b["final"] for a, b in hit),
        ramp_pairs=[(a["lr"], a["seed"], a["final"], b["final"]) for a, b in hit],
        g_n_bitwise=sum(a["final"] == r["final"] for a, r in zip(res, rows)),
        g_diff_e4={f"{r['lr']}/{r['seed']}": round((a["final"] - r["final"]) * 1e4, 4) for a, r in zip(res, rows)},
        g_max_abs_diff_lr_le_1=max(abs(a["final"] - r["final"]) for a, r in zip(res, rows) if r["lr"] <= 1.0),
        probe_B_over_Bnoise=[round(p["B_over_Bnoise"], 4) for p in bn],
        probe_B_noise=[(round(p["B_noise"], 1), round(p["B_noise_se"], 1)) for p in bn])
    ok &= rep["checks"]["g_repro"]["ramp_finals_bitwise"] and rep["checks"]["g_repro"]["g_max_abs_diff_lr_le_1"] < 1e-4
    print(json.dumps(rep["checks"]["g_repro"]), flush=True)
    # (2)+(3) M2 B_noise record, polora B128 m128 a1.5 lr1 seed0 f0.25, in its 3-cell (a 1, 1.5, 2) compiled batch
    m2 = [json.loads(l) for l in open(M2_BN)]
    rows = [r for r in m2 if r["opt"] == "polora" and r["B"] == 128 and r["knobs"]["m"] == 128]
    assert len(rows) == rows[0]["batch_size"] == 3
    target = next(r for r in rows if r["knobs"]["a"] == 1.5)
    tp = next(p for p in target["probes"] if p.get("kind") == "bnoise")
    for tag, est in (("m2_estimator", dict(K=1024, b=16, groups=16)), ("this_estimator", BN)):
        cells = [spec(base_ns(a=r["knobs"]["a"], beta=r["knobs"]["beta"], m=128),
                      dict(opt="polora", B=128, m=128, lr=r["lr"], seed=r["seed"], beta1=None, bn_fracs=[0.25], **est))
                 for r in rows]
        t0 = time.time()
        res = tb.run_batch(cells, "cuda")
        sec = time.time() - t0
        a_ = next(x for x, r in zip(res, rows) if r["knobs"]["a"] == 1.5)
        p = next(q for q in a_["probes"] if q.get("kind") == "bnoise")
        chk = dict(sec=round(sec, 1), step_compiled=a_["step_compiled"], final=a_["final"],
                   final_ref=target["final"], final_bitwise=a_["final"] == target["final"],
                   B_noise=p["B_noise"], B_noise_se=p["B_noise_se"], ref=tp["B_noise"], ref_se=tp["B_noise_se"],
                   B_over_Bnoise=p["B_over_Bnoise"], ref_B_over_Bnoise=tp["B_over_Bnoise"])
        if tag == "m2_estimator":
            chk["bnoise_bitwise"] = p["B_noise"] == tp["B_noise"]
            ok &= chk["bnoise_bitwise"] or abs(p["B_noise"] - tp["B_noise"]) < 2 * tp["B_noise_se"]
        else:
            chk["z_vs_ref"] = (p["B_noise"] - tp["B_noise"]) / math.hypot(tp["B_noise_se"], p["B_noise_se"])
            ok &= abs(chk["z_vs_ref"]) < 3
        rep["checks"][tag] = chk
        print(tag, json.dumps(chk), flush=True)
    # (4) lr traces of the scan schedules at T 1125
    T = 1125
    tr = {}
    for k, sd in SCHEDS.items():
        c = spec(base_ns(), dict(opt="nys_mfro", B=128, m=128, lr=1.0, seed=0, beta1=None, **sd))
        lrs = tb.lr_schedule(c, T)
        tr[k] = [round(lrs[t], 6) for t in (0, T // 4, T // 2, 3 * T // 4, T - 1)]
    ts = (0, T // 4, T // 2, 3 * T // 4, T - 1)
    want = dict(lin=[round((T - t) / T, 6) for t in ts], cos=[round((1 + math.cos(math.pi * t / T)) / 2, 6) for t in ts],
                quad=[round(((T - t) / T) ** 2, 6) for t in ts])
    rep["checks"]["lr_traces"] = dict(got=tr, want=want, ok=all(
        max(abs(u - v) for u, v in zip(tr[k], want[k])) < 2e-6 for k in want))
    ok &= rep["checks"]["lr_traces"]["ok"]
    rep["all_ok"] = bool(ok)
    with open(out_path, "w") as f:
        json.dump(rep, f, indent=1)
    print("SANITY", "PASS" if ok else "FAIL", flush=True)
    if not ok:
        raise SystemExit(1)


def run_and_log(cells, out, meta, init_seeds, base):
    import torch
    import lora_teacher_ce_batched as tb
    torch.cuda.synchronize()
    t0 = time.time()
    inits = [bn_init(base, s, **BN) for s in init_seeds]
    torch.cuda.synchronize()
    sec_probe = (time.time() - t0) / max(1, len(init_seeds))
    torch.cuda.synchronize()
    t0 = time.time()
    res = tb.run_batch(cells, "cuda", log_every=200)
    torch.cuda.synchronize()
    sec = time.time() - t0
    log(out, dict(meta, cells=len(cells), sec=round(sec, 1), sec_per_probe=round(sec_probe, 2), inits=inits, runs=res,
                  peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2)))


def cmd_snr(B, out, dev_ok=False, T_short=None):
    B = int(B)
    setup(dev_ok)
    over = {} if T_short is None else dict(N=int(T_short) * B)
    base = base_ns(**over)
    cells = []
    for op in ("nys_mfro", "dimuon_mfro"):
        lr = TUNED[(op, B)]
        for s in SEEDS:
            cells.append(spec(base, dict(opt=op, B=B, m=base.m, lr=lr, seed=s, beta1=None, step_compile=False,
                                         schedule="linear", bn_fracs=list(BN_FRACS), **BN)))
        cells.append(spec(base, dict(opt=op, B=B, m=base.m, lr=lr, seed=0, beta1=None, step_compile=False,
                                     schedule="constant", bn_fracs=list(BN_FRACS), **BN)))
    run_and_log(cells, out, dict(cmd="snr", B=B, knobs=over, tuned={f"{k[0]}@{k[1]}": v for k, v in TUNED.items()}, bn=BN), SEEDS, base)


def cmd_scan(name, out, dev_ok=False, T_short=None):
    setup(dev_ok)
    over, centre = SETTINGS[name]
    op = os.environ.get("SNR_OPT", "nys_mfro")
    centre = float(os.environ.get("SNR_CENTRE", centre))
    B = 128
    over = dict(over)
    if T_short is not None:
        over["N"] = int(T_short) * B
    base = base_ns(**over)
    cells = []
    for sk, sd in SCHEDS.items():
        for mult in GRID:
            for s in SEEDS:
                d = dict(opt=op, B=B, m=base.m, lr=round(centre * mult, 6), seed=s, beta1=None, step_compile=False,
                         **sd)
                if sk == "lin" and s == 0:
                    d.update(bn_fracs=list(BN_FRACS), **BN)
                cells.append(spec(base, d))
    cells.append(spec(base, dict(opt=op, B=B, m=base.m, lr=centre, seed=0, beta1=None, step_compile=False,
                                 schedule="constant", bn_fracs=list(BN_FRACS), **BN)))
    run_and_log(cells, out, dict(cmd="scan", setting=name, knobs=over, opt=op, centre=centre, grid=GRID, bn=BN),
                (0,), base)


# ---------------------------------------------------------------------------------------------------- summary
def _bn_traj(run, inits):
    """[(f, B/B_noise per step, B_noise_ex, se)] for one run record, f = 0 from the init of its seed."""
    out = []
    for i in inits:
        if i["seed"] == run["seed"]:
            out.append((0.0, run["B_ex"] / i["B_noise"], i["B_noise"], i["B_noise_se"]))
    for p in run.get("probes", []):
        if p.get("kind") == "bnoise":
            f = min(BN_FRACS, key=lambda x: abs(x - p["frac"]))     # nominal frac (step = round(f T))
            out.append((f, p["B_over_Bnoise"], p["B_noise"], p["B_noise_se"]))
    return out


def _paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    m = sum(d) / len(d)
    se = (sum((x - m) ** 2 for x in d) / (len(d) - 1)) ** 0.5 / len(d) ** 0.5
    return m, se


def _vertex(xs, ys):
    """Quadratic vertex in ln lr through the best grid point and its two neighbours (None at an edge)."""
    j = min(range(len(ys)), key=lambda i: ys[i])
    if j == 0 or j == len(ys) - 1:
        return None, None
    x = [math.log(v) for v in xs[j - 1:j + 2]]
    y = ys[j - 1:j + 2]
    den = (x[0] - x[1]) * (x[0] - x[2]) * (x[1] - x[2])
    A = (x[2] * (y[1] - y[0]) + x[1] * (y[0] - y[2]) + x[0] * (y[2] - y[1])) / den
    Bc = (x[2] ** 2 * (y[0] - y[1]) + x[1] ** 2 * (y[2] - y[0]) + x[0] ** 2 * (y[1] - y[2])) / den
    C = (x[1] * x[2] * (x[1] - x[2]) * y[0] + x[2] * x[0] * (x[2] - x[0]) * y[1] + x[0] * x[1] * (x[0] - x[1]) * y[2]) / den
    if A <= 0:
        return None, None
    xv = -Bc / (2 * A)
    return math.exp(xv), C - Bc * Bc / (4 * A)


def schedule_table(rec):
    """Per schedule: lr grid means, best lr, bracket status, vertex; paired diffs of the best cells."""
    runs = rec["runs"]
    by = {}
    for r in runs:
        sk = {"linear": "lin", "cos": "cos", "poly": "quad"}.get(r["knobs"]["schedule"])
        if sk is None:
            continue
        by.setdefault(sk, {}).setdefault(r["lr"], {})[r["seed"]] = r["final"] if r["final"] is not None else math.inf
    out = {}
    for sk, d in by.items():
        lrs = sorted(d)
        means = [sum(d[l][s] for s in SEEDS) / len(SEEDS) for l in lrs]
        j = min(range(len(lrs)), key=lambda i: means[i])
        st = "bracketed" if 0 < j < len(lrs) - 1 else ("EDGE-low" if j == 0 else "EDGE-high")
        vx, vy = _vertex(lrs, means) if all(math.isfinite(m) for m in means[max(0, j - 1):j + 2]) else (None, None)
        out[sk] = dict(lrs=lrs, means=means, best_lr=lrs[j], best=means[j], status=st, per_seed=[d[lrs[j]][s] for s in SEEDS],
                       vertex_lr=vx, vertex=vy)
    return out


def fmt_traj(rows, fr):
    """Mean over records of per-step SNR at each frac, and its ratio to f = 0.1."""
    acc = {}
    for tr in rows:
        for f, v, _, _ in tr:
            acc.setdefault(f, []).append(v)
    m = {f: sum(v) / len(v) for f, v in acc.items()}
    ref = m.get(0.1)
    return [(f, m.get(f), (m[f] / ref) if (f in m and ref) else None) for f in fr]


def cmd_summary():
    FR = (0.0,) + BN_FRACS
    out = ["# CE toy SNR(t) and lr-schedule ranking vs the LLM. Driver scripts/toy/lora_teacher_ce_snr_schedule.py; "
           "records results/lora_teacher_ce/snr_schedule/*.jsonl.",
           "# SNR = B m / B_noise_ex per step (B sequences x m examples; = B / B_noise per sequence), B_noise = tr Sigma / "
           "||gbar||^2 (scorecard row 5), jackknife estimator lora_teacher_ce_abmap_cell.bnoise, "
           f"K {BN['K']} x b {BN['b']} examples per probe. shape = SNR(f) / SNR(0.1).", ""]
    s = os.path.join(OUT, "sanity.json")
    if os.path.exists(s):
        out.append("## SANITY " + json.dumps(json.load(open(s))["checks"]))
        out.append("")
    llm = dict(zip(LLM["f"], LLM["snr"]))
    out.append("## LLM (B128-scaled per-step SNR, Nystrom): " + ", ".join(
        f"f={f:g}: {v:.3g} (shape {v / llm[0.111]:.2g})" for f, v in llm.items()) + "   [" + LLM["note"] + "]")
    out.append("## LLM schedule ranking (B128 Nystrom merged rule, 1 seed, lr brackets running): " + ", ".join(
        f"{k} lr {v[0]} -> {v[1]}" for k, v in LLM_SCHED.items()))
    out.append("")
    for path in sorted(os.listdir(OUT)):
        if not path.endswith(".jsonl"):
            continue
        for l in open(os.path.join(OUT, path)):
            rec = json.loads(l)
            hdr = f"### {path} cmd={rec['cmd']} " + (f"setting={rec.get('setting')} " if rec["cmd"] == "scan" else "") + \
                f"B={rec.get('B', 128)} knobs={rec['knobs']} opt={rec.get('opt', 'nys_mfro,dimuon_mfro')} cells={rec['cells']} " \
                f"sec={rec['sec']} gpu={rec['gpu'][-24:]}"
            out.append(hdr)
            inits = rec["inits"]
            groups = {}
            for r in rec["runs"]:
                if any(p.get("kind") == "bnoise" for p in r.get("probes", [])):
                    groups.setdefault((r["opt"], r["knobs"]["schedule"], r["lr"]), []).append(_bn_traj(r, inits))
            out.append(f"  {'opt':>12} {'sched':>8} {'lr':>6} {'n':>2} | " + " ".join(f"f={f:<5g}" for f in FR) +
                       " | shape end/0.1  min..max over f>=0.1")
            for (op, sc, lr), trs in sorted(groups.items(), key=str):
                t = fmt_traj(trs, FR)
                shp = [x[2] for x in t if x[0] >= 0.1 and x[2] is not None] or [float("nan")]
                end = t[-1][2]
                out.append(f"  {op:>12} {sc:>8} {lr:6.3g} {len(trs):2d} | " +
                           " ".join(f"{(x[1] if x[1] is not None else float('nan')):7.3g}" for x in t) +
                           f" | {end if end is not None else float('nan'):.3g}  {min(shp):.3g}..{max(shp):.3g}")
                out.append(f"  {'':>12} {'shape':>8} {'':>6} {'':>2} | " +
                           " ".join(f"{(x[2] if x[2] is not None else float('nan')):7.3g}" for x in t))
            if rec["cmd"] == "scan":
                tab = schedule_table(rec)
                for sk in ("lin", "cos", "quad"):
                    if sk not in tab:
                        continue
                    v = tab[sk]
                    out.append(f"  {sk:>5}: " + " ".join(f"{l:.3g}:{m:.6f}" for l, m in zip(v["lrs"], v["means"])) +
                               f"  best lr {v['best_lr']:.3g} {v['best']:.6f} {v['status']}" +
                               (f" vertex {v['vertex_lr']:.3g} {v['vertex']:.6f}" if v["vertex"] else ""))
                if "lin" in tab:
                    for sk in ("cos", "quad"):
                        if sk in tab:
                            m, se = _paired(tab[sk]["per_seed"], tab["lin"]["per_seed"])
                            out.append(f"  tuned {sk} - tuned lin = {m * 1e4:+.2f} +- {se * 1e4:.2f} e-4 (paired, 3 seeds)")
                    if "cos" in tab and "quad" in tab:
                        m, se = _paired(tab["quad"]["per_seed"], tab["cos"]["per_seed"])
                        out.append(f"  tuned quad - tuned cos = {m * 1e4:+.2f} +- {se * 1e4:.2f} e-4")
                    rank = sorted(tab, key=lambda k: tab[k]["best"])
                    out.append("  ranking (best first): " + " < ".join(rank) +
                               ("   [LLM order lin < cos < quad]" if rank == ["lin", "cos", "quad"] else ""))
            out.append("")
    print("\n".join(out))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    dev = os.environ.get("SNR_DEV") == "1"            # code-path smoke off Blackwell (numbers not comparable)
    if cmd == "sanity":
        cmd_sanity(args[0], dev)
    elif cmd == "snr":
        cmd_snr(args[0], args[1], dev, os.environ.get("SNR_TSHORT"))
    elif cmd == "scan":
        cmd_scan(args[0], args[1], dev, os.environ.get("SNR_TSHORT"))
    elif cmd == "summary":
        cmd_summary()
