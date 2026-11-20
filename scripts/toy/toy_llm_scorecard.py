"""Toy-vs-LLM alignment scorecard: quantities measured the same way in the CE LoRA toy (scripts/toy/lora_teacher_ce.py)
and in the LLM (Llama-3.2-1B, r=256, OpenMathInstruct packed, linear decay to 0, B16 = 9000 steps, B128 = 1125 steps).

Inputs (all on disk): LLM eval curves in logs/<group>/run_info/logs/log_*.out (JSON lines, `eval_loss`); LLM critical
sharpness in logs/sharpA_llama32_openmath_r256 (`precond_sharpness` events); toy runs in results/lora_teacher_ce/
(cal_a1.jsonl, schedules_runs.jsonl, center_runs.jsonl, center_summary.txt, horizon_*N*.jsonl); new measurements in
results/alignment/ (toy_probes.jsonl from lora_teacher_ce_scorecard.py, bnoise_llm.jsonl from
scripts/diag/bnoise_llm.py, llm_L0.json).

    python scripts/toy/toy_llm_scorecard.py      # writes results/alignment/scorecard.{json,md}
"""
import collections
import glob
import json
import math
import os
import re
import statistics as st

from lora_teacher_summary import parabola_opt
from ml_utils.rootdir import setup_root

ROOT = str(setup_root(__file__))
TOY = os.path.join(ROOT, "results/lora_teacher_ce")
OUT = os.path.join(ROOT, "results/alignment")

LLM_GROUPS = {   # (opt, B) -> groups; only linear-decay-to-0, warmup 0, full-horizon runs are kept (filter below)
    ("nys", 16): ["lowrank_linear_llama32_openmath_r256_k256", "lowrank_linear_llama32_openmath_r256_k256_lrbracket"],
    ("polora", 16): ["rebuttal_lin0_polora_llama32_openmath_r256"],
    ("dimuon", 16): ["lin0_dimuon_llama32_openmath_r256"],
    ("nys", 128): ["bsz_lowrank_lin0_k256_llama32_openmath_r256_b128",
                   "bsz_lowrank_lin0_k256_llama32_openmath_r256_b128_ext",
                   "bsz_lowrank_lin0_k256_llama32_openmath_r256_b128_ext2"],
    ("nys_fr", 128): ["bsz_lowrank_lin0_k256_llama32_openmath_r256_b128_tok"],
    ("polora", 128): ["bsz_kldiag_lin0_llama32_openmath_r256_b128", "bsz_kldiag_lin0_llama32_openmath_r256_b128_hi"],
    ("dimuon", 128): ["bsz_dimuon_lin0_llama32_openmath_r256_b128"],
    ("nys_c", 16): ["lowrank_center_linear_llama32_openmath_r256_k256"],
    ("nys_c", 128): ["bsz_lowrank_center_lin0_k256_llama32_openmath_r256_b128"],
}
T_LLM = {16: 9000, 128: 1125}
LABEL_TOK = 1469   # mean supervised (labels != -100) tokens per packed 2048 sequence, 256 rows at the B_noise draw offset


def read_log(path):
    cfg, ev, sharp = None, {}, []
    with open(path) as fh:
        for line in fh:
            if not line.startswith("{"):
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if cfg is None and "_cli_args" in d:
                cfg = d["_cli_args"]
            elif d.get("event") == "eval":
                ev[d["step"]] = d["eval_loss"]
            elif d.get("event") == "precond_sharpness":
                sharp.append(d)
    return cfg, ev, sharp


def linear_to_zero(c):
    if c["lr_scheduler_type"] == "linear":
        return True
    return (c["lr_scheduler_type"] == "warmup_stable_decay" and c.get("lr_decay_frac") == 1.0
            and c.get("lr_decay_type") == "linear")


def load_llm():
    runs = []
    for (opt, B), groups in LLM_GROUPS.items():
        for g in groups:
            for f in sorted(glob.glob(os.path.join(ROOT, "logs", g, "run_info/logs/log_*.out"))):
                c, ev, _ = read_log(f)
                bsz = c["batch_size"] * c["grad_accum_steps"]
                T = c["max_steps"]
                if bsz != B or T != T_LLM[B] or c["warmup_steps"] != 0 or not linear_to_zero(c) or T not in ev:
                    continue
                assert c["lora_r"] == 256 and "openmath" in c["data_dir"] and "Llama-3.2-1B" in c["model_name"]
                assert bool(c.get("cw_center_stats")) == (opt == "nys_c"), f
                runs.append(dict(opt=opt, B=B, lr=c["lr"], T=T, curve=sorted(ev.items()), final=ev[T],
                                 src=os.path.relpath(f, ROOT), refresh=c.get("lowrank_refresh_every")))
    return runs


def load_toy(path, schedule="linear"):
    rows = []
    for line in open(path):
        r = json.loads(line)
        if r.get("schedule", "linear") == schedule and r.get("final") is not None:
            rows.append(r)
    return rows


def at(curve, frac, T):
    """loss at step frac*T, linear interpolation between recorded points; (0, L0) must already be in curve."""
    s = frac * T
    pts = sorted(curve)
    for (s0, y0), (s1, y1) in zip(pts, pts[1:]):
        if s0 <= s <= s1:
            return y0 + (y1 - y0) * (s - s0) / (s1 - s0) if s1 > s0 else y0
    raise ValueError(f"step {s} outside curve")


def mean(xs):
    return sum(xs) / len(xs)


def cells(rows):
    """{(opt, B): {lr: [rows]}}"""
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        out[(r["opt"], r["B"])][r["lr"]].append(r)
    return out


def tune(cl):
    """{(opt, B): dict(best, lr, eta, bracketed)} from seed-mean final loss; eta = parabola vertex in ln lr."""
    res = {}
    for k, g in cl.items():
        lrs = sorted(g)
        ys = [mean([r["final"] for r in g[l]]) for l in lrs]
        i = min(range(len(ys)), key=lambda j: ys[j])
        eta, br = parabola_opt([math.log(l) for l in lrs], ys) if len(lrs) >= 3 else (lrs[i], False)
        res[k] = dict(best=ys[i], lr=lrs[i], eta=eta, bracketed=bool(br and 0 < i < len(ys) - 1),
                      grid={l: round(y, 4) for l, y in zip(lrs, ys)}, n={l: len(g[l]) for l in lrs})
    return res


def aligned(t, l, tol=2.0):
    if t is None or l is None or not (math.isfinite(t) and math.isfinite(l)):
        return "n/a"
    if t == 0 or l == 0 or (t > 0) != (l > 0):
        return "NO (sign)"
    r = abs(t) / abs(l)
    return "yes" if 1 / tol <= r <= tol else f"NO (toy/LLM = {r:.2g})"


VERDICTS_F = os.path.join(OUT, "verdicts.md")   # hand-written verdicts, appended to scorecard.md
VERDICTS = open(VERDICTS_F).read() if os.path.exists(VERDICTS_F) else ""


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def write_md(rows, extra):
    L = ["# Toy-vs-LLM alignment scorecard", "",
         "Generated by `python scripts/toy/toy_llm_scorecard.py` (inputs listed in its docstring). Toy = CE LoRA "
         "teacher-student (`scripts/toy/lora_teacher_ce.py`, cal_a1 settings, toy loss = held-out KL unless noted); "
         "LLM = Llama-3.2-1B r=256 OpenMathInstruct packed, linear decay to 0 (loss = held-out CE). Aligned = same "
         "sign and |toy/LLM| within 2×.", "",
         "| row | quantity | definition | toy | LLM | aligned? | notes | source |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['row']} | {r['name']} | {r['definition']} | {fmt(r['toy'])} | {fmt(r['llm'])} | "
                 f"{r['aligned']} | {r['note']} | {r['src']} |")
    L += ["", "## B_noise detail", "", "LLM (layers 4 and 11, all 7 modules, per packed sequence; "
          f"≈{extra.get('llm_label_tokens_per_seq')} supervised tokens per sequence):", "",
          "| state | split | mean draw loss | B_noise all | L4 | L11 | A side | B side |", "|---|---|---|---|---|---|---|---|"]
    for b in extra["bnoise_llm"]:
        L.append(f"| {b['tag']} | {b.get('split', 'train')} | {b['loss']:.4f} | " + " | ".join(
            f"{b[k][0]:.1f} ± {b[k][1]:.1f}" for k in ("all", "L4", "L11", "sideA", "sideB")) + " |")
    L += ["", "Toy (per example, all four factors; ± = jackknife; ‖ḡ‖² estimator / population ‖ḡ‖² in last column):",
          "", "| opt | B | lr | f | KL | B_noise | est/pop ‖ḡ‖² |", "|---|---|---|---|---|---|---|"]
    for t in extra["bnoise_toy"]:
        for f_, kl, bn, se, g2, g2p in t["pts"]:
            L.append(f"| {t['opt']} | {t['B']} | {t['lr']} | {f_} | {kl:.3f} | {bn:.0f} ± {se:.0f} | {g2 / g2p:.3f} |")
    s_ = extra["sigma_llm_seed"]
    L += ["", f"Seed σ: LLM {', '.join(f'{v:.5f}' for v in s_['values'])} ({s_['src']}); project SIGMA "
          f"{s_['project_SIGMA']}. Toy: per-seed paired gaps in row 1 notes.", ""]
    if extra.get("harden_md"):
        L += ["", "## Hardening rows T1–T7 (B128; `harden_rows`)", "",
              "LLM = Llama-3.2-1B r256 B128 Nyström merged rule unless stated (logs and "
              "`results/sigma_curvature/wsd_b128`); toy = `scripts/toy/lora_teacher_ce_harden.py` records. Relative gaps: "
              "LLM Δ/CE (held-out CE, irreducible floor unknown); toy both Δ/CE and Δ/KL with the teacher entropy H.", "",
              extra["harden_md"], ""]
    L += [VERDICTS]
    open(os.path.join(OUT, "scorecard.md"), "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------------------------------------- hardening rows T1-T7
# LLM side: Llama-3.2-1B r256 OpenMath, B128, Nystrom (kl-lowrank-polar-lora) unless stated; every number read from the
# run logs or the WSD-trajectory outputs below. Toy side: lora_teacher_ce_harden.py records (rows / probe commands).
HARDEN_LLM_GROUPS = {   # (arm, schedule) -> log groups (B128, T 1125)
    ("nys_onesided_mfro", "linear"): ["mfro_lowrank_lin0_onesided_k256_llama32_openmath_r256_b128",
                                      "mfro_lowrank_lin0_onesided_lrbr_k256_llama32_openmath_r256_b128"],
    ("nys_onesided_mfro", "wsd"): ["mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128"],
    ("nys_mfro", "linear"): ["mfro_lowrank_lin0_k256_llama32_openmath_r256_b128",
                             "mfro_lowrank_lin0_k256_llama32_openmath_r256_b128_hi"],
    ("nys_mfro", "cos"): ["mfro_lowrank_cos_k256_llama32_openmath_r256_b128",
                          "mfro_lowrank_cos_lrbr_k256_llama32_openmath_r256_b128"],
    ("nys_mfro", "poly"): ["mfro_lowrank_hold0sq_lr051_k256_llama32_openmath_r256_b128",
                           "mfro_lowrank_hold0sq_lrbr_k256_llama32_openmath_r256_b128"],
    ("nys", "linear"): LLM_GROUPS[("nys", 128)],
    ("dimuon", "linear"): LLM_GROUPS[("dimuon", 128)],
    ("dimuon_mfro", "linear"): ["mfro_dimuon_lin0_llama32_openmath_r256_b128",
                                "mfro_dimuon_lin0_llama32_openmath_r256_b128_lo"],
}
WSD_ROOT = os.path.join(ROOT, "results/sigma_curvature/wsd_b128")
WSD_TASK = 1            # the tuned lr (0.2) of the WSD50 trajectory run
LLM_PP_FLOOR = 1e-6     # scripts/diag/sigma_curvature.py LAM_FLOOR (part 4)
TOY_PP_FLOOR = 1e-7     # lora_teacher_ce_sigma_curv.LAM_FLOOR


def llm_tuned(groups):
    """min over lr of the final (step-1125) eval loss across the groups' B128 runs; bracketed = interior optimum."""
    v = {}
    for g in groups:
        for f in sorted(glob.glob(os.path.join(ROOT, "logs", g, "run_info/logs/log_*.out"))):
            c, ev, _ = read_log(f)
            T = c["max_steps"]
            if T != 1125 or c["batch_size"] * c["grad_accum_steps"] != 128 or T not in ev or c["warmup_steps"] != 0:
                continue
            v[c["lr"]] = ev[T]
    lrs = sorted(v)
    b = min(lrs, key=lambda l: v[l])
    return dict(best=v[b], lr=b, bracketed=0 < lrs.index(b) < len(lrs) - 1, grid={l: round(v[l], 5) for l in lrs})


def _ols(x, y):
    import numpy as np
    xc, yc = x - x.mean(), y - y.mean()
    return float((xc * yc).sum() / (xc * xc).sum())


def pp_fit(lam, g, d, floor):
    """gamma (log g on log lam) and p (log d/g = -2p log lam) over lam > floor lam_max (sigma_curvature.pp_fit)."""
    import numpy as np
    lam, g, d = (np.asarray(x, float) for x in (lam, g, d))
    m = (lam > floor * lam.max()) & (g > 0) & (d > 0)
    x = np.log(lam[m])
    return dict(gamma=_ols(x, np.log(g[m])), p=-_ols(x, np.log(d[m] / g[m])) / 2)


def llm_traj():
    """WSD50 B128 trajectory (task WSD_TASK): per step median rho(sigma, h^GN), median gamma/p per side over the 112
    matrices, median s_pi over the 8 persist sides (basis at the last step, origin = init), SNR = 128 / B_noise."""
    import numpy as np
    d = os.path.join(WSD_ROOT, f"task_{WSD_TASK}")
    summ = json.load(open(os.path.join(d, "llm_summary.json")))
    meta = json.load(open(os.path.join(d, "llm_meta.json")))
    n = len(meta["names"])
    out = {}
    for lb, ck in meta["ckpts"].items():
        st_ = ck["step"]
        z = np.load(os.path.join(d, f"p4_{lb}_step{st_}.npz"))
        fits = {s: [pp_fit(z[f"{i}/lam_{s}"], z[f"{i}/g_{s}"], z[f"{i}/d_{s}"], LLM_PP_FLOOR) for i in range(n)]
                for s in "AB"}
        out[st_] = dict(rho=summ[lb]["stats"]["GN/rho"]["median"],
                        **{f"{k}{s}": float(np.median([f[k] for f in fits[s]])) for s in "AB" for k in ("gamma", "p")})
    pers = json.load(open(os.path.join(WSD_ROOT, f"persist_task{WSD_TASK}.json")))
    R = pers["refs"][max(pers["refs"], key=int)]
    for j, row in enumerate(next(iter(R.values()))):
        out.setdefault(row["step"], {})["s_pi"] = float(np.median([rows[j]["s_pi"] for rows in R.values()]))
        out[row["step"]]["s_E"] = float(np.median([rows[j]["s_E"] for rows in R.values()]))
    for r in map(json.loads, open(os.path.join(WSD_ROOT, "bnoise.jsonl"))):
        if f"_t{WSD_TASK}_" in r["tag"]:
            out.setdefault(int(r["tag"].rsplit("_s", 1)[1]), {})["snr"] = 128 / r["parts"]["all"]["B_noise"]
    return dict(sorted(out.items()))


def toy_tune(runs, opt, sched):
    """{best, lr, bracketed, seeds: {seed: (KL, CE)}} over a rows-batch record's (opt, schedule) cells."""
    by = collections.defaultdict(dict)
    for r in runs:
        if r["opt"] == opt and r["knobs"]["schedule"] == sched:
            by[r["lr"]][r["seed"]] = (r["final"] if r["final"] is not None else math.inf, r.get("ce") or math.inf)
    lrs = sorted(by)
    if not lrs:
        return None
    mk = {l: mean([v[0] for v in by[l].values()]) for l in lrs}
    b = min(lrs, key=lambda l: mk[l])
    return dict(best=mk[b], lr=b, bracketed=0 < lrs.index(b) < len(lrs) - 1, seeds=by[b])


def toy_rel(a, b):
    """Paired (a - b) over seeds: (mean Δ, Δ / mean CE_b, Δ / mean KL_b, teacher entropy H = CE - KL)."""
    ss = sorted(set(a["seeds"]) & set(b["seeds"]))
    dlt = mean([a["seeds"][s][0] - b["seeds"][s][0] for s in ss])
    kl, ce = mean([b["seeds"][s][0] for s in ss]), mean([b["seeds"][s][1] for s in ss])
    return dlt, dlt / ce, dlt / kl, ce - kl


def toy_probe_read(rec_runs, opt, lr):
    """rho (m1, m2) first/last, gamma_A / p_A per module at first / mid / last sigcurv step, median s_pi / s_E over the 4
    factor sides (window [0, T], basis at T)."""
    import numpy as np
    r = next((x for x in rec_runs if x["opt"] == opt and abs(x["lr"] - lr) < 1e-9), None)
    if r is None:
        return None
    sc = sorted([p for p in r.get("probes", []) if p.get("kind") == "sigcurv"], key=lambda p: p["frac"])
    o = dict(final=r["final"], lr=r["lr"])
    for m in ("m1", "m2"):
        o[f"rho_{m}"] = (sc[0][m]["rho_gn"], sc[-1][m]["rho_gn"])
        for side in "AB":
            fs = [pp_fit(**{k: p[m][f"pp_{side}"][k] for k in ("lam", "g", "d")}, floor=TOY_PP_FLOOR)
                  for p in sc if f"pp_{side}" in p[m]]
            o[f"gamma{side}_{m}"] = (fs[0]["gamma"], fs[len(fs) // 2]["gamma"], fs[-1]["gamma"]) if fs else None
            o[f"p{side}_{m}"] = (fs[0]["p"], fs[-1]["p"]) if fs else None
    pr = next((p for p in r.get("probes", []) if p.get("kind") == "persist"), None)
    if pr is not None:
        n = pr["windows"][-1]["n"]
        sp, se = [], []
        for sd in pr["refs"]["1"]["sides"].values():
            lam = np.asarray(sd["lam"])
            w = sd["windows"][-1]
            E, N = np.asarray(w["E"]), np.asarray(w["N"])
            m_ = (lam > 1e-7 * lam.max()) & (E > 0) & (N > 0)
            x = np.log(lam[m_])
            sp.append(_ols(x, np.log(N[m_] / (n * E[m_]))))
            se.append(_ols(x, np.log(E[m_])))
        o["s_pi"], o["s_E"] = float(np.median(sp)), float(np.median(se))
    return o


def harden_rows(toy_sets):
    """Scorecard rows T1-T7. toy_sets: [(column name, rows-record path or None, probe-record path or None,
    probe setting label or None)]. Returns (rows, llm_info). A toy cell without its run reads 'TODO: <command>'."""
    llm = {k: llm_tuned(g) for k, g in HARDEN_LLM_GROUPS.items()}
    tr = llm_traj()
    s0, s1 = min(tr), max(tr)
    llm_sum = json.load(open(os.path.join(ROOT, "results/sigma_curvature/llm_summary.json")))
    rows = []

    def load_rec(path, cmd, setting=None):
        if not path or not os.path.exists(path):
            return None
        recs = [json.loads(l) for l in open(path)]
        recs = [x for x in recs if x["cmd"] == cmd]
        return recs[-1] if recs else None

    def lrel(a, b):
        return (llm[a]["best"] - llm[b]["best"]) / llm[b]["best"], llm[a]["best"] - llm[b]["best"]

    gap_defs = [("T1", "WSD50 − linear, identity r side", ("nys_onesided_mfro", "wsd"), ("nys_onesided_mfro", "linear")),
                ("T1", "cosine − linear, r×r whitening", ("nys_mfro", "cos"), ("nys_mfro", "linear")),
                ("T1", "quadratic − linear, r×r whitening", ("nys_mfro", "poly"), ("nys_mfro", "linear")),
                ("T2", "identity − r×r whitening r side, linear", ("nys_onesided_mfro", "linear"), ("nys_mfro", "linear")),
                ("T3", "merged rule − standard, Nyström", ("nys_mfro", "linear"), ("nys", "linear")),
                ("T3", "merged rule − standard, DiMuon", ("dimuon_mfro", "linear"), ("dimuon", "linear"))]
    for row, name, a, b in gap_defs:
        lr_, ld = lrel(a, b)
        edge = [f"{k[0]}/{k[1]}" for k in (a, b) if not llm[k]["bracketed"]]
        cells = {}
        for col, rp, _, _ in toy_sets:
            rec = load_rec(rp, "rows")
            if rec is None:
                cells[col] = ("TODO: lora_teacher_ce_harden.py rows <out> <k=v>", None)
                continue
            ta, tb_ = toy_tune(rec["runs"], a[0], a[1]), toy_tune(rec["runs"], b[0], b[1])
            dlt, rce, rkl, H = toy_rel(ta, tb_)
            ed = [f"{k[0]}/{k[1]}" for k, t in ((a, ta), (b, tb_)) if not t["bracketed"]]
            cells[col] = (f"Δ {dlt:+.2e}; Δ/CE {rce * 100:+.3f}%; Δ/KL {rkl * 100:+.2f}% (H {H:.3f}; lr* {ta['lr']:g}/"
                          f"{tb_['lr']:g}" + (f"; EDGE {ed}" if ed else "") + ")", (rce, rkl))
        rows.append(dict(row=row, name=name, llm=f"Δ {ld:+.5f}; Δ/CE {lr_ * 100:+.3f}% (lr* {llm[a]['lr']:g}/{llm[b]['lr']:g}"
                         + (f"; EDGE {edge}: bound" if edge else "") + ")", llm_v=lr_, toy=cells,
                         src="LLM logs " + ", ".join(HARDEN_LLM_GROUPS[a] + HARDEN_LLM_GROUPS[b])))
    # T4 SNR shape on one trajectory: SNR(t) / SNR(first point, f = 0.1)
    snr = {s: v["snr"] for s, v in tr.items() if "snr" in v}
    f0 = min(snr)
    llm_shape = {round(s / 1125, 3): snr[s] / snr[f0] for s in snr}
    cells = {}
    for col, rp, _, _ in toy_sets:
        rec = load_rec(rp, "rows")
        if rec is None:
            cells[col] = ("TODO: rows command (B_noise on onesided WSD cells)", None)
            continue
        t = toy_tune(rec["runs"], "nys_onesided_mfro", "wsd")
        cand = [r for r in rec["runs"] if r["opt"] == "nys_onesided_mfro" and r["knobs"]["schedule"] == "wsd"
                and r["seed"] == 0 and any(p.get("kind") == "bnoise" for p in r.get("probes", []))]
        r = min(cand, key=lambda r: abs(math.log(r["lr"] / t["lr"])))
        pts = {round(p["frac"], 3): p["B_over_Bnoise"] for p in r["probes"] if p.get("kind") == "bnoise"}
        ref = pts[min(pts)]
        sh = {f: v / ref for f, v in sorted(pts.items())}
        cells[col] = (", ".join(f"f{f:g}: {v:.3g}" for f, v in sh.items()) + f" (lr {r['lr']:g}, seed 0)",
                      (sh.get(0.25), sh.get(1.0)))
    rows.append(dict(row="T4", name="SNR(f)/SNR(0.1), identity r side WSD50", llm=", ".join(
        f"f{f:g}: {v:.3g}" for f, v in llm_shape.items()), llm_v=(llm_shape.get(0.25), llm_shape.get(1.0)), toy=cells,
        src="results/sigma_curvature/wsd_b128/bnoise.jsonl"))
    # T5-T7 from the probe records (nys_mfro / dimuon_mfro at the sweep-G tuned lr)
    probe_q = [("T5", "ρ(σ,h^GN) start → end", lambda o: f"m1 {o['rho_m1'][0]:+.2f}→{o['rho_m1'][1]:+.2f}, m2 "
                f"{o['rho_m2'][0]:+.2f}→{o['rho_m2'][1]:+.2f}", lambda o: (o["rho_m1"][1], o["rho_m2"][1]),
                f"{tr[s0]['rho']:+.2f} → {tr[s1]['rho']:+.2f} (median over 112 matrices); DiMuon B16 "
                f"{llm_sum['dimuon_b16_s1000']['stats']['GN/rho']['median']:+.2f}, merged DiMuon B128 "
                f"{llm_sum['mfro_dimuon_b128_s375']['stats']['GN/rho']['median']:+.2f}", tr[s1]["rho"]),
               ("T6", "persistence slope s_π (and s_E), window [0,T]",
                lambda o: f"s_π {o['s_pi']:+.2f}, s_E {o['s_E']:+.2f} (median of 4 sides)",
                lambda o: o["s_pi"], f"s_π {tr[s0]['s_pi']:+.2f} → {tr[s1]['s_pi']:+.2f}, s_E {tr[s0]['s_E']:+.2f} → "
                f"{tr[s1]['s_E']:+.2f} (median of 8 sides)", tr[s1]["s_pi"]),
               ("T7", "effective power p, input side", lambda o: f"m1 {o['pA_m1'][0]:.2f}→{o['pA_m1'][1]:.2f}, m2 "
                f"{o['pA_m2'][0]:.2f}→{o['pA_m2'][1]:.2f}", lambda o: (o["pA_m1"][1], o["pA_m2"][1]),
                f"{tr[s0]['pA']:.2f} → {tr[s1]['pA']:.2f}", tr[s1]["pA"]),
               ("T7", "gradient tilt γ_A (input side) start/mid/end", lambda o: "m1 " + "/".join(
                   f"{x:.2f}" for x in o["gammaA_m1"]) + ", m2 " + "/".join(f"{x:.2f}" for x in o["gammaA_m2"]),
                lambda o: (o["gammaA_m1"][1], o["gammaA_m2"][1]),
                "/".join(f"{tr[s]['gammaA']:.2f}" for s in (s0, sorted(tr)[len(tr) // 2], s1)), tr[s1]["gammaA"]),
               ("T7", "gradient tilt γ_B (output side) start/mid/end", lambda o: "m1 " + "/".join(
                   f"{x:.2f}" for x in o["gammaB_m1"]) + ", m2 " + "/".join(f"{x:.2f}" for x in o["gammaB_m2"]),
                lambda o: (o["gammaB_m1"][1], o["gammaB_m2"][1]),
                "/".join(f"{tr[s]['gammaB']:.2f}" for s in (s0, sorted(tr)[len(tr) // 2], s1)), tr[s1]["gammaB"])]
    for row, name, ft, fv, ltxt, lv in probe_q:
        for opt, lr in (("nys_mfro", 1.0), ("dimuon_mfro", 0.55)):
            cells = {}
            for col, _, pp, lab in toy_sets:
                rec = load_rec(pp, "probe")
                runs = [r for r in rec["runs"] if lab is None or toy_label(r["knobs"]) == lab] if rec else []
                o = toy_probe_read(runs, opt, lr) if runs else None
                cells[col] = (ft(o), fv(o)) if o else ("TODO: lora_teacher_ce_harden.py probe", None)
            rows.append(dict(row=row, name=f"{name}, toy {opt}", llm=ltxt, llm_v=lv, toy=cells,
                             src="results/sigma_curvature/wsd_b128 (task 1, lr 0.2) via llm_traj(); llm_summary.json"))
    for r in rows:
        for col, (txt, v) in r["toy"].items():
            r.setdefault("score", {})[col] = score_cell(r["row"], v, r["llm_v"])
    return rows, dict(llm_tuned={f"{a}/{b}": v for (a, b), v in llm.items()}, llm_traj=tr)


KNOBMAP_GAPS = {   # observable -> ((arm, schedule) a, b): Δ = L(a) - L(b), LLM side read by llm_tuned
    "O1 WSD50−lin (1s)": (("nys_onesided_mfro", "wsd"), ("nys_onesided_mfro", "linear")),
    "O1 cos−lin (1s)": (("nys_mfro", "cos"), ("nys_mfro", "linear")),      # LLM cosine run is whitened only
    "O1 cos−lin (wh)": (("nys_mfro", "cos"), ("nys_mfro", "linear")),
    "O2 1s−wh (lin)": (("nys_onesided_mfro", "linear"), ("nys_mfro", "linear")),
    "O3 merged−std Nys": (("nys_mfro", "linear"), ("nys", "linear")),
    "O3 merged−std DiMuon": (("dimuon_mfro", "linear"), ("dimuon", "linear")),
}


def knobmap_llm_targets():
    """LLM targets of the knob map (lora_teacher_ce_harden knobmap_report), all read from logs / trajectory files:
    gaps Δ/CE (B128 T1125 tuned finals), SNR(f)/SNR(0.1) at f 0.25 / 1, rho at t/T 0.25 / 1, s_pi, s_E, s_N = s_E +
    s_pi, p_A, p_B, gamma_A, gamma_B at the end (WSD50 trajectory, task WSD_TASK)."""
    llm = {k: llm_tuned(g) for k, g in HARDEN_LLM_GROUPS.items()}
    out = {}
    for name, (a, b) in KNOBMAP_GAPS.items():
        out[name] = dict(v=(llm[a]["best"] - llm[b]["best"]) / llm[b]["best"], lr=(llm[a]["lr"], llm[b]["lr"]),
                         bracketed=llm[a]["bracketed"] and llm[b]["bracketed"])
    tr = llm_traj()
    steps = sorted(tr)
    snr = {s: v["snr"] for s, v in tr.items() if "snr" in v}
    f0 = min(snr)
    near = lambda f: min(steps, key=lambda s: abs(s / 1125 - f))
    out["O4 SNR f0.25"] = dict(v=snr[near(0.25)] / snr[f0])
    out["O4 SNR f1"] = dict(v=snr[near(1.0)] / snr[f0])
    out["O5 rho t/T 0.25"] = dict(v=tr[near(0.25)]["rho"])
    out["O5 rho t/T 1"] = dict(v=tr[steps[-1]]["rho"])
    e = tr[steps[-1]]
    out["O6 s_E"], out["O6 s_pi"], out["O6 s_N"] = dict(v=e["s_E"]), dict(v=e["s_pi"]), dict(v=e["s_E"] + e["s_pi"])
    for k in ("pA", "pB", "gammaA", "gammaB"):
        out[f"O7 {k}"] = dict(v=e[k])
    return out


def toy_label(knobs):
    """lora_teacher_ce_harden.label: setting name from a record's knobs."""
    return f"b{knobs['beta']:g}_al{knobs.get('teacher_input_align', 0.0):g}_k{knobs['kstar']}"


def score_cell(row, tv, lv):
    """aligned = same sign and |toy/LLM| within 2x (row-specific value pairs)."""
    if tv is None:
        return "TODO"
    if row in ("T1", "T2", "T3"):
        return f"Δ/CE {aligned(tv[0], lv)}; Δ/KL {aligned(tv[1], lv)}"
    if row == "T4":
        return "; ".join(f"f{f}: {aligned(t, l)}" for f, t, l in zip((0.25, 1.0), tv, lv))
    if isinstance(tv, tuple):
        return "; ".join(f"{m}: {aligned(t, lv)}" for m, t in zip(("m1", "m2"), tv))
    return aligned(tv, lv)


def harden_text(toy_sets):
    rows, info = harden_rows(toy_sets)
    L = ["| row | quantity | LLM | " + " | ".join(f"toy: {c[0]} | score: {c[0]}" for c in toy_sets) + " |",
         "|---|---|---|" + "---|---|" * len(toy_sets)]
    for r in rows:
        L.append(f"| {r['row']} | {r['name']} | {r['llm']} | " + " | ".join(
            f"{r['toy'][c[0]][0]} | {r['score'][c[0]]}" for c in toy_sets) + " |")
    L.append("")
    L.append("Score lines (aligned = same sign and |toy/LLM| within 2×):")
    for r in rows:
        L.append(f"  {r['row']} {r['name']}: " + " || ".join(f"{c[0]}: {r['score'][c[0]]}" for c in toy_sets))
    return "\n".join(L), rows, info


HARDEN_DIR = os.path.join(TOY, "harden")
HARDEN_SETS = [("sweep G", os.path.join(HARDEN_DIR, "rows_G.jsonl"), os.path.join(HARDEN_DIR, "probe.jsonl"),
                "b0.15_al0_k16")]


def main():
    llm = load_llm()
    lc = cells(llm)
    toy = load_toy(os.path.join(TOY, "cal_a1.jsonl"))
    tc = cells(toy)
    toy_bw = load_toy(os.path.join(TOY, "schedules_runs.jsonl"))
    tcb = cells(toy_bw)
    probes = [json.loads(l) for l in open(os.path.join(OUT, "toy_probes.jsonl"))] \
        if os.path.exists(os.path.join(OUT, "toy_probes.jsonl")) else []
    init = [p for p in probes if p["kind"] == "init"]
    toy_init = init[-1] if init else None
    L0f = os.path.join(OUT, "llm_L0.json")
    llm_L0 = json.load(open(L0f))["eval_loss"] if os.path.exists(L0f) else None
    rows, extra = [], {}

    # sigma: seed spread
    sig_llm = []
    sl = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(ROOT, "logs/e2_seeds_rr_arms_llama32_openmath_r256_gpuxl/run_info/logs/*.out"))):
        c, ev, _ = read_log(f)
        key = json.dumps({k: v for k, v in c.items() if k not in ("seed", "checkpoint_dir", "resume_from")},
                         sort_keys=True, default=str)
        sl[key].append(ev[c["max_steps"]])
    sig_llm = [st.stdev(v) for v in sl.values() if len(v) >= 3]
    extra["sigma_llm_seed"] = dict(values=sig_llm, src="logs/e2_seeds_rr_arms_llama32_openmath_r256_gpuxl (PoLoRA "
                                   "constant lr 0.01, B16, 9000 steps, seeds 1-3, two arms)",
                                   project_SIGMA=0.0017)

    # Row 1: tuned final gaps
    tl, tt = tune(lc), tune(tc)
    extra["tuned_llm"] = {f"{o}_B{B}": v for (o, B), v in tl.items()}
    extra["tuned_toy"] = {f"{o}_B{B}": v for (o, B), v in tt.items()}
    for B in (16, 128):
        for ref in ("polora", "dimuon"):
            gl = tl[("nys", B)]["best"] - tl[(ref, B)]["best"]
            gt = tt[("nys", B)]["best"] - tt[(ref, B)]["best"]
            # paired per-seed toy gap at each arm's tuned lr -> seed sd
            a_ = {r["seed"]: r["final"] for r in tc[("nys", B)][tt[("nys", B)]["lr"]]}
            b_ = {r["seed"]: r["final"] for r in tc[(ref, B)][tt[(ref, B)]["lr"]]}
            pg = [a_[s] - b_[s] for s in sorted(set(a_) & set(b_))]
            unbr = [n for n, k in (("nys", ("nys", B)), (ref, (ref, B))) if not tl[k]["bracketed"]]
            rows.append(dict(
                row="1", name=f"tuned final Nyström−{ref}, B{B}",
                definition="min_lr L_T(nys) − min_lr L_T(ref), seed-mean, linear decay to 0",
                toy=round(gt, 4), llm=round(gl, 4), aligned=aligned(gt, gl),
                note=(f"toy paired seed gaps {[round(x, 4) for x in pg]}; toy lr* nys {tt[('nys', B)]['lr']} "
                      f"{ref} {tt[(ref, B)]['lr']}; LLM lr* nys {tl[('nys', B)]['lr']} {ref} {tl[(ref, B)]['lr']}"
                      + (f"; LLM unbracketed: {unbr}" if unbr else "") + "; LLM 1 seed"),
                src="cal_a1.jsonl; LLM logs " + ",".join(LLM_GROUPS[("nys", B)] + LLM_GROUPS[(ref, B)])))
    # normalised versions: gap / (L0 - L_T(ref)) and gap / seed sd
    if toy_init and llm_L0:
        for B in (16, 128):
            gl = tl[("nys", B)]["best"] - tl[("polora", B)]["best"]
            gt = tt[("nys", B)]["best"] - tt[("polora", B)]["best"]
            nt = gt / (toy_init["init_kl"] - tt[("polora", B)]["best"])
            nl = gl / (llm_L0 - tl[("polora", B)]["best"])
            rows.append(dict(row="1n", name=f"tuned Nyström−PoLoRA / total decrease, B{B}",
                             definition="gap / (L(0) − L_T(PoLoRA))", toy=round(nt, 4), llm=round(nl, 4),
                             aligned=aligned(nt, nl), note="toy L = held-out KL; LLM L = held-out CE (L(0) measured)",
                             src="toy_probes.jsonl init; llm_L0.json"))

    # Row 2: equal-lr gap at ~0.25 and end, S = end/mid; matched lr ratios to each system's nys lr*
    for B in (16, 128):
        fl = 2250 / 9000 if B == 16 else 250 / 1125
        lstar_t, lstar_l = tt[("nys", B)]["lr"], tl[("nys", B)]["lr"]
        for m in (1 / 1.8, 1.0, 1.8):
            def pick(cl, lstar, src_rows):
                lrs = [l for l in cl[("nys", B)] if l in cl[("polora", B)]]
                l = min(lrs, key=lambda x: abs(math.log(x / (lstar * m))))
                if abs(math.log(l / (lstar * m))) > 0.2:
                    return None
                g = {}
                for f_ in ("mid", "end"):
                    vals = []
                    for o in ("nys", "polora"):
                        rs = cl[(o, B)][l]
                        T = rs[0]["T"]
                        ff = 0.25 if src_rows == "toy" else fl
                        vals.append(mean([at(r["curve"], 1.0 if f_ == "end" else ff, T) for r in rs]))
                    g[f_] = vals[0] - vals[1]
                return l, g
            pt, pl = pick(tc, lstar_t, "toy"), pick(lc, lstar_l, "llm")
            if not (pt and pl):
                continue
            (lt_, gt), (ll_, gl) = pt, pl
            for what in ("mid", "end", "S"):
                if what == "S":
                    vt, vl = gt["end"] / gt["mid"], gl["end"] / gl["mid"]
                else:
                    vt, vl = gt[what], gl[what]
                rows.append(dict(
                    row="2", name=f"equal-lr Nyström−PoLoRA {what}, B{B}, lr = {m:.2g}·lr*_nys",
                    definition={"mid": "L(nys) − L(polora) at f = 0.25 (LLM B128: 0.222, step 250)",
                                "end": "L(nys) − L(polora) at T", "S": "gap(T) / gap(mid)"}[what],
                    toy=round(vt, 4), llm=round(vl, 4), aligned=aligned(vt, vl),
                    note=f"toy lr {lt_}, LLM lr {ll_}", src="cal_a1.jsonl; LLM logs"))
    # nys_fr / _tok at B128, lr = nys lr*: toy from schedules_runs (same card), LLM _tok
    lt_, ll_ = 1.0, 0.1
    for what in ("mid", "end", "S"):
        gt, gl = {}, {}
        for opt in ("nys_fr",):
            for f_, ff_t, ff_l in (("mid", 0.25, 250 / 1125), ("end", 1.0, 1.0)):
                rt = mean([at(r["curve"], ff_t, r["T"]) for r in tcb[(opt, 128)][lt_]]) - \
                    mean([at(r["curve"], ff_t, r["T"]) for r in tcb[("polora", 128)][lt_]])
                rl = mean([at(r["curve"], ff_l, r["T"]) for r in lc[(opt, 128)][ll_]]) - \
                    mean([at(r["curve"], ff_l, r["T"]) for r in lc[("polora", 128)][ll_]])
                gt[f_], gl[f_] = rt, rl
        vt = gt["end"] / gt["mid"] if what == "S" else gt[what]
        vl = gl["end"] / gl["mid"] if what == "S" else gl[what]
        rows.append(dict(row="2fr", name=f"equal-lr Nyström(refresh 2.2% of T)−PoLoRA {what}, B128",
                         definition="as row 2, nys_fr (toy refresh 11) / _tok (LLM refresh 25)",
                         toy=round(vt, 4), llm=round(vl, 4), aligned=aligned(vt, vl),
                         note=f"toy lr {lt_} (schedules_runs, Blackwell), LLM lr {ll_}",
                         src="schedules_runs.jsonl; logs/bsz_lowrank_lin0_k256_*_b128_tok"))

    # Row 3: lr exponents
    for o in ("nys", "polora", "dimuon"):
        et = math.log(tt[(o, 128)]["eta"] / tt[(o, 16)]["eta"]) / math.log(8)
        el = math.log(tl[(o, 128)]["eta"] / tl[(o, 16)]["eta"]) / math.log(8)
        rows.append(dict(row="3", name=f"lr exponent {o}", definition="ln(η*_128/η*_16)/ln 8, η* = parabola vertex",
                         toy=round(et, 3), llm=round(el, 3), aligned=aligned(et, el),
                         note=f"LLM η* {tl[(o, 16)]['eta']:.3g}/{tl[(o, 128)]['eta']:.3g}; toy "
                              f"{tt[(o, 16)]['eta']:.3g}/{tt[(o, 128)]['eta']:.3g}",
                         src="cal_a1.jsonl; LLM logs"))

    # Row 4: curve shape at each arm's tuned lr
    if toy_init and llm_L0:
        H = toy_init["teacher_entropy"]
        for o in ("nys", "polora", "dimuon"):
            for B in (16, 128):
                rt = tc[(o, B)][tt[(o, B)]["lr"]]
                rl = lc[(o, B)][tl[(o, B)]["lr"]]
                ft, rtl, rtc = [], [], []
                for r in rt:
                    c = [(0, toy_init["init_kl"])] + [tuple(x) for x in r["curve"]]
                    L0, Lh, LT = c[0][1], at(c, 0.5, r["T"]), at(c, 1.0, r["T"])
                    ft.append((Lh - LT) / (L0 - LT))
                    rtl.append((Lh - LT) / LT)
                    rtc.append((Lh - LT) / (LT + H))
                r = rl[0]
                c = [(0, llm_L0)] + list(r["curve"])
                L0, Lh, LT = c[0][1], at(c, 0.5, r["T"]), at(c, 1.0, r["T"])
                fl_, rl_ = (Lh - LT) / (L0 - LT), (Lh - LT) / LT
                rows.append(dict(row="4a", name=f"late-half share of decrease, {o} B{B}",
                                 definition="(L(T/2) − L(T)) / (L(0) − L(T))", toy=round(mean(ft), 4),
                                 llm=round(fl_, 4), aligned=aligned(mean(ft), fl_),
                                 note="tuned lr each; LLM B128 L(T/2) interpolated 500-625", src="curves"))
                rows.append(dict(row="4b", name=f"late-half drop / L(T), {o} B{B}",
                                 definition="(L(T/2) − L(T)) / L(T); toy L = CE (KL + teacher entropy) [KL-only in note]",
                                 toy=round(mean(rtc), 4), llm=round(rl_, 4), aligned=aligned(mean(rtc), rl_),
                                 note=f"toy with L = excess KL: {mean(rtl):.3f}", src="curves"))

    # Row 5: B_noise
    bn_llm = [json.loads(l) for l in open(os.path.join(OUT, "bnoise_llm.jsonl"))] \
        if os.path.exists(os.path.join(OUT, "bnoise_llm.jsonl")) else []
    extra["bnoise_llm"] = [dict(tag=b["tag"], loss=b["mean_draw_loss"], K=b["K"], b=b["b"],
                                **{k: (v["B_noise"], v["B_noise_se"]) for k, v in b["parts"].items()}) for b in bn_llm]
    extra["bnoise_toy"] = [dict(opt=p["opt"], B=p["B"], lr=p["lr"],
                                pts=[(q["frac"], q["kl"], q["B_noise"], q["B_noise_se"], q["gbar2"], q["gbar2_pop"])
                                     for q in p["bnoise"]]) for p in probes if p["kind"] == "probe"]
    # Row 5 rows: B/B_noise at matched states (init; early; late), B in {16, 128}
    tok = extra.setdefault("llm_label_tokens_per_seq", LABEL_TOK)
    bl = {b["tag"]: b["parts"]["all"] for b in bn_llm}
    bt = {(p["opt"], p["B"]): {q["frac"]: q for q in p["bnoise"]} for p in probes if p["kind"] == "probe"}
    pairs5 = [("init (B = 0 adapter)", ("nys", 16), 0.0, "base"),
              ("nys early: toy f=0.25 / LLM linear trunk f=0.056", ("nys", 16), 0.25, "nys_lin_b16_s500")]
    pairs5 += [(f"nys early: toy f=0.25 / LLM linear trunk f={int(t.split('_s')[1]) / 9000:.3g}", ("nys", 16), 0.25, t)
               for t in bl if t.startswith("nys_lin_b16_s") and t != "nys_lin_b16_s500"]
    pairs5 += [(f"polora early: toy f=0.25 / LLM linear trunk f={int(t.split('_s')[1]) / 9000:.3g}", ("polora", 16),
                0.25, t) for t in bl if t.startswith("polora_lin_b16_s")]
    pairs5 += [("dimuon early: toy f=0.25 / LLM const-lr 1e-3 step 1000", ("dimuon", 16), 0.25,
                "dimuon_const1e-3_b16_s1000"),
               ("nys late: toy f=0.9 / LLM const-lr 0.03 step 9000 (train tail, ~28% seen; see 5c)", ("nys", 16), 0.9,
               "nys_const3e-2_b16_s9000")]
    for name, key, f_, tag in pairs5:
        if tag not in bl or key not in bt:
            continue
        q, l = bt[key][f_], bl[tag]
        for B in (16, 128):
            vt, vl = B / q["B_noise"], B / l["B_noise"]
            rows.append(dict(row="5", name=f"B/B_noise at B={B}, {name}",
                             definition="B_noise = tr Σ / ‖ḡ‖² (per example; LLM per packed sequence)",
                             toy=round(vt, 5), llm=round(vl, 4), aligned=aligned(vt, vl),
                             note=(f"B_noise toy {q['B_noise']:.0f}±{q['B_noise_se']:.0f} examples (KL {q['kl']:.3f}); "
                                   f"LLM {l['B_noise']:.1f}±{l['B_noise_se']:.1f} seqs ≈ {l['B_noise'] * tok:.3g} "
                                   f"label tokens"),
                             src="toy_probes.jsonl; bnoise_llm.jsonl"))

    # Row 5c: overlap check -- B_noise(state)/B_noise(base) on train-tail packed sequences vs never-trained eval docs
    for t in ("nys_const3e-2_b16_s9000", "nys_lin_b16_s500"):
        if t in bl and t + "_evaldocs" in bl and "base_evaldocs" in bl:
            r_tr = bl[t]["B_noise"] / bl["base"]["B_noise"]
            r_ev = bl[t + "_evaldocs"]["B_noise"] / bl["base_evaldocs"]["B_noise"]
            se_ev = r_ev * math.hypot(bl[t + "_evaldocs"]["B_noise_se"] / bl[t + "_evaldocs"]["B_noise"],
                                      bl["base_evaldocs"]["B_noise_se"] / bl["base_evaldocs"]["B_noise"])
            rows.append(dict(row="5c", name=f"LLM B_noise growth {t}/base: train-tail seqs vs eval docs",
                             definition="B_noise(state)/B_noise(base) with draws from the train tail (packed) vs the "
                                        "never-trained eval split (per document)",
                             toy=None, llm=f"train {r_tr:.0f}, eval {r_ev:.0f} ± {se_ev:.0f}",
                             aligned="consistency check (LLM only)",
                             note="a larger eval ratio means the train-tail value is biased low by rows the run saw",
                             src="bnoise_llm.jsonl"))

    # Row 5b: B_noise(nys)/B_noise(polora) at the same step of B16 linear-decay runs
    for f_ in (0.25, 0.5, 0.9):
        if ("nys", 16) in bt and ("polora", 16) in bt:
            vt = bt[("nys", 16)][f_]["B_noise"] / bt[("polora", 16)][f_]["B_noise"]
            same = [t for t in bl if t.startswith("nys_lin_b16_s") and "polora_lin_b16_s" + t.split("_s")[-1] in bl]
            for t in same:
                st_ = t.split("_s")[-1]
                vl = bl[t]["B_noise"] / bl["polora_lin_b16_s" + st_]["B_noise"]
                rows.append(dict(row="5b", name=f"B_noise(nys)/B_noise(polora), B16; toy f={f_}, LLM f={int(st_) / 9000:.3g}",
                                 definition="ratio of B_noise at the same step of the two tuned runs",
                                 toy=round(vt, 3), llm=round(vl, 3), aligned=aligned(vt, vl),
                                 note="LLM: branch_decay_b16 trunks (tuned lr 0.055, linear schedule of 9000)",
                                 src="toy_probes.jsonl; bnoise_llm.jsonl"))

    # Row 6: c_crit
    cc_llm = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "logs/sharpA_llama32_openmath_r256/run_info/logs/log_*.out"))):
        c, ev, sh = read_log(f)
        B, T = c["batch_size"] * c["grad_accum_steps"], c["max_steps"]
        o = {"dimuon-lora": "dimuon", "kl-lowrank-polar-lora": "nys"}[c["optimizer"]]
        cc_llm[(o, B)] = dict(lr=c["lr"], pts=[(d["step"] / T, d["c_crit"], d.get("c_dir")) for d in sh],
                              src=os.path.relpath(f, ROOT))
    cc_toy = {(p["opt"], p["B"]): dict(lr=p["lr"], pts=[(q["frac"], q["c_soft"], q["c_hard"]) for q in p["ccrit"]])
              for p in probes if p["kind"] == "probe"}
    extra["ccrit_llm"] = {f"{o}_B{B}": v for (o, B), v in cc_llm.items()}
    extra["ccrit_toy"] = {f"{o}_B{B}": v for (o, B), v in cc_toy.items()}
    for (o, B), v in sorted(cc_llm.items()):
        if (o, B) not in cc_toy:
            continue
        for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 1.0)):
            ll = [x[1] for x in v["pts"] if lo < x[0] <= hi]
            th = [x[2] for x in cc_toy[(o, B)]["pts"] if lo < x[0] <= hi]
            ts = [x[1] for x in cc_toy[(o, B)]["pts"] if lo < x[0] <= hi]
            if not ll:
                continue
            mt, ml = st.median(th), st.median(ll)
            rows.append(dict(row="6", name=f"c_crit median, {o} B{B}, f in ({lo},{hi}]",
                             definition="smallest c with L_ho(θ+cΔ) > L_ho(θ), Δ = applied step; median over probes",
                             toy=round(mt, 3), llm=round(ml, 3), aligned=aligned(mt, ml),
                             note=(f"frac c<1: toy {sum(x < 1 for x in th)}/{len(th)}, LLM "
                                   f"{sum(x < 1 for x in ll)}/{len(ll)}; toy population-KL c_crit median "
                                   f"{st.median(ts):.3g}"),
                             src=f"{v['src']}; toy_probes.jsonl (hard = 8192 sampled-label held-out)"))

    # Row 7: centering
    cr = cells(load_toy(os.path.join(TOY, "center_runs.jsonl")))
    for B, lt_, ll_ in ((16, 0.3, 0.055), (128, 1.0, 0.1)):
        a_ = {r["seed"]: r["final"] for r in cr[("nys_c", B)][lt_]}
        b_ = {r["seed"]: r["final"] for r in cr[("nys", B)][lt_]}
        dt = mean([a_[s] - b_[s] for s in a_ if s in b_])
        dl = mean([r["final"] for r in lc[("nys_c", B)][ll_]]) - mean([r["final"] for r in lc[("nys", B)][ll_]])
        rows.append(dict(row="7a", name=f"centering final effect, B{B}", definition="L_T(nys_c) − L_T(nys), same lr",
                         toy=round(dt, 4), llm=round(dl, 4), aligned="both ≈ 0 (within seed σ)",
                         note=f"toy lr {lt_} 3 seeds paired; LLM lr {ll_} 1 seed", src="center_runs.jsonl; LLM logs"))
    txt = open(os.path.join(TOY, "center_summary.txt")).read()
    for B, m in zip((16, 128), re.findall(r"pooled after T/8: ratio ([\d.]+)", txt)):
        rows.append(dict(row="7b", name=f"centering in-training d1 ratio, B{B}",
                         definition="d1(nys_c)/d1(nys), d1 = −⟨ḡ,Δ⟩/‖Δ‖, pooled after T/8", toy=float(m), llm=None,
                         aligned="LLM not measured", note="", src="center_summary.txt Q2"))

    # Row 8: tuned gap vs token budget (toy horizon); LLM unmeasured
    hz = []
    for f in glob.glob(os.path.join(TOY, "horizon_N*.jsonl")):
        hz += load_toy(f)
    hc = cells(hz)
    for B in (16, 128):
        for N in (64000, 128000, 256000):
            sel = lambda o: {lr: [r for r in rs if r["knobs"]["N"] == N] for lr, rs in hc[(o, B)].items()}
            g = {}
            for o in ("nys", "polora"):
                d = {lr: rs for lr, rs in sel(o).items() if rs}
                lr = min(d, key=lambda l: mean([r["final"] for r in d[l]]))
                lrs = sorted(d)
                g[o] = (mean([r["final"] for r in d[lr]]), lr, 0 < lrs.index(lr) < len(lrs) - 1)
            rows.append(dict(row="8", name=f"tuned Nyström−PoLoRA vs tokens, B{B}, N={N // 1000}k ({N // 64000}×)",
                             definition="as row 1 at token budget N (toy horizon runs, Blackwell)",
                             toy=round(g["nys"][0] - g["polora"][0], 4), llm=None, aligned="LLM not measured",
                             note=f"lr* nys {g['nys'][1]} polora {g['polora'][1]}"
                                  + ("" if g["nys"][2] and g["polora"][2] else " (an optimum at grid edge)"),
                             src="horizon_N*.jsonl"))

    # Row 9: loss-vs-token-budget slope α = Δ ln L / Δ ln N (tuned, B16 unless noted, linear decay)
    adam = {}
    for g, n in (("rebuttal_lin0_adamw_llama32_openmath_r256", 9000), ("rebuttal_lin0_ms13500_adamw_llama32_openmath_r256",
                 13500), ("rebuttal_lin0_ms18000_adamw_llama32_openmath_r256", 18000)):
        vals = {}
        for f in sorted(glob.glob(os.path.join(ROOT, "logs", g, "run_info/logs/log_*.out"))):
            c, ev, _ = read_log(f)
            assert c["max_steps"] == n and linear_to_zero(c) and c["warmup_steps"] == 0
            vals[c["lr"]] = ev[n]
        lrs = sorted(vals)
        best = min(lrs, key=lambda l: vals[l])
        assert 0 < lrs.index(best) < len(lrs) - 1, f"AdamW {n} unbracketed"
        adam[n] = vals[best]
    a_llm = [math.log(adam[13500] / adam[9000]) / math.log(1.5), math.log(adam[18000] / adam[13500]) / math.log(4 / 3)]
    extra["llm_adamw_horizon"] = dict(L=adam, slopes=a_llm)
    H = toy_init["teacher_entropy"] if toy_init else None
    hzb = {}
    for (o, B), g in hc.items():
        for N in (64000, 128000, 256000):
            d = {lr: [r for r in rs if r["knobs"]["N"] == N] for lr, rs in g.items()}
            d = {lr: rs for lr, rs in d.items() if rs}
            if d:
                hzb[(o, B, N)] = min(mean([r["final"] for r in rs]) for rs in d.values())
    for o in ("polora", "nys", "dimuon"):
        for B in (16, 128):
            k = [hzb.get((o, B, N)) for N in (64000, 128000, 256000)]
            if None in k:
                continue
            sk = [math.log(k[1] / k[0]) / math.log(2), math.log(k[2] / k[1]) / math.log(2)]
            sc = [math.log((k[1] + H) / (k[0] + H)) / math.log(2), math.log((k[2] + H) / (k[1] + H)) / math.log(2)]
            rows.append(dict(row="9", name=f"loss-vs-tokens slope α, {o} B{B} (LLM: AdamW B16)",
                             definition="Δ ln L / Δ ln N between budgets, tuned lr each; [1×→2×, 2×→4×] toy, "
                                        "[1×→1.5×, 1.5×→2×] LLM",
                             toy=f"KL {sk[0]:.3f}, {sk[1]:.3f}", llm=f"CE {a_llm[0]:.3f}, {a_llm[1]:.3f}",
                             aligned=("not comparable: LLM CE includes an unidentified floor (row 11); toy KL "
                                      f"bends {sk[0]:.2f}→{sk[1]:.2f}, LLM CE steady"),
                             note=f"toy with L = CE (KL + H): {sc[0]:.4f}, {sc[1]:.4f}; LLM tuned AdamW "
                                  f"{adam[9000]:.4f}/{adam[13500]:.4f}/{adam[18000]:.4f}",
                             src="horizon_N*.jsonl; logs/rebuttal_lin0_{,ms13500_,ms18000_}adamw_*"))
    extra["toy_horizon_tuned"] = {f"{o}_B{B}_N{N}": v for (o, B, N), v in hzb.items()}
    # Row 10: tuned gaps as token speedups: s = exp(ln(L_ref/L_nys) / |α_ref|); toy α = polora 1×→2× at that B
    for B in (16, 128):
        for ref in ("polora", "dimuon"):
            at_ = math.log(hzb[(ref, B, 128000)] / hzb[(ref, B, 64000)]) / math.log(2)
            st_ = math.exp(math.log(tt[(ref, B)]["best"] / tt[("nys", B)]["best"]) / abs(at_))
            sl_ = math.exp(math.log(tl[(ref, B)]["best"] / tl[("nys", B)]["best"]) / abs(a_llm[0]))
            rows.append(dict(row="10", name=f"token speedup of Nyström over {ref}, B{B}",
                             definition="exp(ln(L_ref/L_nys)/|α|), α = own-setting horizon slope (toy: ref arm, "
                                        "KL; LLM: AdamW B16 1×→1.5×)",
                             toy=round(st_, 3), llm=round(sl_, 3), aligned=aligned(st_ - 1, sl_ - 1),
                             note=f"toy α {at_:.3f}; LLM α {a_llm[0]:.3f}" + ("; LLM α from B16 applied at B128"
                                                                               if B == 128 else ""),
                             src="cal_a1.jsonl, horizon_N*.jsonl; LLM logs"))

    # calibration probe (toy with m = 32 examples per "sequence"): tuned nys - polora, 1 seed
    cf = os.path.join(OUT, "calib_m32.jsonl")
    if os.path.exists(cf):
        cc = cells(load_toy(cf))
        tcal = tune(cc)
        extra["calib_m32"] = {f"{o}_B{B}": v for (o, B), v in tcal.items()}
        for Bc, Bl in ((512, 16), (4096, 128)):
            if ("nys", Bc) not in tcal or ("polora", Bc) not in tcal:
                continue
            g = tcal[("nys", Bc)]["best"] - tcal[("polora", Bc)]["best"]
            gl = tl[("nys", Bl)]["best"] - tl[("polora", Bl)]["best"]
            br = tcal[("nys", Bc)]["bracketed"] and tcal[("polora", Bc)]["bracketed"]
            rows.append(dict(row="C1", name=f"calibration m=32: tuned Nyström−PoLoRA, toy B={Bc} (={Bl}×32) vs LLM B{Bl}",
                             definition="row 1 with 32× examples per step, same step count (1 seed)", toy=round(g, 4),
                             llm=round(gl, 4), aligned=aligned(g, gl) + ("" if br else " [toy lr* unbracketed]"),
                             note=(f"lr* nys {tcal[('nys', Bc)]['lr']} polora {tcal[('polora', Bc)]['lr']}; grids "
                                   f"{tcal[('nys', Bc)]['grid']} / {tcal[('polora', Bc)]['grid']}; "
                                   f"/(L0−L_T): toy {g / (toy_init['init_kl'] - tcal[('polora', Bc)]['best']):.4f}"),
                             src="calib_m32.jsonl"))
            l_ = tcal[("nys", Bc)]["lr"]
            if l_ in cc[("polora", Bc)]:
                rn, rp = cc[("nys", Bc)][l_][0], cc[("polora", Bc)][l_][0]
                gm = at(rn["curve"], 0.25, rn["T"]) - at(rp["curve"], 0.25, rp["T"])
                ge = rn["final"] - rp["final"]
                Sl = [r for r in rows if r["row"] == "2" and r["name"] == f"equal-lr Nyström−PoLoRA S, B{Bl}, lr = 1·lr*_nys"]
                rows.append(dict(row="C2", name=f"calibration m=32: equal-lr S at nys lr*, toy B={Bc} vs LLM B{Bl}",
                                 definition="gap(T)/gap(0.25) at the nys lr*", toy=round(ge / gm, 4),
                                 llm=Sl[0]["llm"] if Sl else None,
                                 aligned=aligned(ge / gm, Sl[0]["llm"]) if Sl else "n/a",
                                 note=f"toy lr {l_}: mid {gm:.4f}, end {ge:.4f}; uncalibrated toy S = "
                                      f"{Sl[0]['toy'] if Sl else '—'}", src="calib_m32.jsonl"))

    # Row 11: AdamW schedule-aware curve fit (identifiability of the floor)
    af = os.path.join(OUT, "adamw_curve_fit.json")
    if os.path.exists(af):
        fj = json.load(open(af))
        for f_ in fj["fits"]:
            rows.append(dict(row="11", name=f"LLM AdamW B16 floor L* (fit on eval steps ≥ {f_['min_step']})",
                             definition="L = L* + A·S1^−γ − C·S2 (S1 cumulative lr, S2 annealing area); 95% profile CI",
                             toy="— (toy: KL floor > 0 by construction)", llm=f"L* ∈ [{f_['L_star_ci95'][0]:.3f}, "
                             f"{f_['L_star_ci95'][1]:.3f}], γ ∈ [{f_['gamma_over_ci'][0]:.3f}, "
                             f"{f_['gamma_over_ci'][1]:.3f}]",
                             aligned="L* not identified (preliminary; superseded by the autolr.curve_cells fit)",
                             note=f"best L* {f_['best']['L_star']:.3f} γ {f_['best']['gamma']:.3f}; rmse "
                                  f"{f_['rmse']:.4f} on {f_['n_points']} points (vs seed σ ~0.0004: model misfit, "
                                  f"so the CI is optimistic)", src="results/alignment/adamw_curve_fit.json"))

    os.makedirs(OUT, exist_ok=True)
    htxt, hrows, hinfo = harden_text(HARDEN_SETS)
    extra["harden"] = dict(rows=hrows, info=hinfo, sets=HARDEN_SETS)
    extra["harden_md"] = htxt
    write_md(rows, extra)
    json.dump(dict(rows=rows, extra=extra), open(os.path.join(OUT, "scorecard.json"), "w"), indent=1, default=str)
    for r in rows:
        print(f"{r['row']:>3} | {r['name']:<58} | toy {r['toy']!s:>9} | LLM {r['llm']!s:>9} | {r['aligned']:<20} | {r['note']}")
    print(json.dumps({k: v for k, v in extra.items() if k.startswith(("sigma", "bnoise"))}, default=str, indent=0)[:3000])


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "harden":       # T1-T7 only
        print(harden_text(HARDEN_SETS)[0])
    else:
        main()
