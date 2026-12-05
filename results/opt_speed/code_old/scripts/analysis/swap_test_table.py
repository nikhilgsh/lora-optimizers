"""Step-size swap test: offset versus the eta* reference before and after the swap, per cell, with a
one-exponential fit of the shed fraction. Cells come from params/<group>.json ("optimizer:lr1:lr2:swap[:rank]").

Cell i: phase 1 trains swap_step steps at lr1 (log_i.out), phase 2 resumes at lr2 = eta* (log_i_phase2.out).
References (un-swapped, same config): the run at lr1 continuing past the swap, and the run at lr2.
    off(t)  = loss_swapped(t) - loss_ref_lr2(t)               offset against eta*, at shared eval steps
    off0    = loss_ref_lr1(swap) - loss_ref_lr2(swap)          the offset the cell carried into the swap
    f(t)    = off(t) / off0                                    fraction still carried (1 = kept, 0 = shed)
    fit     off(t) = off_inf + (off(t1) - off_inf) exp(-(t - t1)/tau), t1 = first eval after the swap;
            grid over tau, off_inf in closed form per tau; f_inf = off_inf / off0.
            (An exponential anchored at off0 cannot fit the arms: the first post-swap point already
            overshoots or undershoots off0, so that fit pins tau at the grid floor.)
S(t) = lr * median_pair merged_tangent_over_lr (event merged_step) after the swap, against the lr2 reference.
Usage: python scripts/analysis/swap_test_table.py [group]  -> results/swap_test/<group>.json
       (default group e3_swap_llama32_openmath_r256)
"""
import glob, json, os, statistics, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
from lora_playground.loader import load_runs

GROUP = sys.argv[1] if len(sys.argv) > 1 else "e3_swap_llama32_openmath_r256"


def parse_cell(s):
    f = s.split(":")
    return f[0], float(f[1]), float(f[2]), int(f[3]), int(f[4]) if len(f) > 4 else 256


CELLS = [parse_cell(c) for c in json.load(open(f"params/{GROUP}.json"))["cell"]]


def read_log(path):
    ev, S = {}, {}
    if not os.path.exists(path):
        return ev, S
    for line in open(path):
        if not line.startswith("{"):
            continue
        d = json.loads(line); e = d.get("event")
        if e == "eval":
            ev[d["step"]] = d["eval_loss"]
        elif e == "merged_step" and d.get("merged_tangent_over_lr"):
            S[d["step"]] = d["lr"] * statistics.median(d["merged_tangent_over_lr"])
    return ev, S


def reference(optimizer, lr, rank):
    """Un-swapped constant-lr full-batch run at this lr and rank: (eval{step: loss}, S{step: S})."""
    runs = load_runs(where={"model_name": "meta-llama/Llama-3.2-1B", "data_dir": lambda d: "openmath" in str(d),
                            "optimizer": optimizer, "lora_r": rank, "grad_accum_steps": 4, "max_steps": 9000,
                            "lr": lambda x: abs(x - lr) < 1e-12, "log_group": lambda g: not g.startswith("e3_swap")})
    best = None
    for cfg, hist in runs:
        if cfg.get("lr_scheduler_type") not in (None, "constant") or cfg.get("cw_rebalance_every"):
            continue
        if cfg.get("precond") not in (None, "product"):
            continue
        ev = {e["step"]: e["eval_loss"] for e in hist if e.get("event") == "eval"}
        path = os.path.join("logs", cfg["log_group"], "run_info", "logs", cfg["_log_filename"])
        _, S = read_log(path)
        if best is None or len(ev) > len(best[0]):
            best = (ev, S, cfg["log_group"])
    return best or ({}, {}, None)


def fit_decay(ts, offs):
    """off(t) = o1 + (off_inf - o1) * (1 - exp(-(t - t1)/tau)), anchored at the first point (t1, o1).
    For each tau the asymptote off_inf is the least-squares solution in closed form. Returns (tau, off_inf);
    tau at the grid edge (50 or 50000) means the decay is unresolved on these points."""
    if len(ts) < 3:
        return None, None
    ts, offs = np.array(ts, float), np.array(offs, float)
    t1, o1 = ts[0], offs[0]
    best = (np.inf, None, None)
    for tau in np.geomspace(50, 50000, 400):
        w = 1 - np.exp(-(ts - t1) / tau)
        oinf = o1 + np.sum((offs - o1) * w) / np.sum(w * w)
        r = np.sum((o1 + (oinf - o1) * w - offs) ** 2)
        if r < best[0]:
            best = (r, tau, oinf)
    return best[1], best[2]


rows = []
for i, (opt, lr1, lr2, swap, rank) in enumerate(CELLS):
    ev1, _ = read_log(f"logs/{GROUP}/run_info/logs/log_{i}.out")
    for arch in sorted(glob.glob(f"logs/{GROUP}/run_info/logs/log_{i}.out.resume_*")):   # phase 1 archived by a relaunch
        ev_a, _ = read_log(arch); ev1 = {**ev_a, **ev1}
    ev2, S2 = read_log(f"logs/{GROUP}/run_info/logs/log_{i}_phase2.out")
    ref1, _, g1 = reference(opt, lr1, rank)
    ref2, Sref, g2 = reference(opt, lr2, rank)
    off0 = ref1.get(swap, np.nan) - ref2.get(swap, np.nan)
    pre = ev1.get(swap, np.nan) - ref1.get(swap, np.nan)      # phase 1 should reproduce the lr1 reference
    pts = []
    for s in sorted(ev2):
        if s > swap and s in ref2:
            off = ev2[s] - ref2[s]
            pts.append({"step": s, "loss": ev2[s], "ref_lr2": ref2[s], "ref_lr1": ref1.get(s),
                        "off": off, "f": off / off0 if off0 else None})
    tau, oinf = fit_decay([p["step"] for p in pts], [p["off"] for p in pts])
    finf = oinf / off0 if (oinf is not None and off0) else None
    Srel = {s: (S2[s], Sref.get(s)) for s in sorted(S2) if s > swap}
    rows.append({"cell": i, "optimizer": opt, "lr1": lr1, "lr2": lr2, "swap_step": swap, "lora_r": rank,
                 "ref_lr1": g1, "ref_lr2": g2,
                 "off0": off0, "phase1_minus_ref_lr1_at_swap": pre, "points": pts, "tau_steps": tau, "off_inf": oinf,
                 "f_inf": finf, "S_after_swap": {str(k): v for k, v in Srel.items()}})
    print(f"cell {i} {opt} r{rank} {lr1}->{lr2} @{swap}: off0={off0:+.4f} phase1-ref(lr1)@swap={pre:+.4f} n_pts={len(pts)} "
          + (f"tau={tau:.0f} off_inf={oinf:+.4f} f_inf={finf:+.2f}" if tau is not None else "fit: n/a"))
    for p in pts:
        print(f"   step {p['step']:5d} loss {p['loss']:.4f} ref_eta* {p['ref_lr2']:.4f} off {p['off']:+.4f} f {p['f']:+.2f}" if p['f'] is not None else f"   step {p['step']} loss {p['loss']:.4f}")
os.makedirs("results/swap_test", exist_ok=True)
json.dump(rows, open(f"results/swap_test/{GROUP}.json", "w"), indent=1)
