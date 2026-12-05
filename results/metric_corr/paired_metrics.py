"""Paired main - shadow comparison of per-step d-side quality metrics (track_oi columns) on identical blocks,
expressed as cand - phi, against training's ordering (cand lower eval loss than phi).

Usage: python results/metric_corr/paired_metrics.py [--logs results/dmm_short] [--steps 200-1000]
Columns (lora_playground/optim.py `_oi_cols`, `_oi_emit`, `_oi_dc_group`):
  heldout_phi_profiled  prequential Φ per coordinate, LOWER is better
  descent_cos           cos(W, -G_next), HIGHER is better
  dense_cos / dense_cosT  cos_F / cos_Td of W with the dense-metric direction, HIGHER is better
"""
import argparse, json, math, os, sys
import numpy as np

METRICS = [("heldout_phi_profiled", -1), ("descent_cos", +1), ("dense_cos", +1), ("dense_cosT", +1)]
RUNS = {"xs": ("xs_cand", "xs_phi"), "xd": ("xd_cand", "xd_phi"), "dc": ("dc_cand", "dc_phi")}


def load(path):
    ev = []
    for l in open(path):
        if l.startswith("{"):
            try:
                ev.append(json.loads(l))
            except json.JSONDecodeError:
                pass
    return ev


def main():
    ap = argparse.ArgumentParser()
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--logs", default=os.path.join(root, "results/dmm_short"))
    ap.add_argument("--steps", default="100-1000")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    s0, s1 = map(int, a.steps.split("-"))
    out = {"evals": {}, "rows": []}
    for fam, pair in RUNS.items():
        for run in pair:
            p = os.path.join(a.logs, run + ".out")
            if not os.path.exists(p):
                continue
            ev = load(p)
            cfg = next(e for e in ev if e.get("event") == "config")
            cfg = cfg.get("_cli_args", cfg)
            main_rule = "cand" if cfg["lowrank_track_rebase"] else "phi"
            assert cfg["lowrank_track_shadow"] in ("cand", "phi") and cfg["lowrank_track_shadow"] != main_rule
            sign_run = +1 if main_rule == "cand" else -1   # main - shadow -> cand - phi
            evals = {e["step"]: e["eval_loss"] for e in ev if e.get("event") == "eval"}
            out["evals"][run] = evals
            tr = [e for e in ev if e.get("event") == "track_oi" and s0 <= e["step"] <= s1]
            for m, better in METRICS:
                diffs = {}   # (width, side) -> list of per-(step, name) cand - phi
                for e in tr:
                    if m not in e or "shadow_" + m not in e:
                        continue
                    W = e["width"]
                    for name, v in e[m].items():
                        sv = e["shadow_" + m].get(name)
                        if v is None or sv is None or not (math.isfinite(v) and math.isfinite(sv)):
                            continue
                        side = name.rsplit(".", 1)[1]
                        d = sign_run * (v - sv)
                        for key in ((W[name], side), (W[name], "*"), ("all", "*")):
                            diffs.setdefault(key, []).append((e["step"], d))
                for (w, side), lst in diffs.items():
                    x = np.array([d for _, d in lst])
                    steps = sorted({s for s, _ in lst})
                    # per-step means first, SE over steps (sides within a step are correlated)
                    per = np.array([np.mean([d for s, d in lst if s == st]) for st in steps])
                    se = per.std(ddof=1) / math.sqrt(len(per)) if len(per) > 1 else float("nan")
                    out["rows"].append(dict(metric=m, better=better, run=run, main=main_rule, width=w, side=side,
                                            n=len(x), n_steps=len(steps), last_step=max(steps),
                                            mean=float(x.mean()), se_steps=float(se),
                                            frac_cand=float(np.mean(better * x > 0)),
                                            frac_phi=float(np.mean(better * x < 0))))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"paired_metrics{a.tag}.json"), "w"),
              indent=1)
    for r in out["rows"]:
        if r["side"] == "*":
            print(f'{r["metric"]:22s} {r["run"]:8s} w={str(r["width"]):5s} n={r["n"]:5d} steps={r["n_steps"]:2d}'
                  f'(<= {r["last_step"]}) cand-phi={r["mean"]:+.3e} ± {r["se_steps"]:.1e}  '
                  f'cand-favoured={r["frac_cand"]:.2f} phi-favoured={r["frac_phi"]:.2f}')
    for run, ev in out["evals"].items():
        print(run, {s: round(v, 4) for s, v in ev.items() if s in (200, 600, 1000)})
    return a.tag




PRIMARY = {"heldout_phi_profiled": ["xs", "xd", "dc"], "descent_cos": ["xd", "dc"], "dense_cos": ["dc"],
           "dense_cosT": ["dc"]}


def verdict(cells):
    """cells: list of (score, se) with score = better * (cand - phi); agrees iff every trajectory > 2 SE toward cand."""
    if all(s > 2 * se for s, se in cells):
        return "agrees"
    if all(s < -2 * se for s, se in cells):
        return "disagrees"
    return "unresolved"


def report(path_json, path_md):
    out = json.load(open(path_json))
    rows = {(r["metric"], r["run"], str(r["width"]), r["side"]): r for r in out["rows"]}
    lines = ["| metric (better) | family | width | cand-trajectory: cand−phi ± SE (frac cand / phi) | "
             "phi-trajectory: cand−phi ± SE (frac cand / phi) | steps | verdict vs training |",
             "|---|---|---|---|---|---|---|"]
    for m, better in METRICS:
        for fam in PRIMARY[m]:
            rc, rp = RUNS[fam]
            for w in ("512", "2048", "8192", "all"):
                c, p = rows.get((m, rc, w, "*")), rows.get((m, rp, w, "*"))
                if c is None or p is None:
                    continue
                cell = lambda r: f'{r["mean"]:+.2e} ± {r["se_steps"]:.1e} ({r["frac_cand"]:.2f} / {r["frac_phi"]:.2f})'
                v = verdict([(better * r["mean"], r["se_steps"]) for r in (c, p)])
                lines.append(f'| {m} ({"higher" if better > 0 else "lower"}) | {fam} | {w} | {cell(c)} | {cell(p)} | '
                             f'{c["n_steps"]}/{p["n_steps"]} (≤{min(c["last_step"], p["last_step"])}) | {v} |')
    open(path_md, "w").write("\n".join(lines) + "\n")
    return "\n".join(lines)


if __name__ == "__main__":
    tag = main()
    here = os.path.dirname(os.path.abspath(__file__))
    print(report(os.path.join(here, f"paired_metrics{tag}.json"), os.path.join(here, f"paired_table{tag}.md")))
