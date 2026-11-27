"""Long-run noisy-quadratic arbiter between the step-error criterion J_cos and the greedy one-step J_loss.

Per module side: H = T̃ (polon-damped merged truth), Y_0 = ḡ H^-1, noise rows N(0, Σ), Σ = T - ḡᵀḡ/r (undamped, clamped),
polon's Nesterov momentum, each candidate metric (metric_oracle.candidate_forms, as in scripts/diag/loss_closeness.py)
plus dense T̃ held fixed, unit-Frobenius steps at a tuned lr (lora_playground/longrun_quadratic.py). Excess loss at
horizons 200 / 1000, each candidate at its own best lr on a log grid extended until the optimum is interior.

    python scripts/diag/longrun_quadratic.py --sides 3.q_proj.B --out_dir results/longrun_quadratic      # one side
    python scripts/diag/longrun_quadratic.py --summarize results/longrun_quadratic                         # tables
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import torch

from lora_playground.longrun_quadratic import (candidate_rules, excess_loss, make_start, onestep_decrease, psd_sqrt,
                                               simulate, spearman, tune)
from lora_playground.metric_oracle import candidate_forms, cos_err, dense_step, eig_init, sym_pow

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge  # noqa: E402
from head_block_score import truth  # noqa: E402
from fa_diag_measured import fa_update  # noqa: E402

CANDS = ("diag", "polon", "eigkl", "eigtop", "polon_z", "polon_zj", "polon_zgrid", "eigtop_zgrid", "dense")


def load_side(a, mm, pays, merged, L, mod, side, dev, dt):
    names = {v: k for k, v in mm["names"].items()}
    i = names[(L, mod)]
    fx = mm["fixed"][(i, side)]
    D, q, U, K = (fx[x].to(dev) for x in ("D", "q", "U", "K"))
    ca, cb = torch.linalg.lstsq(torch.stack([q, torch.ones_like(q)], 1), D.unsqueeze(1)).solution.squeeze(1).tolist()
    d = D.numel()
    orient = lambda G: G if G.shape[-1] == d else G.T
    T, Gm = truth(merged, i, side, dev)
    G1, G2 = (orient(truth(p, i, side, dev)[1]).double() for p in pays)
    Gm = orient(Gm).double()
    r = Gm.shape[0]
    # ‖ḡ‖² unbiased from the two independent passes (momentum_model.md); the pooled mean carries pass noise
    g2_unb, g2_pool = (G1 * G2).sum().item(), (Gm * Gm).sum().item()
    shrink = math.sqrt(max(g2_unb, 0.0) / g2_pool)
    gbar = shrink * Gm
    Tt = ca * T + cb * torch.eye(d, dtype=torch.float64, device=dev)
    Sig = T - gbar.T @ gbar / r
    Sh = psd_sqrt(Sig)
    win = sorted({o for o, _, _ in mm["moms"]})[1:]
    Ms = torch.stack([mm["moms"][(o, i, side)] for o in win]).to(dev, dt)
    info = dict(layer=L, module=mod, side=side, d=d, r=r, ca=ca, cb=cb, shrink=shrink,
                snr=g2_unb / (r * Sig.diagonal().sum().item()),
                snr_pooled=g2_pool / (r * (T - Gm.T @ Gm / r).diagonal().sum().item()),
                sig_neg_frac=(torch.linalg.eigvalsh(Sig) < 0).double().mean().item())
    return dict(Tt=Tt.to(dt), Sh=Sh.to(dt), gbar=gbar.to(dt), G1=orient(truth(pays[0], i, side, dev)[1]).to(dt),
                D=D.to(dt), U=U.to(dt), K=K.to(dt), Ms=Ms, info=info)


def a_meas_of(signal_dir, L, mod, side):
    f = os.path.join(signal_dir, f"momentum_signal_step8000_L{L}.json")
    if os.path.exists(f):
        d_ = json.load(open(f))
        for r_ in (d_ if isinstance(d_, list) else d_.get("rows", [])):
            if (r_["layer"], r_["module"], r_["side"]) == (L, mod, side) and isinstance(r_.get("a_meas"), (int, float)):
                return float(r_["a_meas"])
    return 0.25


def run_side(a, spec, mm, pays, merged, dev, dt):
    L, mod, side = spec.split(".")
    L = int(L)
    S = load_side(a, mm, pays, merged, L, mod, side, dev, dt)
    Tt, Sh, gbar, Ms = S["Tt"], S["Sh"], S["gbar"], S["Ms"]
    r, d = gbar.shape
    Tis = sym_pow(Tt, -0.5)
    refs = dense_step(Ms, Tis)
    forms, zbest, not_pd, _, _ = candidate_forms(Tt, S["D"], S["U"], S["K"], Ms, refs)
    # diagonal variants, each with exact largest-λ eigenpairs at fill 1 (as eigtop): iterated FA (fa_top), excess over
    # the (k+1)-th eigenvalue (kp1_top), and the bound-descent optimum D* read from --Dfrom (dstar_top)
    T64, D64, kk = Tt.double(), S["D"].double(), S["U"].shape[1]
    for n, ref in (("fa_top", "one"), ("kp1_top", "kplus1")):
        if n in a.cands:
            Dv = D64.clone()
            for _ in range(4):
                Dv = fa_update(T64, Dv, kk, 1e-3 * T64.diagonal().mean(), ref)
            Uv, Kv = eig_init(T64, Dv.sqrt(), kk, "top")
            forms[n] = (Dv.sqrt().to(dt), Uv.to(dt), Kv.to(dt))
    if a.forms_from:       # external metrics {side: {name: (D, U, K)}} (e.g. dmm_variants.py --save_forms): cands "ext:<name>"
        ext = torch.load(a.forms_from, map_location="cpu", weights_only=False).get(spec, {})
        for n, (Dv, Uv, Kv) in ext.items():
            if f"ext:{n}" in a.cands:
                forms[f"ext:{n}"] = (Dv.to(dev, dt).sqrt(), Uv.to(dev, dt), Kv.to(dev, dt))
    if "dstar_top" in a.cands and a.Dfrom:
        src = {(r_["layer"], r_["module"], r_["side"]): r_ for f in a.Dfrom.split(",") for r_ in json.load(open(f))}
        if (L, mod, side) in src:
            Dv = torch.tensor(src[(L, mod, side)]["Dstar"], dtype=torch.float64, device=dev)
            Uv, Kv = eig_init(T64, Dv.sqrt(), kk, "top")
            forms["dstar_top"] = (Dv.sqrt().to(dt), Uv.to(dt), Kv.to(dt))
    rules = candidate_rules(forms, Tis)                # exact (float64-eigh msign): the static criteria
    rules_ns = candidate_rules(forms, Tis, ns=True)    # Newton-Schulz msign: the simulation loop
    # the two static criteria, as loss_closeness.py computes them
    gen = torch.Generator(device=dev).manual_seed(0)
    av = a_meas_of(a.signal_dir, L, mod, side)
    Msyn = av * gbar[None] + a.b2 ** 0.5 * torch.randn(a.draws, r, d, dtype=dt, device=dev, generator=gen) @ Sh
    static = {}
    for n, fn in rules.items():
        s_real = fn(Ms)
        static[n] = dict(J_T=0.0 if n == "dense" else cos_err(s_real, refs, Tt).mean().item(),
                         D_syn=onestep_decrease(fn(Msyn), gbar, Tt), D_real=onestep_decrease(s_real, S["G1"], Tt))
    for n in static:
        static[n]["Jloss_syn"] = 1 - static[n]["D_syn"] / static["dense"]["D_syn"]
        static[n]["Jloss_real"] = 1 - static[n]["D_real"] / static["dense"]["D_real"]
    Y0 = make_start(Tt.double(), gbar.double()).to(dt)
    s0 = Y0.norm().item()
    L0 = excess_loss(Y0, Tt).item()
    hz = sorted(a.horizons)
    out = dict(**S["info"], a=av, s0=s0, L0=L0, zbest=zbest, not_pd=not_pd, static=static, sim={},
               chains=a.chains, seed=a.seed)
    print(json.dumps(dict(side=spec, **{k: S["info"][k] for k in ("d", "snr", "snr_pooled", "shrink", "sig_neg_frac")},
                          L0=L0, s0=s0)), flush=True)
    # coarse pilot on the dense rule: locate the lr region (factor 4, few chains)
    t0 = time.time()
    pil = tune(rules_ns["dense"], Tt, Y0, Sh, [s0 * 4.0 ** -j for j in range(2, 10)], a.pilot_chains, hz[-1], hz,
               seed=a.seed + 1, factor=4.0, chunk=a.chunk)
    center = math.sqrt(pil["best"][hz[0]]["lr"] * pil["best"][hz[-1]]["lr"])
    out["pilot"] = dict(best={t: dict(lr=b["lr"], mean=b["mean"]) for t, b in pil["best"].items()}, sec=time.time() - t0)
    print(f"  pilot {time.time() - t0:.0f}s center lr/s0 {center / s0:.3g}", flush=True)
    for sched in a.schedules:
        runs = [(hz[-1], hz)] if sched == "const" else [(t, [t]) for t in hz]   # constant lr: one run gives all horizons
        for n in [c for c in a.cands if c in rules]:
            for horizon, evals in runs:
                t0 = time.time()
                grid = [center * 2 ** (j / 2) for j in range(-3, 4)]
                res = tune(rules_ns[n], Tt, Y0, Sh, grid, a.chains, horizon, evals, schedule=sched, seed=a.seed,
                           chunk=a.chunk, refine=(2 ** 0.25, 2 ** 0.125))
                for t in evals:
                    b = res["best"][t]
                    out["sim"].setdefault(sched, {}).setdefault(str(t), {})[n] = dict(
                        **b, lrs=res["lrs"], means=res["excess"][t].mean(1).tolist(),
                        chains=res["excess"][t][b["idx"]].tolist())
                print(f"  {sched} {n} T={horizon} {time.time() - t0:.0f}s " + " ".join(
                    f"[{t}] {res['best'][t]['mean'] / L0:.4g} lr/s0 {res['best'][t]['lr'] / s0:.3g}"
                    f"{'' if res['best'][t]['interior'] else ' EDGE'}" for t in evals), flush=True)
    return out


def summarize(root):
    rows = {}
    for f in sorted(glob.glob(os.path.join(root, "side_*.json"))):      # one file per (side, schedules, cands): merge
        o = json.load(open(f))
        key = (o["layer"], o["module"], o["side"])
        if key not in rows:
            rows[key] = o
        else:
            for sched, by_t in o["sim"].items():
                for t, sim in by_t.items():
                    rows[key]["sim"].setdefault(sched, {}).setdefault(t, {}).update(sim)
    rows = list(rows.values())
    summ = []
    for row in rows:
        st = row["static"]
        for sched, by_t in row["sim"].items():
            for t, sim in by_t.items():
                names = [n for n in CANDS if n in sim and n != "dense"]
                ex = {n: sim[n]["mean"] for n in sim}
                # paired (same noise) difference vs dense at each one's tuned lr
                dch = torch.tensor(sim["dense"]["chains"])
                paired = {n: dict(mean=(torch.tensor(sim[n]["chains"]) - dch).mean().item(),
                                  se=((torch.tensor(sim[n]["chains"]) - dch).std() / math.sqrt(dch.numel())).item())
                          for n in sim}
                summ.append(dict(
                    side=f"{row['layer']}.{row['module']}.{row['side']}", d=row["d"], sched=sched, T=int(t),
                    excess_rel={n: ex[n] / row["L0"] for n in ex}, se_rel={n: sim[n]["se"] / row["L0"] for n in sim},
                    paired_vs_dense_rel={n: {k: v / row["L0"] for k, v in p.items()} for n, p in paired.items()},
                    all_interior=all(sim[n]["interior"] for n in sim),
                    best=min(ex, key=ex.get), dense_best=min(ex, key=ex.get) == "dense",
                    rho_Jcos=spearman([ex[n] for n in names], [st[n]["J_T"] for n in names]),
                    rho_Jloss_syn=spearman([ex[n] for n in names], [st[n]["Jloss_syn"] for n in names]),
                    rho_Jloss_real=spearman([ex[n] for n in names], [st[n]["Jloss_real"] for n in names]),
                    static={n: dict(J_T=st[n]["J_T"], Jloss_syn=st[n]["Jloss_syn"], Jloss_real=st[n]["Jloss_real"])
                            for n in st}))
    json.dump(summ, open(os.path.join(root, "summary.json"), "w"), indent=1)
    for s in summ:
        print(f"\n{s['side']} {s['sched']} T={s['T']} interior={s['all_interior']} best={s['best']} "
              f"rho(J_cos)={s['rho_Jcos']:.2f} rho(Jloss_syn)={s['rho_Jloss_syn']:.2f} rho(Jloss_real)={s['rho_Jloss_real']:.2f}")
        for n in sorted(s["excess_rel"], key=s["excess_rel"].get):
            p = s["paired_vs_dense_rel"][n]
            print(f"   {n:13s} excess/L0 {s['excess_rel'][n]:.4g} ± {s['se_rel'][n]:.2g}  vs dense {p['mean']:+.3g} ± {p['se']:.2g}"
                  f"  J_T {s['static'][n]['J_T']:.3f} Jloss_syn {s['static'][n]['Jloss_syn']:.3f}")
    # markdown: one table per (schedule, horizon); rows = sides, columns = candidates (excess / L0), then the Spearmans
    med = lambda v: sorted(v)[len(v) // 2] if len(v) % 2 else 0.5 * (sorted(v)[len(v) // 2 - 1] + sorted(v)[len(v) // 2])
    for sched, T in sorted({(s["sched"], s["T"]) for s in summ}):
        ss = [s for s in summ if s["sched"] == sched and s["T"] == T]
        print(f"\n### {sched}, T = {T}\n")
        print("| side | " + " | ".join(CANDS) + " | best | ρ(J_cos) | ρ(J_loss syn) | ρ(J_loss real) |")
        print("|---" * (len(CANDS) + 5) + "|")
        for s in ss:
            ex = s["excess_rel"]
            print(f"| {s['side']} | " + " | ".join(f"{ex[n]:.3f}" if n in ex else "—" for n in CANDS) +
                  f" | {s['best']} | {s['rho_Jcos']:.2f} | {s['rho_Jloss_syn']:.2f} | {s['rho_Jloss_real']:.2f} |")
        print(f"\nmedian ρ: J_cos {med([s['rho_Jcos'] for s in ss]):.2f}, J_loss syn {med([s['rho_Jloss_syn'] for s in ss]):.2f}, "
              f"J_loss real {med([s['rho_Jloss_real'] for s in ss]):.2f}; dense best on {sum(s['dense_best'] for s in ss)}"
              f"/{len(ss)}; all optima interior: {all(s['all_interior'] for s in ss)}")
    print("LONGRUN_SUMMARY_OK", len(summ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/moms8000_every10_live.pt")
    ap.add_argument("--acc", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p1.pt,"
                                     "/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p2.pt")
    ap.add_argument("--signal_dir", default="results/oracle_window")
    ap.add_argument("--sides", default="")
    ap.add_argument("--horizons", default="200,1000")
    ap.add_argument("--schedules", default="const")
    ap.add_argument("--chains", type=int, default=8)
    ap.add_argument("--cands", default=",".join(CANDS))
    ap.add_argument("--pilot_chains", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--draws", type=int, default=64)
    ap.add_argument("--b2", type=float, default=0.0706)
    ap.add_argument("--Dfrom", default="", help="spectral_bound_D json(s) with Dstar, for the dstar_top candidate")
    ap.add_argument("--forms_from", default="", help="pt of {side: {name: (D, U, K)}} external metrics; cands 'ext:<name>'")
    ap.add_argument("--out_dir", default="results/longrun_quadratic")
    ap.add_argument("--summarize", default=None)
    a = ap.parse_args()
    if a.summarize:
        return summarize(a.summarize)
    a.horizons = [int(x) for x in a.horizons.split(",")]
    a.schedules = a.schedules.split(",")
    a.cands = a.cands.split(",")
    torch.backends.cuda.matmul.allow_tf32 = False
    dev, dt = torch.device("cuda"), torch.float32
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    pays = [torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")]
    assert len(pays) == 2
    merged = merge(pays)
    os.makedirs(a.out_dir, exist_ok=True)
    for spec in a.sides.split(","):
        out = run_side(a, spec, mm, pays, merged, dev, dt)
        out["argv"] = sys.argv
        tag = "_".join(a.schedules) + "_" + "-".join(a.cands)
        json.dump(out, open(os.path.join(a.out_dir, f"side_{spec}_{tag}.json"), "w"), indent=1)
        print(f"LONGRUN_SIDE_OK {spec}", flush=True)


if __name__ == "__main__":
    main()
