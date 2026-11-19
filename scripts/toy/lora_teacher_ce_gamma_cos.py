"""Two explicit-schedule tests in the CE toy, sweep-G setting, base = dimuon_mfro at its tuned peak lr with HF linear
decay (B128: lr 0.55, T1125; B16: lr 0.18, T9000; radius_runs_G.jsonl grid bests), production arithmetic (ce_mgd mode
"prod": fp16 Polar Express, bf16 momentum), Blackwell only (data fingerprint = lora_teacher_ce_zo.REF_FP).

TEST 1 (gamma): ce_mgd arm kdir with delta_A = delta_B = 0 and gamma_A(t) = gamma_B(t) = gamma(t), linear in t from
  gamma_0 to gamma_1 (5 keypoints on a straight line; ce_mgd.interp then gives gamma exactly linear in t / (T - 1)).
  Per singular direction i of W = s B A the branch step gains are k_i ∝ (S_i / mean S)^gamma, rescaled so each
  branch's merged step keeps its Frobenius norm (shape only). Configs: base (0 -> 0), a (-0.5 -> 0), b (0 -> 0.5),
  c (-0.5 -> 0.5), d (-1 -> 1).
TEST 2 (cos): lr shapes at eta_p in {1.0, 1.15, 1.3} x the tuned peak, against linear decay at the tuned peak:
  cosine eta_p (1 + cos(pi t / T)) / 2; hsq = hold eta_p for t < T/4 then eta_p (1 - u)^2, u = (t - T/4) / (3T/4)
  (WSD-style hold then convex decay); hlin = the same hold then eta_p (1 - u). Implemented as the ce_mgd c1 arm with one keypoint per step (K = T): ln c_t = ln(lr_cos(t) /
  lr_lin(t)), so interp returns ln c_t at step t and the merged step is multiplied by c_t (merged rule is linear in
  lr). The linear config has ln c = 0, i.e. c = 1 exactly (= base).

Batching: per (test, B) ONE batched run holds every config x seeds FIT 100-102 + UNSEEN 200-202, base included; all
comparisons are paired per seed inside that batch (the final KL depends on the batch cell count at 1e-5-1e-4).
TEST 1 at B128 also records the singular values of W = s B A of every cell at t / T in FRACS.

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_gamma_cos.py sanity <B> <T_short>
    ... run gamma <B>
    ... run cos <B>
    ... summary > results/lora_teacher_ce/gamma_cos/summary.txt
"""
import json
import math
import os
import sys
import time

import torch

import ce_mgd as mg
from lora_teacher_ce_zo import REF_FP, paired

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results",
                   "lora_teacher_ce")
OUT = os.path.join(RES, "gamma_cos")
MODE, K = "prod", 5
LR_STAR = {128: 0.55, 16: 0.18}                        # radius_runs_G.jsonl, dimuon_mfro grid best per B
T_FULL = {128: 1125, 16: 9000}                         # N = 144000 examples-batches / B
FIT, UNSEEN = (100, 101, 102), (200, 201, 202)
SEEDS = FIT + UNSEEN
GAMMA_CFGS = {"base": (0.0, 0.0), "a": (-0.5, 0.0), "b": (0.0, 0.5), "c": (-0.5, 0.5), "d": (-1.0, 1.0)}
# (shape, eta_p / tuned peak); "lin" = the base (linear decay at the tuned peak)
COS_CFGS = {"lin": None, **{f"{k}{m:.2f}": (k, m) for k in ("cos", "hsq", "hlin") for m in (1.0, 1.15, 1.3)}}
# TEST 2b (bracket): cos and hsq peaks bracketed from below, hsq hold fraction h in {1/4, 1/8, 0}: (shape, mult, h)
BRACKET_CFGS = {"lin": None, **{f"cos{m:.2f}": ("cos", m) for m in (0.7, 0.85, 1.0, 1.15)},
                **{f"hsq{m:.2f}_h{h:g}": ("hsq", m, h) for h in (0.25, 0.125, 0.0) for m in (0.7, 0.85, 1.0, 1.15)}}
CFGS = {"gamma": GAMMA_CFGS, "cos": COS_CFGS, "bracket": BRACKET_CFGS}
FRACS = (0.01, 0.1, 0.25, 0.5, 1.0)
FP = None


def setup():
    global FP
    torch.backends.cuda.matmul.allow_tf32 = False
    name = torch.cuda.get_device_name(0)
    if "RTX PRO 6000 Blackwell" not in name:
        raise SystemExit(f"refusing to run on {name}: CE-toy data depend on the GPU model; Blackwell only")
    from ce_rng_device_check import fingerprint
    FP = fingerprint()
    if FP != REF_FP:
        raise SystemExit(f"data fingerprint {FP!r} != reference {REF_FP!r}")
    os.makedirs(OUT, exist_ok=True)


def log(path, rec):
    rec = dict(rec, gpu=torch.cuda.get_device_name(0), fingerprint=FP, t=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec)[:600], flush=True)


def gamma_theta(g0, g1):
    """kdir theta (K, 4) = (gamma_A, delta_A, gamma_B, delta_B) per keypoint: gamma linear g0 -> g1, delta 0."""
    g = torch.linspace(g0, g1, K, dtype=torch.float64)
    th = torch.zeros(K, 4, dtype=torch.float64)
    th[:, 0] = g
    th[:, 2] = g
    return th


def target_lr(cfg, t, T, peak):
    """Schedule shapes of TEST 2 at step t < T (peak = tuned lr*, eta_p = mult x peak):
    cos   eta_p (1 + cos(pi t / T)) / 2
    hsq   eta_p for t < hT, then eta_p (1 - u)^2, u = (t - hT) / ((1 - h) T)   (hold, then convex decay)
    hlin  eta_p for t < hT, then eta_p (1 - u)                                (hold, then linear decay)
    None  peak (T - t) / T (the base's HF linear decay).
    cfg = (shape, mult) or (shape, mult, h); h = hold fraction, default 1/4."""
    if cfg is None:
        return peak * (T - t) / T
    kind, mult = cfg[0], cfg[1]
    h = cfg[2] if len(cfg) > 2 else 0.25
    eta = mult * peak
    if kind == "cos":
        return eta * (1 + math.cos(math.pi * t / T)) / 2
    u = max(0.0, (t - h * T) / ((1 - h) * T))
    return eta * ((1 - u) ** 2 if kind == "hsq" else (1 - u))


def cos_lnc(cfg, lin):
    """ln(lr_target(t) / lr_lin(t)) for t < T; lin = the Toy's linear-decay lrs (lr* (T - t) / T). 0 for the base."""
    T = len(lin)
    if cfg is None:
        return torch.zeros(T, dtype=torch.float64)
    return torch.tensor([math.log(target_lr(cfg, t, T, lin[0]) / lin[t]) for t in range(T)], dtype=torch.float64)


def build(test, B, T, arm_override=None):
    """Toy + meta for one (test, B) batch: cells config-major, SEEDS within each config."""
    cfgs = CFGS[test]
    names = list(cfgs)
    seeds = [s for _ in names for s in SEEDS]
    arm = arm_override or ("kdir" if test == "gamma" else "c1")
    a_ = mg.g_namespace(N=T * B)
    tt = mg.Toy(seeds, B, LR_STAR[B], arm=arm, mode=MODE, a_=a_)
    assert tt.T == T, (tt.T, T)
    if arm == "base":
        return tt, [], names
    if test == "gamma":
        th = torch.stack([gamma_theta(*cfgs[n]) for n in names])
    else:
        th = torch.stack([cos_lnc(cfgs[n], tt.lrs) for n in names])
    meta = [th.repeat_interleave(len(SEEDS), 0).to("cuda", tt.dt)]
    return tt, meta, names


@torch.no_grad()
def run_rec(tt, meta, rec_steps=()):
    """Toy.run's loop (same ops), plus the singular values of W_k = s B_k A_k (k = 1, 2) after step t + 1 in rec_steps."""
    gens = tt.new_gens()
    st = [p.clone() for p in tt.init]
    meta = [m.detach() for m in meta]
    svals = {}
    for t in range(tt.T):
        X, Y = tt.data(gens)
        st = tt.step(st, t, meta, X, Y, graph=False)
        if t + 1 in rec_steps:
            svals[t + 1] = [mg.svd_factors(st[k].double(), st[2 + k].double(), tt.scale)[5].tolist() for k in (0, 1)]
    return tt.kl(st), svals


def cmd_sanity(B, T_short, tests="gamma,cos"):
    """(i) every test's theta = 0 cells equal an arm='base' Toy in the identical cell layout, bit for bit, at T_short
    (and the non-zero configs differ); (ii) the realized gamma(t) and lr(t) of one cell at a few steps."""
    B, T_short = int(B), int(T_short)
    res = dict(B=B, T=T_short)
    tests = tests.split(",")
    for test in tests:
        tt, meta, names = build(test, B, T_short)
        kl, _ = run_rec(tt, meta)
        tb, _, _ = build(test, B, T_short, arm_override="base")
        klb, _ = run_rec(tb, [])
        kl, klb = kl.view(len(names), -1), klb.view(len(names), -1)
        res[f"{test}_base_maxdiff"] = (kl[0] - klb[0]).abs().max().item()
        res[f"{test}_arm_vs_base_maxdiff"] = {n: (kl[i] - kl[0]).abs().max().item() for i, n in enumerate(names)}
    res["pass"] = all(res[f"{k}_base_maxdiff"] == 0.0 for k in tests) and all(
        v > 0 for k in tests for n, v in res[f"{k}_arm_vs_base_maxdiff"].items() if n not in ("base", "lin"))
    # (ii) realized schedules at the FULL horizon (meta only; no run)
    T = T_FULL[B]
    steps = [0, 1, T // 8, T // 4, T // 2, (3 * T) // 4, T - 1]
    if "gamma" in tests:
        tt, meta, names = build("gamma", B, T)
        i = names.index("d") * len(SEEDS)
        res["gamma_d_realized"] = {t: [round(v, 6) for v in mg.interp(meta[0], t, T)[i].tolist()] for t in steps}
    rows = {}
    for test in tests:
        if test == "gamma":
            continue
        tt, meta, names = build(test, B, T)
        for n in names:
            i = names.index(n) * len(SEEDS)
            rows[n] = {t: dict(lr=tt.lrs[t] * math.exp(mg.interp(meta[0], t, T)[i].item()),
                               target=target_lr(CFGS[test][n], t, T, tt.lrs[0])) for t in steps}
    res["lr_realized"] = rows
    log(os.path.join(OUT, "sanity.jsonl"), res)
    if not res["pass"]:
        raise SystemExit("SANITY FAIL")
    print("SANITY PASS", flush=True)


def cmd_run(test, B):
    B = int(B)
    T = T_FULL[B]
    tt, meta, names = build(test, B, T)
    rec = sorted({max(1, int(round(f * T))) for f in FRACS}) if test == "gamma" and B == 128 else ()
    torch.cuda.synchronize()
    t0 = time.time()
    kl, sv = run_rec(tt, meta, rec)
    torch.cuda.synchronize()
    kl = kl.view(len(names), len(SEEDS)).tolist()
    log(os.path.join(OUT, f"{test}_B{B}.jsonl"),
        dict(test=test, B=B, T=T, lr=LR_STAR[B], seeds=list(SEEDS), configs=names,
             cfg_values={n: CFGS[test][n] for n in names},
             kl=dict(zip(names, kl)), svals={str(k): v for k, v in sv.items()}, sec=time.time() - t0,
             cells=tt.C, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9))


def _last(path):
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    return rows[-1] if rows else None


def bracket_status(r):
    """Per schedule family (shape, h): the peak multiplier with the lowest mean Delta UNSEEN (and FIT); bracketed iff
    a strictly higher mean Delta exists at a lower AND at a higher multiplier in this batch."""
    kb = r["kl"]["lin"]
    fam = {}
    for n in r["configs"]:
        v = r["cfg_values"][n]
        if v is None:
            continue
        key = (v[0], v[2] if len(v) > 2 else None)
        fam.setdefault(key, []).append((v[1], n))
    lines = []
    for key, items in fam.items():
        items.sort()
        parts = []
        for which, sl in (("UNSEEN", slice(3, 6)), ("FIT", slice(0, 3))):
            d = [(m, paired(r["kl"][n][sl], kb[sl])[0]) for m, n in items]
            j = min(range(len(d)), key=lambda i: d[i][1])
            st = "bracketed" if 0 < j < len(d) - 1 else ("edge-low" if j == 0 else "edge-high")
            parts.append(f"{which} best x{d[j][0]:.2f} ({d[j][1] * 1e4:+.2f}) {st}")
        lines.append(f"     bracket {key[0]}" + (f" h{key[1]:g}" if key[1] is not None else "") + ": " + "; ".join(parts))
    return lines


def cmd_summary():
    out = ["# CE toy, sweep G, dimuon_mfro base at tuned lr (B128 0.55 T1125, B16 0.18 T9000), prod arithmetic.",
           "# Driver: scripts/toy/lora_teacher_ce_gamma_cos.py; records: results/lora_teacher_ce/gamma_cos/*.jsonl.",
           "# Delta = KL_final(config) - KL_final(base), paired per seed in ONE batch per (test, B) (base copy inside).",
           "# Mean +- paired SE over 3 seeds (SE = sd(diffs)/sqrt(3)); FIT = seeds 100-102, UNSEEN = 200-202. Units 1e-4.",
           ""]
    fps = set()
    s = _last(os.path.join(OUT, "sanity.jsonl"))
    for path in sorted(os.listdir(OUT)):
        if path.endswith(".jsonl"):
            for l in open(os.path.join(OUT, path)):
                fps.add(json.loads(l)["fingerprint"])
    out.append(f"# fingerprint(s): {sorted(fps)}")
    for f in ("sanity.jsonl",):
        rows = [json.loads(l) for l in open(os.path.join(OUT, f))]
        for r in rows:
            out.append(f"# sanity B{r['B']} T{r['T']}: pass={r['pass']} " + " ".join(
                f"{k} {v}" for k, v in r.items() if k.endswith("_base_maxdiff") and "arm_vs" not in k))
    out.append("")
    for test, title, base in (("gamma", "TEST 1: kdir, delta = 0, gamma(t) linear gamma_0 -> gamma_1 (both branches)",
                               "base"),
                              ("cos", "TEST 2: lr shapes at eta_p = mult x tuned peak vs linear at tuned peak (cos = cosine decay; hsq = hold T/4 then "
                               "(1-u)^2; hlin = hold T/4 then (1-u))",
                               "lin"),
                              ("bracket", "TEST 2b: peak bracket for cos and hsq, hsq hold fraction h (name hsq<mult>_h<h>; "
                               "h = 0 is pure (1-t/T)^2), vs linear at tuned peak; one batch per B", "lin")):
        out.append(f"## {title}")
        out.append(f"{'B':>4} {'config':>8} {'value':>12} {'KL base FIT':>12} {'Delta FIT':>18} {'Delta UNSEEN':>18}"
                   f"   per-seed FIT | UNSEEN")
        for B in (128, 16):
            r = _last(os.path.join(OUT, f"{test}_B{B}.jsonl"))
            if r is None:
                out.append(f"{B:>4}  (missing)")
                continue
            kb = r["kl"][base]
            for n in r["configs"]:
                if n == base:
                    continue
                k = r["kl"][n]
                mf, sf, df = paired(k[:3], kb[:3])
                mu, su, du = paired(k[3:], kb[3:])
                val = r["cfg_values"][n]
                vs = f"{val[0]:+.1f}->{val[1]:+.1f}" if test == "gamma" else f"{val[0]} x{val[1]:.2f}"
                if len(val) > 2:
                    vs += f" h{val[2]:g}"
                out.append(f"{B:>4} {n:>8} {vs:>12} {sum(kb[:3]) / 3:12.6f} {mf * 1e4:+8.2f} +- {sf * 1e4:5.2f}"
                           f" {mu * 1e4:+8.2f} +- {su * 1e4:5.2f}   "
                           + " ".join(f"{x * 1e4:+.2f}" for x in df) + " | " + " ".join(f"{x * 1e4:+.2f}" for x in du))
            out.append(f"     batch: {r['cells']} cells, {r['sec']:.0f} s")
            if test == "bracket":
                out += bracket_status(r)
        out.append("")
    r = _last(os.path.join(OUT, "gamma_B128.jsonl"))
    if r is not None and r["svals"]:
        out.append("## sigma spread of W = s B A (LoRA product), base cells, B128 T1125: rho = sigma_max / sigma_min "
                   "(16th), median over the 2 pairs per seed, then median [min, max] over the 6 seeds;")
        out.append("## step-ratio rho^gamma = largest-to-smallest gain ratio a gamma induces (gains k_i ∝ "
                   "(S_i / mean S)^gamma)")
        out.append(f"{'t/T':>6} {'step':>6} {'rho median':>12} {'[min, max]':>24} {'rho^0.25':>9} {'rho^0.5':>9}"
                   f" {'rho^1':>9}")
        names = r["configs"]
        ib = names.index("base")
        for f in FRACS:
            step = max(1, int(round(f * r["T"])))
            sv = r["svals"][str(step)]               # [pair][cell][r]
            rhos = []
            for j in range(len(SEEDS)):
                c = ib * len(SEEDS) + j
                pr = sorted(sv[k][c][0] / sv[k][c][-1] for k in (0, 1))
                rhos.append(sum(pr) / 2)              # median of 2
            rhos.sort()
            med = (rhos[2] + rhos[3]) / 2
            out.append(f"{f:6.2f} {step:6d} {med:12.3g} {'[%.3g, %.3g]' % (rhos[0], rhos[-1]):>24} {med ** 0.25:9.3g}"
                       f" {med ** 0.5:9.3g} {med:9.3g}")
        out.append("")
    print("\n".join(out))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd != "summary":
        setup()
    {"sanity": cmd_sanity, "run": cmd_run, "summary": cmd_summary}[cmd](*sys.argv[2:])
