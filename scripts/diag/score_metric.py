"""Score d-side metrics ("rules") at a saved state on the whole-network noisy-quadratic model
(lora_playground/metric_score.py; docs/notes/polar_step_flow.md §5i).

  run      one shard (one GPU): noise gradients, row whiteners, progress, this rank's samples and probes
  analyze  merge the shards of one or more state dirs into summary.json and a table

Batch selection as results/kp_test/kp.py: eval set = the first 10 x 4 microbatches of a seed-1 loader (B16 batches);
noise sample b = the B16 gradient of batch b of a seed-3 loader, b = 0..47; samples are b = 0..n_samples-1 (shard
rank takes b % nrank == rank); probes p = 0..n_probe-1 the same way. η(t) = 1 - t / 9000 at the checkpoint's step.

  for i in 0 1 2 3: CUDA_VISIBLE_DEVICES=$i python scripts/diag/score_metric.py run --ckpt <dir> \
      --out results/metric_score/<tag>/shard$i.pt --rank $i --nrank 4 [--shares s1,s2] [--exact]
  python scripts/diag/score_metric.py analyze results/metric_score/<tag> [...]
"""
import argparse
import glob
import json
import os
import shlex
import statistics
import time

import torch

from lora_playground.applied_metric import Checkpoint
from lora_playground.metric_score import (RULES, LoraLLMNet, Metric, Scorer, ScoreState, psd_pow, score_shard,
                                          summarize)
from lora_playground.train import hold_power_lambda


class FileComm:
    """allreduce over shards through files: each rank writes its object, waits for all ranks, returns the list."""

    def __init__(self, root, rank, nrank, timeout=7200):
        self.root, self.rank, self.nrank, self.timeout = root, rank, nrank, timeout
        os.makedirs(root, exist_ok=True)

    def allreduce(self, key, obj):
        p = os.path.join(self.root, f"{key}_r{self.rank}.pt")
        torch.save(obj, p + ".tmp")
        os.replace(p + ".tmp", p)
        paths = [os.path.join(self.root, f"{key}_r{r}.pt") for r in range(self.nrank)]
        t0 = time.time()
        while not all(os.path.exists(q) for q in paths):
            assert time.time() - t0 < self.timeout, f"FileComm {key}: ranks missing after {self.timeout}s"
            time.sleep(5)
        return [torch.load(q, weights_only=False) for q in paths]


def run_config(meta):
    """lr, schedule and adapter scale of the run, from the checkpoint's command line (argparse: last value wins)."""
    toks = shlex.split(meta["cfg_snapshot"]["command"])

    def last(flag, default=None, typ=float):
        v = [toks[i + 1] for i, t in enumerate(toks[:-1]) if t == flag]
        return typ(v[-1]) if v else default
    cfg = {"lr": last("--lr"), "max_steps": last("--max_steps", typ=int),
           "sched": last("--lr_scheduler_type", typ=str), "hold_frac": last("--hold_frac"),
           "decay_power": last("--decay_power"), "warmup_steps": last("--warmup_steps", 0, int),
           "lora_r": last("--lora_r", typ=int), "lora_alpha": last("--lora_alpha", typ=int),
           "lora_plus": last("--lora_plus_multiplier", 1.0), "cw_merged_fro": "--cw_merged_fro" in toks}
    assert cfg["sched"] == "hold_power" and cfg["warmup_steps"] == 0, cfg
    assert cfg["lora_alpha"] == cfg["lora_r"], f"merged weight W0 + (alpha/r) B A assumed at scale 1: {cfg}"
    assert cfg["lora_plus"] == 1.0 and cfg["cw_merged_fro"], cfg
    return cfg


def run(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    log = lambda m: print(f"[rank {a.rank} {time.time() - t0:5.0f}s] {m}", flush=True)
    dev = torch.device("cuda")
    ck = Checkpoint(a.ckpt)
    cfg = run_config(ck.meta)
    eta = hold_power_lambda(ck.step, max_steps=cfg["max_steps"], hold_frac=cfg["hold_frac"],
                            decay_power=cfg["decay_power"])
    lr_eff = cfg["lr"] * eta
    state = ScoreState(ck, a.shares.split(",") if a.shares else (), dev=dev, dtype=torch.float32)
    rules = a.rules.split(",")
    kinds = a.kinds.split(",")
    n_pairs = len(ck.ps)
    pre = torch.load(a.prep, weights_only=False) if a.prep else None
    if pre is not None:
        assert pre["ckpt"] == a.ckpt, (pre["ckpt"], a.ckpt)
    metrics, info = {}, {}
    for R in rules:
        if pre is not None and R in pre["metrics"]:
            metrics[R] = {k: Metric(*(t.to(dev) if t is not None else None for t in v[:3]), info=v[3])
                          for k, v in pre["metrics"][R].items()}
        else:
            metrics[R] = {(i, s): RULES[R](state, i, s) for i in range(n_pairs) for s in "AB"}
        fb = [m.info.get("fallback") for m in metrics[R].values()]
        ls = [m.info["l"] for m in metrics[R].values() if "l" in m.info]
        info[R] = {"n_fallback": sum(bool(x) for x in fb if x is not None),
                   "median_level_stored": statistics.median(ls) if ls else None}
        log(f"rule {R}: {info[R]}")
    Cr_isqrt = {}
    if "lin" in kinds and pre is not None:
        Cr_isqrt = {k: v.to(dev) for k, v in pre["Cr_isqrt"].items()}
    elif "lin" in kinds:
        for i in range(n_pairs):
            for s in "AB":
                mom = state.moments(i, s)
                if mom is not None:
                    Cr_isqrt[(i, s)] = psd_pow(mom[1], -0.5).float()
        log(f"lin: Cr^-1/2 on {len(Cr_isqrt)} sides with shares, identity elsewhere")
    state._mom.clear()
    net = LoraLLMNet(a.ckpt, model=a.model, data_dir=a.data_dir, n_batches=a.n_batches, n_noise=a.n_noise,
                     gn_fp32=not a.gn_bf16)
    log(f"model + data loaded; step {ck.step}, η {eta:.4f}, lr_eff {lr_eff:.5f}")
    sc = Scorer(net, metrics, lr_eff, kinds=kinds, Cr_isqrt=Cr_isqrt, rules=rules)
    samples = [b for b in range(a.n_samples) if b % a.nrank == a.rank][:a.max_samples or None]
    probes = [p for p in range(a.n_probe) if p % a.nrank == a.rank]
    split = samples[:a.split_per_rank]
    within = samples[:a.within_per_rank] if a.within_per_rank else samples
    noise_ids = [b for b in range(a.n_noise) if b % a.nrank == a.rank]
    comm = FileComm(a.comm_dir, a.rank, a.nrank) if a.nrank > 1 else None
    meta = {"ckpt": a.ckpt, "step": ck.step, "eta": eta, "lr": cfg["lr"], "lr_eff": lr_eff, "run_cfg": cfg,
            "gn_fp32": not a.gn_bf16, "rules": rules,
            "kinds": kinds, "rule_info": info, "args": vars(a), "rank": a.rank}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    def save(res):
        torch.save({**res, "meta": meta}, a.out + ".tmp")
        os.replace(a.out + ".tmp", a.out)
    res = score_shard(net, sc, net.noise_grad, a.n_noise, samples, probes=probes, split_samples=split,
                      within_samples=within, exact=a.exact, log=log, save=save, noise_ids=noise_ids, comm=comm)
    save(res)
    log(f"METRIC_SCORE_SHARD_OK rank {a.rank}: {len(res['samples'])} samples, {len(res['probes'])} probes")


def prep(a):
    """Build the share-dependent factors once (the shares are ~13 GB per dir): polon-like (Dinv, U, λ, info) on every
    side and lin's Cr^-1/2 on the sides with shares, saved on CPU for `run --prep`."""
    t0 = time.time()
    ck = Checkpoint(a.ckpt)
    state = ScoreState(ck, a.shares.split(","), dev=torch.device("cuda"), dtype=torch.float32)
    out = {"ckpt": a.ckpt, "metrics": {"polonlike": {}}, "Cr_isqrt": {}}
    cpu = lambda t: None if t is None else t.cpu()
    for i in range(len(ck.ps)):
        for s in "AB":
            m = RULES["polonlike"](state, i, s)
            out["metrics"]["polonlike"][(i, s)] = (cpu(m.Dinv), cpu(m.U), cpu(m.lam), m.info)
            mom = state.moments(i, s)
            if mom is not None:
                out["Cr_isqrt"][(i, s)] = psd_pow(mom[1], -0.5).float().cpu()
                print(f"side {i}{s}: {m.info} {time.time() - t0:.0f}s", flush=True)
            state._mom.clear()
    torch.save(out, a.out)
    print(f"PREP_OK {len(out['Cr_isqrt'])} sides with shares -> {a.out} {time.time() - t0:.0f}s", flush=True)


def fmt(t, d=4):
    return f"{t[0]:.{d}e} ± {t[1]:.1e}"


def label(R, k, row):
    """Row label; a rule that fell back to another metric on some sides says on how many it is itself."""
    if row.get("n_fallback"):
        return f"{R}[{row['n_sides'] - row['n_fallback']}of{row['n_sides']},rest l1]/{k}"
    return f"{R}/{k}"


def analyze(a):
    table = {}
    for dd in a.dirs:
        shards = [torch.load(p, weights_only=False) for p in sorted(glob.glob(os.path.join(dd, "shard*.pt")))]
        meta = shards[0]["meta"]
        out = {"meta": {k: meta[k] for k in ("ckpt", "step", "eta", "lr_eff", "rule_info")}, "rows": {}}
        for subset_name, subset in (("all", None), ("b<16", set(range(16)))):
            rows = summarize(shards, ref="cand", sample_subset=subset)
            for (R, k), v in rows.items():
                v["n_fallback"] = meta["rule_info"].get(R, {}).get("n_fallback", 0)
                v["n_sides"] = 2 * len(shards[0]["names"])
            out["rows"][subset_name] = {label(R, k, v): v for (R, k), v in rows.items()}
        json.dump(out, open(os.path.join(dd, "summary.json"), "w"), indent=1, default=str)
        table[dd] = out
        print(f"=== {dd}  step {meta['step']}  η {meta['eta']:.4f}  ckpt {meta['ckpt']}")
        print(f"    rule info: {meta['rule_info']}")
        for key, r in out["rows"]["all"].items():
            msg = (f"{key:14s} n={r['n_samples']:2d} n_in={r['n_within']:2d} N {fmt(r['N'])} N/cand {r.get('N_ratio', (float('nan'),) * 2)[0]:.4f}"
                   f"±{r.get('N_ratio', (0, float('nan')))[1]:.4f} χ {r['chi'][0]:.3f}±{r['chi'][1]:.3f}")
            if "pi" in r:
                msg += f" π {r['pi']:.4e}±{r.get('pi_se', float('nan')):.1e}"
                msg += f" π/cand {r.get('pi_ratio', float('nan')):.4f}±{r.get('pi_ratio_se', float('nan')):.4f}"
                msg += f" (split-half {r.get('pi_split_half_ratio', float('nan')):.4f})"
            if "F" in r:
                msg += (f" F {fmt(r['F'])} F/cand {r.get('F_ratio', (float('nan'),) * 2)[0]:.4f}"
                        f"±{r.get('F_ratio', (0, float('nan')))[1]:.4f}")
            if "qa" in r:
                msg += f" qa/cand {r['qa_ratio'][0]:.4f}±{r['qa_ratio'][1]:.4f}"
            print(msg)
            if "module_share" in r:
                print("      N by module: " + " ".join(f"{m} {v:.3f}" for m, v in r["module_share"].items())
                      + f" (split/N {r['split_check'][0]:.4f}, {r['n_split']} samples)")
        r16 = out["rows"]["b<16"]
        if "l1/linR" in r16 and r16["l1/linR"]["n_samples"] > 1:
            r = r16["l1/linR"]
            print(f"    b<16 (kp_test linR samples): N/cand {r['N_ratio'][0]:.4f}±{r['N_ratio'][1]:.4f}"
                  + (f" qa/cand {r['qa_ratio'][0]:.4f}±{r['qa_ratio'][1]:.4f}" if "qa_ratio" in r else "")
                  + f" π_cs/cand {r.get('pi_cs_ratio', float('nan')):.4f} π/cand {r.get('pi_ratio', float('nan')):.4f}")


def own(a):
    """Own-state comparison: rule Ra at state A over rule Rb at state B, for π, N and F.

    The two states are different runs, so the ratio's SE is unpaired, by the delta method on independent means:
    SE(x/y) = (x/y) sqrt((se_x/x)² + (se_y/y)²), with se = SE over samples (N), probes (F) or the jackknife (π).
    Both states use the same noise-batch and probe indices, so a paired-by-index ratio is printed beside it."""
    from lora_playground.metric_score import _ratio_se

    def load(dd):
        return [torch.load(p, weights_only=False) for p in sorted(glob.glob(os.path.join(dd, "shard*.pt")))]
    A, B = load(a.dir_a), load(a.dir_b)
    ka, kb = (a.rule_a, a.kind), (a.rule_b, a.kind)
    ra, rb = summarize(A, ref=a.rule_a)[ka], summarize(B, ref=a.rule_b)[kb]

    def unpaired(x, sx, y, sy):
        r = x / y
        return r, abs(r) * ((sx / x) ** 2 + (sy / y) ** 2) ** 0.5

    def merged(sh, field, key):
        S = {}
        for s in sh:
            for i, rec in s[field].items():
                if key in rec:
                    S[i] = rec[key]
        return S
    out = {}
    print(f"{a.rule_a}@{a.dir_a} / {a.rule_b}@{a.dir_b} ({a.kind})")
    for name, val, se in (("pi", "pi", "pi_se"), ("N", "N", None), ("F", "F", None)):
        if se:
            x, sx, y, sy = ra[val], ra[se], rb[val], rb[se]
            paired = None
        else:
            x, sx = ra[val]
            y, sy = rb[val]
            fld, sub = ("samples", "N") if name == "N" else ("probes", "F")
            SA, SB = merged(A, fld, ka), merged(B, fld, kb)
            common = sorted(set(SA) & set(SB))
            paired = _ratio_se([SA[i][sub] for i in common], [SB[i][sub] for i in common]) + (len(common),)
        r, s = unpaired(x, sx, y, sy)
        out[name] = {"a": x, "a_se": sx, "b": y, "b_se": sy, "ratio": r, "ratio_se_unpaired": s,
                     "paired_by_index": paired}
        print(f"  {name:3s} A {x:.4e} ± {sx:.1e}  B {y:.4e} ± {sy:.1e}  ratio {r:.4f} ± {s:.4f} (unpaired)"
              + (f"  paired-by-index {paired[0]:.4f} ± {paired[1]:.4f} (n={paired[2]})" if paired else ""))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--ckpt", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--shares", default="", help="comma-separated moment-share dirs (polonlike, lin's Cr)")
    r.add_argument("--rules", default="cand,l1,polonlike,I,qinv")
    r.add_argument("--kinds", default="linR", help="step forms: linR (default), lin, polar")
    r.add_argument("--rank", type=int, default=0)
    r.add_argument("--nrank", type=int, default=1)
    r.add_argument("--n_samples", type=int, default=32)
    r.add_argument("--n_noise", type=int, default=48)
    r.add_argument("--n_probe", type=int, default=16)
    r.add_argument("--split_per_rank", type=int, default=4, help="samples per rank with the per-pair split of N")
    r.add_argument("--exact", action="store_true", help="also the exact <g(w+Δ)-g(w), Δ> (one gradient pass)")
    r.add_argument("--max_samples", type=int, default=0, help="timing: only this many of this rank's samples")
    r.add_argument("--within_per_rank", type=int, default=0, help="samples per rank with N_in (0 = all)")
    r.add_argument("--gn_bf16", action="store_true", help="GN central difference under bf16 autocast (kp_test)")
    r.add_argument("--comm_dir", default="", help="shared dir for the cross-shard noise-pass reduce (nrank > 1)")
    r.add_argument("--n_batches", type=int, default=10)
    r.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    r.add_argument("--data_dir", default="/mnt/home/nghosh/lora/data/openmath_instruct_2_2m_packed_seq2048_llama32")
    r.add_argument("--prep", default="", help="cache from `prep` (polon-like factors, lin's Cr) for this ckpt")
    pp = sub.add_parser("prep")
    pp.add_argument("--ckpt", required=True)
    pp.add_argument("--shares", required=True)
    pp.add_argument("--out", required=True)
    an = sub.add_parser("analyze")
    an.add_argument("dirs", nargs="+")
    ow = sub.add_parser("own", help="rule_a at state dir_a over rule_b at state dir_b (unpaired SE)")
    ow.add_argument("dir_a")
    ow.add_argument("rule_a")
    ow.add_argument("dir_b")
    ow.add_argument("rule_b")
    ow.add_argument("--kind", default="linR")
    ow.add_argument("--out", default="")
    a = ap.parse_args()
    {"run": run, "prep": prep, "analyze": analyze, "own": own}[a.cmd](a)


if __name__ == "__main__":
    main()
