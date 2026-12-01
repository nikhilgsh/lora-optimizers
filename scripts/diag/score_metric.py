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
import statistics
import time

import torch

from lora_playground.applied_metric import Checkpoint
from lora_playground.metric_score import (RULES, LoraLLMNet, Metric, Scorer, ScoreState, eta_linear, psd_pow, score_shard,
                                          summarize)


def run(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    log = lambda m: print(f"[rank {a.rank} {time.time() - t0:5.0f}s] {m}", flush=True)
    dev = torch.device("cuda")
    ck = Checkpoint(a.ckpt)
    eta = eta_linear(ck.step, a.max_steps)
    lr_eff = a.lr * eta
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
    net = LoraLLMNet(a.ckpt, model=a.model, data_dir=a.data_dir, n_batches=a.n_batches, n_noise=a.n_noise)
    log(f"model + data loaded; step {ck.step}, η {eta:.4f}, lr_eff {lr_eff:.5f}")
    sc = Scorer(net, metrics, lr_eff, kinds=kinds, Cr_isqrt=Cr_isqrt, rules=rules)
    samples = [b for b in range(a.n_samples) if b % a.nrank == a.rank][:a.max_samples or None]
    probes = [p for p in range(a.n_probe) if p % a.nrank == a.rank]
    split = samples[:a.split_per_rank]
    meta = {"ckpt": a.ckpt, "step": ck.step, "eta": eta, "lr": a.lr, "lr_eff": lr_eff, "rules": rules,
            "kinds": kinds, "rule_info": info, "args": vars(a), "rank": a.rank}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    def save(res):
        torch.save({**res, "meta": meta}, a.out + ".tmp")
        os.replace(a.out + ".tmp", a.out)
    res = score_shard(net, sc, net.noise_grad, a.n_noise, samples, probes=probes, split_samples=split,
                      exact=a.exact, log=log, save=save)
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


def analyze(a):
    table = {}
    for dd in a.dirs:
        shards = [torch.load(p, weights_only=False) for p in sorted(glob.glob(os.path.join(dd, "shard*.pt")))]
        meta = shards[0]["meta"]
        out = {"meta": {k: meta[k] for k in ("ckpt", "step", "eta", "lr_eff", "rule_info")}, "rows": {}}
        for subset_name, subset in (("all", None), ("b<16", set(range(16)))):
            rows = summarize(shards, ref="cand", sample_subset=subset)
            out["rows"][subset_name] = {f"{R}/{k}": v for (R, k), v in rows.items()}
        json.dump(out, open(os.path.join(dd, "summary.json"), "w"), indent=1, default=str)
        table[dd] = out
        print(f"=== {dd}  step {meta['step']}  η {meta['eta']:.4f}  ckpt {meta['ckpt']}")
        print(f"    rule info: {meta['rule_info']}")
        for key, r in out["rows"]["all"].items():
            msg = (f"{key:14s} n={r['n_samples']:2d} N {fmt(r['N'])} N/cand {r.get('N_ratio', (float('nan'),) * 2)[0]:.4f}"
                   f"±{r.get('N_ratio', (0, float('nan')))[1]:.4f} χ {r['chi'][0]:.3f}±{r['chi'][1]:.3f}")
            if "pi" in r:
                msg += f" π {r['pi']:.4e} π/cand {r.get('pi_ratio', float('nan')):.4f}"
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
        if "l1/linR" in r16:
            r = r16["l1/linR"]
            print(f"    b<16 (kp_test linR samples): N/cand {r['N_ratio'][0]:.4f}±{r['N_ratio'][1]:.4f}"
                  + (f" qa/cand {r['qa_ratio'][0]:.4f}±{r['qa_ratio'][1]:.4f}" if "qa_ratio" in r else "")
                  + f" π_cs/cand {r.get('pi_cs_ratio', float('nan')):.4f} π/cand {r.get('pi_ratio', float('nan')):.4f}")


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
    r.add_argument("--lr", type=float, default=0.12)
    r.add_argument("--max_steps", type=int, default=9000)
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
    a = ap.parse_args()
    {"run": run, "prep": prep, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
