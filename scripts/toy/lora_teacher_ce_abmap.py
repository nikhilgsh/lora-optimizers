"""Spectrum-knob map of the CE LoRA toy (scripts/toy/lora_teacher_ce.py): a x beta grid, dimuon / polora / nys at
B16 and B128, half-decade lr grid tuned per (opt, B) until the optimum is interior, 2 seeds, N = 64000; nys and polora
also at N = 128000 (loss-vs-budget slope). All other knobs = cal_a1 (base_scale 1, delta_scale 0.3, tau_max 2, zipf 1,
k 16, oversample 16, T_ref = N/16 so the Nystrom refresh period is refresh_frac x the batch-16 T at both batches).

Per (a, beta, B) a chain of phases runs, each phase a batch of one-thread processes on a shared slot pool:
  1. seed 0 at the 3 grid points around the cal_a1 optimum; extend one half-decade while the seed-0 argmin is at an edge;
  2. seed 1 at the seed-0 argmin and its two neighbours; extend (both seeds) while the 2-seed argmin is at an edge;
  3. nys and polora each at the other's tuned lr with both seeds (equal-lr gap at both tuned lrs);
  4. nys, polora at N = 128000: seeds 0,1 at the N = 64000 optimum and its neighbours, extended until interior.
A diverged run (final None) or a crashed process counts as +inf; crashes are logged in abmap_crashes.jsonl with the
last line of the traceback. Restartable: finished cells are read back from the runs / crash files and not re-run.

    python scripts/toy/lora_teacher_ce_abmap.py --gpus 0,1 --slots 16
"""
import argparse
import json
import math
import os
import subprocess
import time

G = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]          # half-decade lr grid
START = {("dimuon", 16): 0.03, ("dimuon", 128): 0.1, ("polora", 16): 0.3, ("polora", 128): 1.0,
         ("nys", 16): 0.3, ("nys", 128): 1.0}                         # cal_a1 optima snapped to G
COST = {("dimuon", 16): 40, ("dimuon", 128): 10, ("polora", 16): 140, ("polora", 128): 50,
        ("nys", 16): 220, ("nys", 128): 45}                           # s per cell at N=64000 (cal_a1/horizon logs)
OPTS = ("dimuon", "polora", "nys")
N0, N1 = 64000, 128000
INF = float("inf")
BN = -1                                                               # seed marker of a noise-scale probe cell
BN_FRAC = 0.25


class Store:
    def __init__(self, out, crash):
        self.out, self.crash, self.res = out, crash, {}
        for path, is_crash in ((out, False), (crash, True)):
            if os.path.exists(path):
                for line in open(path):
                    d = json.loads(line)
                    kn = d["knobs"]
                    seed = BN if "bnoise" in d or d.get("bn") else d["seed"]
                    val = d["bnoise"]["B_over_Bnoise"] if "bnoise" in d else d.get("final")
                    self.res[(kn.get("m", 1), kn["a"], kn["beta"], kn["N"], d["opt"], d["B"], d["lr"], seed)] = \
                        None if is_crash else val

    def val(self, key):
        v = self.res.get(key, "missing")
        return INF if v is None else v


def chain(st, m, a, beta, B, seeds=(0, 1)):
    """Generator of cell batches for one (m, a, beta, B); keys (m, a, beta, N, opt, B, lr, seed)."""
    K = lambda N, o, lr, s: (m, a, beta, N, o, B, lr, s)
    done = lambda k: k in st.res

    def mean(N, o, lr, seeds):
        v = [st.val(K(N, o, lr, s)) for s in seeds]
        return INF if INF in v else sum(v) / len(v)

    def tune(N, o, seeds):
        """(argmin lr, extension lr or None) over the lrs with all `seeds` done; +inf for diverged/crashed."""
        lrs = sorted(lr for lr in G if all(done(K(N, o, lr, s)) for s in seeds))
        if not lrs:
            return None, None
        m = {lr: mean(N, o, lr, seeds) for lr in lrs}
        if all(v == INF for v in m.values()):            # nothing finite: try one lower lr, else give up
            lo = G.index(lrs[0])
            return None, (G[lo - 1] if lo > 0 and len(lrs) < 4 else None)
        best = min(lrs, key=lambda l: m[l])
        i = G.index(best)
        if best == lrs[0] and i > 0:
            return best, G[i - 1]
        if best == lrs[-1] and i < len(G) - 1:
            return best, G[i + 1]
        return best, None

    def around(lr):
        i = G.index(lr)
        return [G[j] for j in (i - 1, i, i + 1) if 0 <= j < len(G)]

    def extend_until_interior(N, opts, seeds):
        while True:
            batch = []
            for o in opts:
                _, ext = tune(N, o, seeds)
                if ext is not None:
                    batch += [K(N, o, ext, s) for s in seeds]
            batch = [k for k in batch if not done(k)]
            if not batch:
                return
            yield batch

    yield [k for o in OPTS for lr in around(START[(o, B)]) for k in [K(N0, o, lr, 0)] if not done(k)]
    yield from extend_until_interior(N0, OPTS, (0,))
    best0 = {o: tune(N0, o, (0,))[0] for o in OPTS}
    yield [k for o in OPTS if best0[o] for lr in around(best0[o]) for s in seeds for k in [K(N0, o, lr, s)]
           if not done(k)]
    yield from extend_until_interior(N0, OPTS, seeds)
    best = {o: tune(N0, o, seeds)[0] for o in OPTS}
    pair = {best[o] for o in ("nys", "polora") if best[o]}
    yield [k for o in ("nys", "polora") for lr in pair for s in seeds for k in [K(N0, o, lr, s)] if not done(k)]
    # O6: noise-scale probe (seed 0 trajectory to f = BN_FRAC, then stop) at nys's and polora's tuned lr
    yield [k for o in ("nys", "polora") if best[o] for k in [K(N0, o, best[o], BN)] if not done(k)]
    yield [k for o in ("nys", "polora") if best[o] for lr in around(best[o]) for s in seeds
           for k in [K(N1, o, lr, s)] if not done(k)]
    yield from extend_until_interior(N1, ("nys", "polora"), seeds)


def spread_chain(st, m, a, beta, cells, seeds):
    """Seed-spread measurement: each (opt, B, lr) in `cells` at every seed in `seeds`, one batch."""
    yield [k for o, B, lr in cells for s in seeds for k in [(m, a, beta, N0, o, B, lr, s)] if k not in st.res]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--slots", type=int, default=16, help="concurrent processes per GPU")
    ap.add_argument("--grid", default="32:0.5,1,1.5,2:0.05,0.15,0.5,1.0",
                    help="m:as:betas[;m:as:betas...] (m = labelled examples per sequence)")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--spread", default="", help="m:a:beta:seeds:opt/B/lr+opt/B/lr... seed-spread cells, run first")
    ap.add_argument("--script", default="/mnt/ceph/users/nghosh/loratoy_abmap_scripts/lora_teacher_ce_abmap_cell.py")
    ap.add_argument("--probe_script", default="/mnt/ceph/users/nghosh/loratoy_abmap_scripts/lora_teacher_ce.py")
    ap.add_argument("--res", default="results/lora_teacher_ce")
    ap.add_argument("--tag", default="", help="suffix of the runs / crash files (one writer per file)")
    args = ap.parse_args()
    out, crash = f"{args.res}/abmap_runs{args.tag}.jsonl", f"{args.res}/abmap_crashes{args.tag}.jsonl"
    initf, logd = f"{args.res}/abmap_init.jsonl", f"{args.res}/abmap_logs"
    os.makedirs(logd, exist_ok=True)
    st = Store(out, crash)
    seeds = tuple(int(x) for x in args.seeds.split(","))
    cfgs = [(int(m), float(a), float(b)) for spec in args.grid.split(";") for m, A, Bt in [spec.split(":")]
            for a in A.split(",") for b in Bt.split(",")]
    common = ["--base_scale", "1", "--delta_scale", "0.3"]

    have = set()
    if os.path.exists(initf):
        have = {(d["a"], d["beta"]) for d in map(json.loads, open(initf))}
    for a, b in sorted({(a, b) for _, a, b in cfgs} - have):   # O5 initial KL (ΔW = 0: independent of opt and m)
        r = subprocess.run(["python", args.probe_script, "--out", "/dev/null", "--probe", "--a", str(a), "--beta",
                            str(b)] + common, capture_output=True, text=True, check=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus.split(",")[0]))
        d = json.loads(r.stdout.strip().splitlines()[-1])
        d.update(a=a, beta=b)
        with open(initf, "a") as fh:
            fh.write(json.dumps(d) + "\n")

    chains = {}
    if args.spread:
        m, a, b, ss, cl = args.spread.split(":")
        cells = [(o, int(B), float(lr)) for o, B, lr in (c.split("/") for c in cl.split("+"))]
        chains[("spread",)] = spread_chain(st, int(m), float(a), float(b), cells,
                                           tuple(int(x) for x in ss.split(",")))
    chains.update({(m, a, b, B): chain(st, m, a, b, B, seeds) for m, a, b in cfgs for B in (16, 128)})
    waiting = {}                                     # chain id -> set of keys outstanding
    pending = []                                     # (priority, key, chain id)

    def cost(k):
        m, N, o, B, s = k[0], k[3], k[4], k[5], k[7]
        c = COST[(o, B)] * N / N0 * (2 if m > 1 else 1)          # m = 32 cells ~2x m = 1 per step (calib_m32 sec)
        return c * BN_FRAC if s == BN else c

    def advance(cid):
        for batch in chains[cid]:
            if batch:
                waiting[cid] = set(batch)
                pending.extend(((1e9 if cid == ("spread",) else 0) + cost(k), k, cid) for k in batch)
                return
        waiting.pop(cid, None)
        print(f"[{time.strftime('%H:%M:%S')}] chain done {cid}", flush=True)

    for cid in list(chains):
        advance(cid)
    slots = [g for g in args.gpus.split(",") for _ in range(args.slots)]
    running = {}                                     # Popen -> (key, gpu, logpath)
    while pending or running:
        pending.sort(key=lambda t: -t[0])
        while pending and slots:
            _, k, cid = pending.pop(0)
            if k in st.res:                          # filled meanwhile (e.g. by the spread chain)
                for c, w in list(waiting.items()):
                    if k in w:
                        w.discard(k)
                        if not w:
                            advance(c)
                continue
            if any(v[0] == k for v in running.values()):
                continue                             # already running for another chain; its finish frees both
            m, a, b, N, o, B, lr, s = k
            gpu = slots.pop()
            tag = "bn" if s == BN else f"s{s}"
            log = f"{logd}/m{m}_a{a:g}_b{b:g}_N{N}_{o}_B{B}_lr{lr:g}_{tag}.log"
            cmd = ["python", args.script, "--out", out, "--opt", o, "--B", str(B), "--m", str(m), "--lr", repr(lr),
                   "--seed", str(max(s, 0)), "--N", str(N), "--a", str(a), "--beta", str(b)] + common
            if s == BN:
                cmd += ["--bn_frac", str(BN_FRAC)]
            p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT,
                                 env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
            running[p] = (k, gpu, log)
        time.sleep(2)
        for p in [p for p in running if p.poll() is not None]:
            k, gpu, log = running.pop(p)
            slots.append(gpu)
            lines = [l for l in open(log).read().splitlines() if l.strip()]
            m, a, b, N, o, B, lr, s = k
            if p.returncode == 0:
                d = [json.loads(l) for l in open(out) if f'"lr": {json.dumps(lr)}' in l]
                d = [r for r in d if r["opt"] == o and r["B"] == B and r["knobs"]["N"] == N
                     and r["knobs"].get("m", 1) == m and r["knobs"]["a"] == a and r["knobs"]["beta"] == b
                     and ("bnoise" in r) == (s == BN) and (s == BN or r["seed"] == s)]
                st.res[k] = (d[-1]["bnoise"]["B_over_Bnoise"] if s == BN else d[-1]["final"]) if d else None
            else:
                st.res[k] = None
                with open(crash, "a") as fh:
                    fh.write(json.dumps(dict(opt=o, B=B, lr=lr, seed=s, bn=s == BN, rc=p.returncode, final=None,
                                             error=lines[-1] if lines else "", log=log,
                                             knobs=dict(m=m, a=a, beta=b, N=N))) + "\n")
            print(f"[{time.strftime('%H:%M:%S')}] {k} -> {st.res[k]} (rc {p.returncode}); running {len(running)} "
                  f"pending {len(pending)}", flush=True)
            for c, w in list(waiting.items()):
                if k in w:
                    w.discard(k)
                    if not w:
                        advance(c)
    print("ABMAP_DONE", flush=True)


if __name__ == "__main__":
    main()
