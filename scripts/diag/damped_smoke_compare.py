"""Train-loss traces of the damped-inverse smoke against polon at HEAD and the A0-vs-A1 band.

Reads `train_step` events (train_loss = mean over the last train_loss_every steps) from each run's .out, prints the
per-step losses and differences at the shared steps, the band B = max |A0 - A1| over the comparison steps
(results/polon_ablate/run{0,1}.out: polon's floor δ 1e-4 vs 1e-8, the one measured damping lever), and a verdict
per arm: the max |arm - polon| before the first damped refresh (identical code path there, so this is the GPU run's
run-to-run nondeterminism, set beside polon@HEAD vs A0 at the same steps) and after it, against B.

usage: python scripts/diag/damped_smoke_compare.py --ref polon.out --arm raw=raw.out --arm whitened=wht.out
       [--a0 results/polon_ablate/run0.out --a1 results/polon_ablate/run1.out] [--first_damped 200] [--last 260]
"""
import argparse
import json


def trace(path):
    out = {}
    with open(path) as f:
        for line in f:
            if '"train_step"' not in line and '"event": "eval"' not in line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("event") == "train_step" and "train_loss" in ev:
                out[int(ev["step"])] = float(ev["train_loss"])
    return out


def evals(path):
    out = {}
    with open(path) as f:
        for line in f:
            if '"event": "eval"' in line:
                ev = json.loads(line)
                out[int(ev["step"])] = float(ev["eval_loss"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--a0", default="results/polon_ablate/run0.out")
    ap.add_argument("--a1", default="results/polon_ablate/run1.out")
    ap.add_argument("--first_damped", type=int, default=200, help="last step before damping can act")
    ap.add_argument("--last", type=int, default=260)
    a = ap.parse_args()
    a0, a1, ref = trace(a.a0), trace(a.a1), trace(a.ref)
    post = [t for t in sorted(ref) if a.first_damped < t <= a.last and t in a0 and t in a1]
    band = max(abs(a0[t] - a1[t]) for t in post)
    print(f"A0-A1 band over steps {post[0]}..{post[-1]}: B = max|A0-A1| = {band:.3e}")
    pre = [t for t in sorted(ref) if t <= a.first_damped and t in a0]
    noise = max(abs(ref[t] - a0[t]) for t in pre)
    print(f"polon@HEAD vs A0 (steps <= {a.first_damped}, same code path up to commit drift): max |diff| = "
          f"{noise:.3e}, bitwise {all(ref[t] == a0[t] for t in pre)}")
    print(f"polon@HEAD vs A0 over steps {post[0]}..{post[-1]} (both undamped: the nondeterminism envelope there): "
          f"max |diff| = {max(abs(ref[t] - a0[t]) for t in post):.3e}")
    for spec in a.arm:
        name, path = spec.split("=", 1)
        tr = trace(path)
        pre_eq = all(tr.get(t) == ref[t] for t in ref if t <= a.first_damped)
        pre_mx = max(abs(tr[t] - ref[t]) for t in ref if t <= a.first_damped and t in tr)
        d = {t: tr[t] - ref[t] for t in post if t in tr}
        mx = max(abs(v) for v in d.values()) if d else float("nan")
        print(f"\n[{name}] through step {a.first_damped}: bitwise polon@HEAD {pre_eq}, max |arm - polon| = "
              f"{pre_mx:.3e} (polon@HEAD vs A0 {noise:.3e})")
        for t in post:
            if t in tr:
                print(f"  step {t}: arm {tr[t]:.5f} polon {ref[t]:.5f} diff {d[t]:+.3e}   A0-A1 {a0[t] - a1[t]:+.3e}")
        ok = bool(d) and mx == mx and mx <= 10 * band and len(d) == len(post) and pre_mx <= max(2 * noise, 1e-12)
        print(f"[{name}] max |arm - polon| after step {a.first_damped} = {mx:.3e} = {mx / band:.2f} B; "
              f"VERDICT {'PASS' if ok else 'FAIL'} (pre-refresh gap <= 2x polon-vs-A0 nondeterminism, all {len(post)} "
              f"points present, max <= 10 B; theta0_proposal.md check 6)")
        ev, evr = evals(path), evals(a.ref)
        for t in sorted(set(ev) & set(evr)):
            print(f"  eval step {t}: arm {ev[t]:.5f} polon {evr[t]:.5f} diff {ev[t] - evr[t]:+.3e}")


if __name__ == "__main__":
    main()
