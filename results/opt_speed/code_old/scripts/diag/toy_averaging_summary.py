"""Tables for results/toy_short_horizon/averaging.json."""
import json
import sys

D = sys.argv[1] if len(sys.argv) > 1 else "results/toy_short_horizon"
d = json.load(open(f"{D}/averaging.json"))
R = {(r["T"], r["B"], r["p"], r["est"]): r for r in d["rows"]}
ests = ["last", "bema_phi400", "bema_phiLLM", "bema_phi10", "ema_h5", "ema_h20"]
cells = sorted({(r["T"], r["B"]) for r in d["rows"]}, key=lambda x: (x[1]*x[0], x[0]))
for key, lab in (("loss_at_last_lr", "lr tuned for the LAST iterate"), ("loss_own", "lr tuned for each estimator")):
    print(f"\n# loss p=0 / p=1/2 and R = L(1/2)/L(0); {lab}")
    print("T,B        " + "".join(f"{e:>26}" for e in ests))
    for T, B in cells:
        line = f"{T},{B:<6}"[:11].ljust(11)
        for e in ests:
            a, b = R.get((T, B, 0.0, e)), R.get((T, B, 0.5, e))
            if a is None or key not in a:
                line += f"{'(no update)':>26}"
                continue
            line += f"  {a[key]:.4f}/{b[key]:.4f} R={b[key]/a[key]:.3f}"
        print(line)
    print("phi (bema_phiLLM) per T:", {T: R[(T, B, 0.0, 'bema_phiLLM')]['phi'] for T, B in cells},
          " n_updates bema_phi400:", {T: R[(T, B, 0.0, 'bema_phi400')]['n_updates'] for T, B in cells})
print("\n# B=128 T=1024, lr tuned for last iterate: per-decile bias | fluct (decile 0 = flattest)")
for e in ests:
    for p in (0.0, 0.5):
        r = R.get((1024, 128, p, e))
        if r is None or "bias_at_last_lr" not in r:
            continue
        print(f"{e:<12} p={p:<4} bias " + " ".join(f"{x:+.4f}" for x in r["bias_at_last_lr"]) +
              f" (sum {sum(r['bias_at_last_lr']):.4f}) | fluct " + " ".join(f"{x:.4f}" for x in r["fluct_at_last_lr"]) +
              f" (sum {sum(r['fluct_at_last_lr']):.4f})")
    a, b = R.get((1024, 128, 0.0, e)), R.get((1024, 128, 0.5, e))
    if a and "fluct_at_last_lr" in a:
        print(f"{'':<12} flat deciles 0-3 fluct excess (p1/2 - p0): {sum(b['fluct_at_last_lr'][:4]) - sum(a['fluct_at_last_lr'][:4]):+.4f}")
