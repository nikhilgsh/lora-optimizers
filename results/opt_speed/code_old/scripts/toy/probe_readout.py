"""Readout of shared_sstar_probe.py records (one jsonl, several runs per rank: eta*, swap arm, 0.5x / 2x eta*).

Per rank, at probe step T:
  ladder over lr (no swap): S, noise fraction f = N^2/mean||U||^2, N/signal, kappa_u, t*, a/S, b/S^2, c, l1 ratio
  ansatz (from the eta* run + its swap arm):
     beta = (L_ref(T) - L_swap(T)) / log(S1_swap / S1_ref)    progress per unit log S (S1 = mean S over steps <= swap_at)
     q    = F_ema / S^2                                       floor per unit S^2 at eta*
     S*_pred = sqrt(beta / (2 q))                             compare with the grid S̄* (passed as rank:S* pairs)
Usage: python scripts/toy/probe_readout.py results/toy/probe_wide_adam.jsonl 3000 4:0.0033,16:0.0042,64:0.0029
"""
import json
import math
import sys
from collections import defaultdict


def main():
    path, T = sys.argv[1], int(sys.argv[2])
    sgrid = {int(k): float(v) for k, v in (x.split(":") for x in sys.argv[3].split(","))} if len(sys.argv) > 3 else {}
    recs = [json.loads(l) for l in open(path) if l.startswith("{")]
    by = defaultdict(list)
    for d in recs:
        if d["step"] == T:
            by[d["rank"]].append(d)
    for r in sorted(by):
        rows = by[r]
        plain = sorted([d for d in rows if not d.get("swap_at")], key=lambda d: d["lr"])
        swap = [d for d in rows if d.get("swap_at")]
        print(f"== r{r}  T={T}")
        for d in plain:
            print(f"  lr {d['lr']:.3g}: S {d['S']:.4g} g=S/lr {d['g_S_over_lr']:.3g} f {d['noise_frac']:.3f} "
                  f"N/sig {d['N_over_signal']:.2f} kappa {d['kappa_u']:.3g} t* {d['t_star']:.2f} a/S {d['a_over_S']:.3g} "
                  f"b/S2 {d['b_over_S2']:.3g} F {d['F_ema']:.4g} c {d['c']:.3g} l1 {d['l1_ratio']:.3f} L {d['loss']:.4f}")
        if swap and len(plain) >= 3:
            ref = plain[1]                                   # eta* is the middle of the 0.5x / 1x / 2x ladder
            sw = swap[0]
            beta = (ref["loss"] - sw["loss"]) / math.log(sw["S_phase1"] / ref["S_phase1"])
            q = ref["F_ema"] / ref["S"] ** 2
            spred = math.sqrt(beta / (2 * q)) if beta > 0 and q > 0 else float("nan")
            print(f"  ansatz: beta {beta:.4g}  q {q:.4g}  S*_pred {spred:.4g}  S*_grid {sgrid.get(r, float('nan')):.4g}  "
                  f"(S at eta* {ref['S']:.4g}; lead {ref['loss'] - sw['loss']:+.4g}, S1 ratio {sw['S_phase1'] / ref['S_phase1']:.2f})")


if __name__ == "__main__":
    main()
