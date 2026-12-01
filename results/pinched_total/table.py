"""Coherent vs side-pinched whole-network injection against the measured T3/40 (floor_model.measured_injection, as
printed in results/gap_model/*.log). Cross-fit units (<tag>_xf_inj.json: noise documents 32..127, disjoint from the GN
contexts 0..31) are the result; in-sample units (<tag>_inj.json: documents 0..127) are shown as a column."""
import json
import os

O = os.path.dirname(os.path.abspath(__file__))
T3 = {("cand", 250): 6.45e-4, ("cand", 4500): 3.59e-5, ("cand", 7500): 3.73e-6,
      ("l1", 250): 7.46e-4, ("l1", 4500): 4.44e-5, ("l1", 7500): 4.62e-6}


def load(tag):
    f = os.path.join(O, f"{tag}_inj.json")
    return json.load(open(f)) if os.path.exists(f) else None


print("step arm | I_pin xf (SE) | I_coh xf (SE) | T3/40 | pin/T3 | coh/T3 | coh/pin | in-sample pin/T3, coh/T3 | "
      "check nu*trCov(coh) vs nu*trPCov")
ok = []
for st in (250, 4500, 7500):
    for arm in ("cand", "l1"):
        tag, t = f"{arm}_{st}", T3[(arm, st)]
        r, ri = load(tag + "_xf"), load(tag)
        ins = f"{ri['pin']['inj'] / t:.2f}, {ri['coh']['inj'] / t:.1f}" if ri else "-"
        if r is None:
            print(f"{st:5d} {arm:4s} | missing | in-sample {ins}"); ok.append(None); continue
        p, c = r["pin"]["inj"], r["coh"]["inj"]
        ok.append(0.5 <= p / t <= 2)
        print(f"{st:5d} {arm:4s} | {p:.2e} ({r['pin']['inj_se']:.1e}) | {c:.2e} ({r['coh']['inj_se']:.1e}) | {t:.2e} | "
              f"{p / t:6.2f} | {c / t:7.1f} | {c / p:6.1f} | {ins} | "
              f"{r['coh']['nu_trCov']:.4f} vs {r['nu'] * r['trPCov_meanmap']:.4f}")
r = load("l1_250_longpair_xf")
if r:
    print(f"extra: l1 step 250, long_pair l1-from-start state | pin {r['pin']['inj']:.2e} coh {r['coh']['inj']:.2e} | "
          f"pin/T3 {r['pin']['inj'] / T3[('l1', 250)]:.2f}")
print("verdict (cross-fit):", "incomplete" if None in ok else ("PASS" if all(ok) else
      f"FAIL ({sum(ok)}/6 within [0.5, 2])"))
