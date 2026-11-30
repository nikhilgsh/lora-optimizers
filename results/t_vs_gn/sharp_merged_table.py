"""Table of sharp_merged_{rule}_{point}_defl.json (sharp_merged.py --deflate): per point and set,
lam1 (Phi, cand, Phi/cand) with exact Ritz residuals; plain Hutchinson trace (Phi, cand, Phi/cand) with the paired
SE of the ratio (the same Rademacher probes for both rules; delta method SE(R) = std_p(q_phi,p - R q_cand,p) /
(sqrt(n) mean(q_cand))); deflated trace (exact part + residual Hutchinson, residual probes also shared by the two
rules, so its ratio is paired the same way on the residual samples); and per rule the variance ratio
(SE_defl / SE_plain)^2 and frob_resid / frob_plain."""
import json
import math
import os

import numpy as np

D = os.path.dirname(os.path.abspath(__file__))


def ratio(qp, qc, off_p=0.0, off_c=0.0):
    """(off_p + mean qp) / (off_c + mean qc) and its paired delta-method SE."""
    qp, qc = np.asarray(qp), np.asarray(qc)
    num, den = off_p + qp.mean(), off_c + qc.mean()
    R = num / den
    return R, (qp - R * qc).std(ddof=1) / (math.sqrt(len(qp)) * abs(den))


for point in ("w500", "w250", "raw2000"):
    try:
        r = {k: json.load(open(f"{D}/sharp_merged_{k}_{point}_defl.json")) for k in ("phi", "cand")}
    except FileNotFoundError:
        continue
    for s in ("A", "B"):
        if s not in r["phi"]["sets"] or s not in r["cand"]["sets"]:
            continue
        p, c = r["phi"]["sets"][s], r["cand"]["sets"][s]
        lp, lc = p["lanczos"], c["lanczos"]
        hp, hc = p["hutchinson"], c["hutchinson"]
        dp, dc = p["deflated"], c["deflated"]
        Rh, seh = ratio(hp["quad"], hc["quad"])
        Rd, sed = ratio(dp["samples"], dc["samples"], dp["exact"], dc["exact"])
        print(f"{point:8s} {s}: lam1 Phi {lp['lam1']:.4g} (res {lp['resid'][0]:.2g}) cand {lc['lam1']:.4g} "
              f"(res {lc['resid'][0]:.2g}) Phi/cand {lp['lam1'] / lc['lam1']:.3f} | plain tr Phi {hp['trace']:.4g}"
              f"±{hp['trace_se']:.2g} cand {hc['trace']:.4g}±{hc['trace_se']:.2g} Phi/cand {Rh:.3f}±{seh:.3f} | "
              f"defl tr Phi {dp['trace']:.4g}±{dp['se']:.2g} cand {dc['trace']:.4g}±{dc['se']:.2g} Phi/cand "
              f"{Rd:.3f}±{sed:.3f} | var ratio Phi {dp['var_ratio_vs_plain']:.3g} cand {dc['var_ratio_vs_plain']:.3g}"
              f" | frob_resid/plain Phi {dp['frob_resid'] / hp['frob_plain']:.3g} cand "
              f"{dc['frob_resid'] / hc['frob_plain']:.3g} | exact tr T_m Phi {dp['exact']:.4g} cand {dc['exact']:.4g}"
              f" | lam_min Phi {lp['lam_min']:.3g} cand {lc['lam_min']:.3g}")
