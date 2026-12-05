"""Single-share J (naive full-mean S², no split half; biased upward by noise): jfun.py's metrics on one share.
usage: python jfun_one.py <J_share dir> <ckpt> <out json>"""
import json, os, re, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: jfun.py's helpers
from jfun import NU, ORDER, metric, moments, psd_sqrt_inv, dev  # noqa: E402
from lora_playground.checkpoint import read_checkpoint  # noqa: E402
dd, ckpt, out = sys.argv[1:4]
ps_all = read_checkpoint(ckpt)["payload"]["pair_state"]
res = []
stems = sorted(s[:-3] for s in os.listdir(dd) if s.startswith("L"))
stems.sort(key=lambda t: ("down_proj" in t or "up_proj" in t, t))
for stem in stems:
    o = torch.load(os.path.join(dd, stem + ".pt"), weights_only=False, map_location=dev)
    r = o["zsum_emp"].shape[0]; nh = o["n_half"]
    p = {"n": sum(nh), "sG": o["zsum_emp"].double() * r ** 0.5, "sGG": o["rrsum_emp"].double() * r,
         "sGtG": (o["emp_h0"].double() * nh[0] + o["emp_h1"].double() * nh[1]) * r}
    G, Cr, Cd, n = moments([p], r); d = G.shape[1]
    L = int(re.search(r"layers\.(\d+)", o["name"]).group(1)); st = ps_all[7 * L + ORDER.index(o["name"].split(".")[-1])]
    row = {"side": stem}
    for kind in ("phi", "cand", "I", "qinv"):
        Y = metric(st, o["side"], kind, d)
        S2 = G @ Y @ G.T; tau = NU * (Y @ Cd).trace()
        A = psd_sqrt_inv(S2 + tau * Cr)
        row[kind] = (NU * (A @ S2).trace() / (tau * (A @ Cr).trace())).item()
    res.append(row); print(json.dumps(row), flush=True)
json.dump(res, open(out, "w"), indent=1)
