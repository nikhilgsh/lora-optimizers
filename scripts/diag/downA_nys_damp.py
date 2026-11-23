"""KL of the checkpoint down_A Nystrom metric as stored (nys) and damped the way every 'R' structured model is,
damp(nys, delta) (nys_d), against the score-half truth (L3/L11: dside_kl_fit blocks; L15: the q2 gathers' own truth).
Usage: python scripts/diag/downA_nys_damp.py 3,11,15  -> results/downA_structure/q2_nys_damp_<layers>.json"""
import json
import os
import sys

import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import ustat_T
from metric_vs_truth import used_dense
from head_tail import kl_best_scale
from structure_kl import damp, logdet
from mlp_wide_structure import truth_block
from downA_structure import load_blocks, pair_index, ACC
dev = torch.device("cuda")
G = "/mnt/ceph/users/nghosh/downA_structure"
ps = load_blocks(ACC)
out = {}
for L in [int(x) for x in sys.argv[1].split(",")]:
    gp = [torch.load(f"{G}/q2_gather_L{L}_f{f}.pt", weights_only=False, mmap=True) for f in "AB"]
    N = used_dense(*(x.to(dev).double() for x in gp[0]["extra"]["used_down_A"]))
    delta = gp[0]["meta"]["delta"]
    for fold in (0, 1):
        if L == 15:
            Tof = lambda p: damp(ustat_T(p["acc"]["H"].to(dev).double(), p["acc"]["S"].to(dev).double(), p["acc"]["M"],
                                         p["meta"]["accum"], p["meta"]["lora_r"]), delta)
            Ts = Tof(gp[1 - fold])
        else:
            Ts = damp(truth_block(ps[1 - fold], pair_index(ps[0]["meta"], L), "A", dev), delta)
        lds = logdet(Ts)
        out[f"{L}|{fold}"] = dict(nys=kl_best_scale(Ts, N, lds), nys_damp=kl_best_scale(Ts, damp(N, delta), lds))
        print(L, fold, out[f"{L}|{fold}"], flush=True)
json.dump(out, open("results/downA_structure/q2_nys_damp_" + sys.argv[1].replace(",", "_") + ".json", "w"), indent=1)
