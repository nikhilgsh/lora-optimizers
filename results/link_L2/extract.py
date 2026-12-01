"""Extract per-direction statistics of the raw side second moment T from the fx_*.pt states (CPU, ~1 min).
Per side: tau_j, n_j (per-B16-batch noise variance along u_j, summed over rows), s2_j (debiased mean-gradient power),
bulk entries, d, r, s_p, trace, and the run's own gain y_j along u_j (rule 'cand' for the cand arm, 'l1' for the l1 arm).
usage: python results/link_L2/extract.py  -> results/link_L2/cache.npz"""
import numpy as np
import torch

FX = "/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3/results/metric_score_full/fx_{}.pt"
STATES = ["s2000_cand", "s4500_cand", "s7500_cand", "s8500_cand", "s2000_l1", "s4500_l1", "s7500_l1", "s8500_l1"]
out = {}
for st in STATES:
    arm = st.split("_")[1]
    d = torch.load(FX.format(st), map_location="cpu", weights_only=False)
    raw, eta = d["side_stats"]["raw"], d["meta"]["eta"]
    cb = d["cbar_all"][(arm, "linR")]
    for key, s in raw.items():
        tag = f"{st}|{key[0]}|{key[1]}"
        out[tag + "|tau"] = s["tau"].double().numpy()
        out[tag + "|n"] = s["n"].double().numpy()
        out[tag + "|s2"] = s["s2"].double().numpy()
        out[tag + "|y"] = np.asarray(s["y"][arm], dtype=np.float64)
        out[tag + "|sc"] = np.array([float(s["n_bulk"]), float(s["s2_bulk"]), s["d"], s["trace"], s["s_p"], s["r"],
                                     s["n_samples"], eta, cb[key]])
    print(st, len(raw), "sides; eta", eta, "n_samples", s["n_samples"], "len tau", len(s["tau"]), "len y", len(s["y"][arm]),
          flush=True)
    names = d["names"]
np.savez_compressed("/mnt/home/nghosh/lora/results/link_L2/cache.npz", **out)
with open("/mnt/home/nghosh/lora/results/link_L2/names.txt", "w") as f:
    f.write("\n".join(names))
