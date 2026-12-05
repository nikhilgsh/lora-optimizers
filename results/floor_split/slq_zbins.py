"""Whole-network final-step noise loss L_noise = (c₁/S²)/(8 N_tok) Σ_nodes D·w·z²φ(z) (m_spectrum/README.md) split by
node z, for polon, polon_d8 and I, k = 64 cross-fit SLQ, seeds 1000-1004, paired by seed. Also the trace share and
the node count share per bin.
# SPLIT: n/a, reads cross-fit nodes (Q from set A, nodes from set B); selects nothing
"""
import json, sys
import numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")      # bootstrap: NM's phi, not a package
import nm  # noqa: E402
M = "/mnt/home/nghosh/lora/results/m_spectrum"
edges = [0, 1, 30, np.inf]
def load(metric, seed):
    f = f"{M}/k64_{metric}_s{seed}.json" if not (metric == "polon" and seed in (1000, 1001)) else None
    if f is None:
        d = json.load(open(f"{M}/k64_polon.json"))
        p = [q for q in d["probes"] if q["seed"] == seed]
        if not p: return None, None
        return d, p[0]
    d = json.load(open(f)); return d, d["probes"][0]
res = {}
for m in ("polon", "polon_d8", "I"):
    for s in range(1000, 1005):
        d, p = load(m, s)
        if p is None: continue
        z = np.array(p["eig_TB"]) * d["zfac"]; w = np.array(p["w_TB"]); D = d["D"]
        pref = d["c1_over_S2"] / (8 * d["ntok_step"])
        L = pref * D * w * z ** 2 * nm.phi(np.clip(z, 1e-12, None))
        b = np.digitize(z, edges) - 1
        res[(m, s)] = [float(L[b == i].sum()) for i in range(3)] + [float((D * w * z)[b == i].sum() / (D * w * z).sum()) for i in range(3)] + [float((w)[b == i].sum()) for i in range(3)]
seeds = sorted({s for (m, s) in res if all((mm, s) in res for mm in ("polon", "polon_d8", "I"))})
print(f"paired seeds {seeds}")
for m in ("polon", "polon_d8", "I"):
    a = np.array([res[(m, s)] for s in seeds])
    print(f"{m:9s} L by z-bin [<1, 1-30, >30]: " + " ".join(f"{x:.3e}" for x in a[:, :3].mean(0)) +
          f" | total {a[:, :3].sum(1).mean():.3e} | trace share " + " ".join(f"{x:.2f}" for x in a[:, 3:6].mean(0)) +
          " | count share " + " ".join(f"{x:.3f}" for x in a[:, 6:9].mean(0)))
for m in ("polon_d8", "I"):
    dl = np.array([[res[(m, s)][i] - res[("polon", s)][i] for i in range(3)] for s in seeds])
    print(f"Δ({m} − polon) by z-bin: " + " ".join(f"{x:+.3e}±{e:.1e}" for x, e in zip(dl.mean(0), dl.std(0, ddof=1) / np.sqrt(len(seeds)))))
