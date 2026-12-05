"""π (Scorer.progress_raw with c̄) vs its target Σ c̄ ⟨ḡ, W ḡ⟩ at the TRUE mean ḡ, on synthetic factor gradients
g_b = ḡ + ζ_b with known ḡ (no network needed: progress only reads net.fac / names). Repeated over seeds:
mean(π_split - π_true) / sd is the bias in units of its own spread; the naive plug-in ⟨ḡ_all, W ḡ_all⟩ is shown as the
biased contrast. Also reports sd(π)/π, the spread the scorer does not report. CPU, fp64."""
import sys
import torch
sys.path.insert(0, "/mnt/home/nghosh/lora/.claude/worktrees/agent-a9ff541596e3e2169")  # review-only import
from lora_playground.metric_score import Metric, Scorer

torch.set_default_dtype(torch.float64)
r, din, dout, n = 4, 12, 10, 48


class Net:
    names = ["l0.q_proj"]
    g = torch.Generator().manual_seed(0)
    fac = {"l0.q_proj": (torch.randn(dout, r, generator=g) * 0.3, torch.randn(r, din, generator=g) * 0.3)}


net = Net()
g = torch.Generator().manual_seed(1)
gbar = (torch.randn(dout, r, generator=g) * 0.15, torch.randn(r, din, generator=g) * 0.15)
mets = {"I": {(0, "A"): Metric(Dinv=0.5 + torch.rand(din, generator=g)), (0, "B"): Metric(Dinv=0.5 + torch.rand(dout, generator=g))}}
res = []
for seed in range(400):
    gs = torch.Generator().manual_seed(100 + seed)
    noise = [(torch.randn(dout, r, generator=gs), torch.randn(r, din, generator=gs)) for _ in range(n)]
    sc = Scorer(net, mets, 1e-2, kinds=("linR",))
    for b, z in enumerate(noise):
        sc.accumulate(b, {"l0.q_proj": (gbar[0] + z[0], gbar[1] + z[1])})
    sc.finalize()
    cb = {}
    for b, z in enumerate(noise):
        _, cs = sc.step(sc.zeta({"l0.q_proj": (gbar[0] + z[0], gbar[1] + z[1])}), "I", "linR")
        for k, v in cs.items():
            cb[k] = cb.get(k, 0) + v / n
    pr = sc.progress_raw("I", "linR")
    pi = sum(cb[k] * pr[k] for k in pr)
    true_rows = {"A": gbar[1], "B": gbar[0].T}
    all_rows = sc.side_rows(sc.gbar, "l0.q_proj")
    pi_true = sum(cb[(0, s)] * (true_rows[s] * sc.linear_op("I", "linR", 0, s, true_rows[s])).sum().item() for s in "AB")
    pi_naive = sum(cb[(0, s)] * (all_rows[s] * sc.linear_op("I", "linR", 0, s, all_rows[s])).sum().item() for s in "AB")
    res.append((pi, pi_true, pi_naive))
t = torch.tensor(res)
d, dn = t[:, 0] - t[:, 1], t[:, 2] - t[:, 1]
print(f"split-half: mean(π-π_true) = {d.mean():.3e} ± {d.std() / len(d) ** .5:.1e}  (π_true mean {t[:, 1].mean():.3e})")
print(f"naive     : mean(π-π_true) = {dn.mean():.3e} ± {dn.std() / len(dn) ** .5:.1e}")
print(f"per-estimate spread sd(π - π_true)/π_true = {(d.std() / t[:, 1].mean()):.3f}  (not reported by summarize)")
