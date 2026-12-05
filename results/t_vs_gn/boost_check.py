"""Are the most-boosted directions of each rule's applied d-side metric over-boosted on held-out data?
Per side and rule (own run, own checkpoint; Y = the applied metric from results/common/states.py, Σ_model = Y⁻¹):
  eigh(Σ_model) = V diag(μ) Vᵀ, ascending μ: v_1 is the direction Y boosts most (gain 1/μ_1);
  t_i   = v_iᵀ T_ho v_i, T_ho = true-target second moment at w̄ of the same run on batches the tracker never saw;
  ρ_i   = (t_i / μ_i) / median_all_i(t / μ): held-out variance over model variance, relative to its typical value
          (removes the metric's arbitrary scale). ρ_i > 1: the model under-states the variance, so Y over-boosts v_i.
  floor: the same ρ from the h0 half against the h1 half, |log ρ_h0 − log ρ_h1| on the same directions.
Reported: median log ρ over the 10 and 100 most-boosted directions, and the max over the 10; their floors; the gain
spread log(μ_median / μ_1) (how much more the top direction is boosted than a typical one).
usage: python boost_check.py <rule> <ckpt dir> <share dir1,dir2> <out json>"""
import json
import os
import sys

import torch

sys.path.insert(0, "/mnt/home/nghosh/lora/results/common")      # shared results helper dir, not a package
from states import Checkpoint, Yinv_of, pair_index, side  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
rule, ckp, shares, outp = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
ck = Checkpoint(ckp)
stems = sorted(s[:-3] for s in os.listdir(shares[0]) if s.startswith("L"))
assert len(stems) >= 1, len(stems)
res = []
for stem in stems:
    P = [torch.load(os.path.join(dd, stem + ".pt"), weights_only=False, map_location=dev) for dd in shares]
    name, s = P[0]["name"], P[0]["side"]
    Th = [sum(p[f"emp_h{j}"].double() * p["n_half"][j] for p in P) / sum(p["n_half"][j] for p in P) for j in (0, 1)]
    T = (Th[0] + Th[1]) / 2
    f = side(ck, pair_index(name), s, rule, dev=dev)
    Sig = Yinv_of(f)
    Sig = (Sig + Sig.T) / 2
    mu, V = torch.linalg.eigh(Sig)

    def logrho(Tx):
        t = torch.einsum("di,de,ei->i", V, Tx, V)
        q = t / mu
        return torch.log(q / q.median())

    lr, l0, l1 = logrho(T), logrho(Th[0]), logrho(Th[1])
    fl = (l0 - l1).abs()
    r = {"name": name, "side": s, "d": V.shape[0], "gain_spread": torch.log(mu.median() / mu[0]).item(),
         "logrho_top10_med": lr[:10].median().item(), "logrho_top10_max": lr[:10].max().item(),
         "logrho_top100_med": lr[:100].median().item(), "floor_top10_med": fl[:10].median().item(),
         "floor_top100_med": fl[:100].median().item()}
    res.append(r)
    print(f"== {rule} {stem} gain spread {r['gain_spread']:.2f} logρ top10 {r['logrho_top10_med']:+.2f} "
          f"(max {r['logrho_top10_max']:+.2f}, floor {r['floor_top10_med']:.2f}) top100 {r['logrho_top100_med']:+.2f}",
          flush=True)
json.dump(res, open(outp, "w"), indent=1)
print("BOOST_CHECK_OK", rule, len(res))
