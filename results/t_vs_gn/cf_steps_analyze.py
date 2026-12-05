"""Mean-step vs residual split of the 40 applied steps (cf_steps.py output), at w_400.
s_b(u) = Σ_(m,f) g_b·u (whole network); by linearity s(Δ̄) = mean_t s(Δ_t) with Δ̄ = (w_440 - w_400)/40, and
s(r_t) = s(Δ_t) - s(Δ̄) for r_t = Δ_t - Δ̄.  q(u) = mean_b s_fish,b(u)² / κ_b = uᵀHu;  c1(u) = -mean_b s_true,b(u) = -ḡ·u.
Reports mean_t q(Δ_t), q(Δ̄), mean_t q(r_t) (these satisfy mean q(Δ) = q(Δ̄) + mean q(r) exactly, as mean r = 0),
c1(Δ̄) = mean_t c1(Δ_t), and R = q / c1 for the mean step and for the individual steps; bootstrap over batches.
usage: python cf_steps_analyze.py <cf_steps.pt> <out json>"""
import json
import sys

import torch

d = torch.load(sys.argv[1], weights_only=False)
St, Sf, kap = d["S_true"].sum((2, 3)), d["S_fish"].sum((2, 3)), d["kappa"]      # nb x 40
nb, T = St.shape


def stats(idx):
    f, t, k = Sf[idx], St[idx], kap[idx][:, None]
    fbar = f.mean(1, keepdim=True)
    qD = (f.square() / k).mean(0)                     # per step
    qbar = (fbar.square() / k).mean().item()
    qr = ((f - fbar).square() / k).mean(0)
    c1 = -t.mean(0)                                   # per step
    c1bar = c1.mean().item()
    return {"mean_q_step": qD.mean().item(), "q_mean_step": qbar, "mean_q_resid": qr.mean().item(),
            "c1_mean_step": c1bar, "mean_c1_step": c1bar, "R_mean_step": qbar / c1bar,
            "R_steps_pooled": qD.mean().item() / c1bar, "R_steps_median": (qD / c1).median().item(),
            "frac_c1_steps_negative": (c1 < 0).float().mean().item(),
            "resid_share_of_q": qr.mean().item() / qD.mean().item()}


full = stats(torch.arange(nb))
g = torch.Generator().manual_seed(0)
bs = [stats(torch.randint(0, nb, (nb,), generator=g)) for _ in range(400)]
ci = {k: torch.quantile(torch.tensor([b[k] for b in bs]), torch.tensor([0.05, 0.95])).tolist() for k in full}
out = {"n_batches": nb, "n_steps": T, "full": full, "ci90": ci}
json.dump(out, open(sys.argv[2], "w"), indent=1)
for k, v in full.items():
    print(f"{k:24s} {v: .4e}   90% CI [{ci[k][0]: .3e}, {ci[k][1]: .3e}]")
