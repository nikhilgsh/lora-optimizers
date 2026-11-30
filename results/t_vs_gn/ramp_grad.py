"""Gradient change along the window (candidate lr 0.12, step 250): gradients at the first and last saved iterates
w_1 (step 251) and w_40 (step 290), on the SAME 50 batches as the w̄ share bar250_s1 (paired, seed 1). 38 sides.
  G   = mean gradient at w̄ (bar250_s1 only, the paired set),  g1, g40 at w_1, w_40
  u_1 = <G, g1>/||G||²,  u_40 = <G, g40>/||G||²       the G-component of the gradient at the window's ends
  ρ   = ||g40 - g1|| / ||G||                           how much the gradient changes over the window vs its mean
  mid = cos(G, (g1 + g40)/2)                            linear-in-t consistency
  d_t = -<g(w_t), Δw_t>, g(w_t) = g1 + (t/39)(g40 - g1)  descent at the step's own point (linear interpolation)
usage: python ramp_grad.py"""
import os, torch
from safetensors import safe_open
F = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12/"; dev = "cuda"
itd = F + "iter250"; files = sorted(os.listdir(itd), key=lambda f: int(f.split("step")[1].split(".")[0]))
hs = [safe_open(os.path.join(itd, f), "pt", device="cpu") for f in files]
def grad(d, stem):
    p = torch.load(os.path.join(F, d, stem + ".pt"), weights_only=False, map_location=dev)
    r = p["zsum_emp"].shape[0]
    return p["name"], p["side"], p["zsum_emp"].double() * r ** 0.5 / sum(p["n_half"])
R = torch.zeros(39, dtype=torch.float64, device=dev); D = torch.zeros_like(R)
acc = dict(GG=0., Gg1=0., Gg40=0., dd=0., Gm=0., mm=0.)
for stem in sorted(s[:-3] for s in os.listdir(F + "bar250_s1") if s.startswith("L")):
    name, s, G = grad("bar250_s1", stem); _, _, g1 = grad("at251_s1", stem); _, _, g40 = grad("at290_s1", stem)
    W = torch.stack([h.get_tensor(f"_orig_mod.base_model.model.{name}[default].{s}").to(dev).double() for h in hs])
    if s == "B": W = W.transpose(1, 2)
    dW = W[1:] - W[:-1]
    t = torch.arange(39, dtype=torch.float64, device=dev).add(0.5).div(39).view(-1, 1, 1)
    gt = g1 + t * (g40 - g1)
    R += -(dW * G).sum((1, 2)); D += -(dW * gt).sum((1, 2))
    acc["GG"] += G.square().sum().item(); acc["Gg1"] += (G * g1).sum().item(); acc["Gg40"] += (G * g40).sum().item()
    acc["dd"] += (g40 - g1).square().sum().item(); m = 0.5 * (g1 + g40)
    acc["Gm"] += (G * m).sum().item(); acc["mm"] += m.square().sum().item()
print(f"u_1 {acc['Gg1']/acc['GG']:+.2f}  u_40 {acc['Gg40']/acc['GG']:+.2f}  rho {(acc['dd']/acc['GG'])**0.5:.2f}"
      f"  mid cos {acc['Gm']/(acc['GG']*acc['mm'])**0.5:.3f}")
tt = torch.arange(39, dtype=torch.float64, device=dev); tt = tt - tt.mean()
sl = lambda x: ((x * tt).sum() / tt.square().sum()).item()
print(f"slope R {sl(R):.2e}  slope d {sl(D):.2e}  mean R {R.mean().item():.2e}  mean d {D.mean().item():.2e}")
print("d_t x1e6:", " ".join(f"{x*1e6:.0f}" for x in D.tolist()))
