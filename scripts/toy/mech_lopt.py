"""Rank-r optimum of the toy's population loss (toy-only quantity): L_opt(r) = 1/2 sum_{i>r} s_i^2, s = singular values
of D* Sigma^1/2, rebuilt with the same RNG sequence as mse_lora_toy.run (device cuda). Also L(0) = 1/2 tr(D* Sigma D*^T).
Usage: python mech_lopt.py <run.json>  -> prints and writes <run>_lopt.json"""
import json, math, sys
import torch

j = json.load(open(sys.argv[1])); a = j["args"]; dev = "cuda"; d = a["d"]; out = {}
g = torch.Generator(device=dev).manual_seed(a["seed"]); rn = lambda *s: torch.randn(*s, generator=g, device=dev)
s = torch.arange(1, d + 1, device=dev, dtype=torch.float32) ** (-a["alpha"]); s = a["dnorm"] * s / s.norm()
assert not a.get("teacher_k") and not a.get("spike")
Q1, _ = torch.linalg.qr(rn(d, d)); Q2, _ = torch.linalg.qr(rn(d, d)); Dst = (Q1 * s) @ Q2.T
lam = torch.arange(1, d + 1, device=dev, dtype=torch.float32) ** (-a["xalpha"]); lam = lam / lam.mean()
Qx, _ = torch.linalg.qr(rn(d, d)); Sig = (Qx * lam) @ Qx.T
if a.get("uninformative_top"):
    P = Qx[:, :a["uninformative_top"]]; Dst = Dst - (Dst @ P) @ P.T
M = Dst.double() @ ((Qx.double() * lam.double().sqrt()) @ Qx.double().T)
sv2 = torch.linalg.svdvals(M) ** 2
L_init = 0.5 * sv2.sum().item()
for r in j["res"]:
    out[r] = 0.5 * sv2[int(r):].sum().item()
print("L(0) =", L_init, {r: round(v, 5) for r, v in out.items()})
json.dump({"L_init": L_init, "L_opt": out}, open(sys.argv[1].replace(".json", "_lopt.json"), "w"))
