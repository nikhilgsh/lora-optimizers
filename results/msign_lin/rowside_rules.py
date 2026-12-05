"""Does the level change msign's ROW-SIDE whitening, or only the d-side metric? (polar_step_flow.md §5h follow-up)
Same stored momentum m (candidate's lr-0.12 run, ckpt250, n ≈ m as check.py), two metrics that differ ONLY in the level:
  Y_own = the candidate's applied metric Dinv (P + U diag(ℓ/K) Uᵀ) Dinv   (states.side "cand")
  Y_pin = the same with ℓ := 1 (λ = K): the candidate with --lowrank_track_level_one's metric at this state
R_x = m Y_x mᵀ (r x r) is the Gram msign whitens by. If the level only rescaled R, then
E = eig(R_own^-1/2 R_pin R_own^-1/2) would all equal one constant, and the merged Frobenius rule removes the constant.
Reported per side: E spread  max/min and p90/p10 (1 = same whitening up to scale), the Kronecker prediction
(R ∝ C_r for every Y, so E ≡ tr(Y_pin C_d)/tr(Y_own C_d)), and the cosine (metric Y_pin⁻¹) between the true ℓ=1 polar
step R_pin^-1/2 m Y_pin and the step that keeps the candidate's whitening, c·R_own^-1/2 m Y_pin.
usage: python results/msign_lin/rowside_rules.py   (writes rowside_rules.json)"""
import json, os, sys, statistics as st
import torch
ROOT = "/mnt/home/nghosh/lora"
sys.path.insert(0, os.path.join(ROOT, "results/msign_lin"))   # check.py's loaders (results dir, not a package)
import check  # noqa: E402
from check import jfun, Checkpoint, pair_index, side, Y_of, sym, isqrt, CKPT, SHARES, dev, f64  # noqa: E402

ck = Checkpoint(CKPT)
res = []
for stem in sorted(s[:-3] for s in os.listdir(SHARES[0]) if s.startswith("L")):
    o = torch.load(os.path.join(SHARES[0], stem + ".pt"), weights_only=False, map_location=dev)
    name, s = o["name"], o["side"]; del o
    parts = []
    for d_ in SHARES:
        o = torch.load(os.path.join(d_, stem + ".pt"), weights_only=False, map_location=dev)
        r = o["zsum_emp"].shape[0]; nh = o["n_half"]
        parts.append({"n": sum(nh), "sG": o["zsum_emp"].to(f64) * r ** 0.5, "sGG": o["rrsum_emp"].to(f64) * r,
                      "sGtG": (o["emp_h0"].to(f64) * nh[0] + o["emp_h1"].to(f64) * nh[1]) * r}); del o
    _, Cr, Cd, _ = jfun.moments(parts, r); del parts
    idx = pair_index(name)
    f = side(ck, idx, s, "cand", dev=dev)
    Yown = sym(Y_of(f))
    fp = dict(f); fp["lam"] = f["K"]                      # ℓ := 1
    Ypin = sym(Y_of(fp))
    m = (ck.ps[idx]["m_A"] if s == "A" else ck.ps[idx]["m_B"].T).to(dev, f64)
    Rown, Rpin = sym(m @ Yown @ m.T), sym(m @ Ypin @ m.T)
    Wh = isqrt(Rown)
    E = torch.linalg.eigvalsh(sym(Wh @ Rpin @ Wh)).sort().values
    kron = ((Ypin * Cd).sum() / (Yown * Cd).sum()).item()
    Mt, Mo = isqrt(Rpin), Wh                              # true ℓ=1 whitener vs the candidate's
    num = (Mt @ Rpin @ Mo.T).trace(); den = ((Mt @ Rpin @ Mt.T).trace() * (Mo @ Rpin @ Mo.T).trace()).sqrt()
    q = lambda p: torch.quantile(E, p).item()
    row = {"name": name, "side": s, "l_own": f["l"].item(), "E_med": E.median().item(), "E_min": E[0].item(), "E_max": E[-1].item(),
           "spread_maxmin": (E[-1] / E[0]).item(), "spread_p90p10": q(0.9) / q(0.1), "kron_pred": kron,
           "cos_whitening": (num / den).item()}
    res.append(row)
    print(f"{stem:16s} ℓ={row['l_own']:.3f} E med {row['E_med']:.3f} [{row['E_min']:.3f},{row['E_max']:.3f}] p90/p10 {row['spread_p90p10']:.3f} kron {kron:.3f} cos {row['cos_whitening']:.4f}", flush=True)
json.dump(res, open(os.path.join(ROOT, "results/msign_lin/rowside_rules.json"), "w"), indent=1)
m = lambda k: f"{st.median(x[k] for x in res):.3f} [{min(x[k] for x in res):.3f}, {max(x[k] for x in res):.3f}]"
print("SUMMARY p90/p10", m("spread_p90p10"), "| max/min", m("spread_maxmin"), "| E_med/kron", f"{st.median(x['E_med']/x['kron_pred'] for x in res):.3f}", "| cos", m("cos_whitening"))
print("ROWSIDE_OK", len(res))
