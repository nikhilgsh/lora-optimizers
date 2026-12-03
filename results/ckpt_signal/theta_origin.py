"""Where does polon's effective θ come from? (CPU, on-disk data)

Polon's applied metric (applied_metric.rdinv; R̂ = I + U(K-1)Uᵀ sketches R = Dw^-½ T Dw^-½, Dw = q):
  inside the sketch  Q̂ ≈ T / q_max          -> gain ∝ 1/τ
  outside it         Q̂ = diag(q + δ q_max)/q_max -> gain Σ_i v_i² q_max/(q_i + δ q_max)
so off the sketch it acts like (τ + θ)^-1 with θ ≈ HM_i(q_i + δ q_max), the harmonic mean of the floored diagonal.
Scale-free prediction:  θ_pred / τ̄ = HM(q + δ q_max) / AM(q)   (τ̄ = tr T / d = AM of T's diagonal; assumes the
EMA diagonal q ∝ diag T of the measurement batches).
Compared with θ_fit / τ̄ from the per-side fit y_polon ∝ (τ + θ)^-1 (polon_shape_fit.log method), 224 sides, step 4500.
Prediction: agree within 2x (median ratio); kill: off by > 3x.
"""
import numpy as np, torch
from scipy.optimize import minimize_scalar
from lora_playground.checkpoint import read_checkpoint
fx = torch.load("results/matched_states/fx_s4500_polon.pt", map_location="cpu", weights_only=False)
raw = read_checkpoint(fx["meta"]["ckpt"]); ps = raw["payload"]["pair_state"]
import shlex
toks = shlex.split(raw["meta"]["cfg_snapshot"]["command"])
delta = float([toks[i + 1] for i, t in enumerate(toks[:-1]) if t == "--precond_delta"][-1])
edges = np.array([-np.inf, -3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, np.inf])
rows = []
for (i, s), v in fx["side_stats"]["raw"].items():
    t = v["tau"].double().numpy(); y = np.asarray(v["y"]["polon"], dtype=np.float64)[:len(t)]
    ok = (t > 0) & (y > 0); t, y = t[ok], y[ok]; x = t / t.mean()
    b = np.digitize(np.log10(x), edges) - 1; w = np.zeros_like(x)
    for q_ in np.unique(b): w[b == q_] = 1.0 / (b == q_).sum()
    ly = np.log(y)
    def f(lt):
        r = ly + np.log(x + 10 ** lt); r = r - np.sum(w * r) / w.sum(); return np.sqrt((w * r * r).sum() / w.sum())
    th_fit = 10 ** minimize_scalar(f, bounds=(-5, 1), method="bounded").x
    q = ps[i]["Q" if s == "A" else "P"].double().numpy(); qf = q + delta * q.max()
    hm, am = 1 / np.mean(1 / qf), q.mean()
    rows.append((th_fit, hm / am, am / q.max(), np.median(q) / am))
R = np.array(rows); qq = lambda a: f"{np.median(a):.3g} [{np.quantile(a, .1):.3g}, {np.quantile(a, .9):.3g}]"
ratio = R[:, 0] / R[:, 1]
print("Each cell: median over 224 sides [q10, q90]")
print(f"  θ_fit / τ̄ (fit of polon's gain)          {qq(R[:, 0])}")
print(f"  θ_pred / τ̄ = HM(q+δq_max)/AM(q)          {qq(R[:, 1])}")
print(f"  ratio θ_fit / θ_pred                     {qq(ratio)}")
print(f"  rank corr(θ_fit, θ_pred) over sides      {np.corrcoef(np.argsort(np.argsort(R[:,0])), np.argsort(np.argsort(R[:,1])))[0,1]:.2f}")
print(f"  AM(q)/q_max (δ floor share = δ·q_max/AM)  {qq(R[:, 2])}   δ = {delta}")
m = np.median(ratio); print("VERDICT:", "SUPPORTED (within 2x)" if 0.5 <= m <= 2 else ("KILLED (>3x)" if not (1/3 <= m <= 3) else "INCONCLUSIVE (2-3x)"))
