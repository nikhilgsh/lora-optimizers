"""(1) Refit the own-channel signal amplitude beta on polon's clean lr ladder (one config: kl-lowrank-polar-lora, linear
decay, sharpness_damping 1e-3; polon_ladder_clean.json: lr 0.07, 0.12, 0.19, 0.3). (2) Known-answer shape check: model
dL(metric - polon) at the real lr (alpha = 1) for the measured gains of th1e-08 / th1e-06 / th0.01 / th1 / I / cand,
against real delta-ablation pair run1 (delta = 1e-8 - polon = +1.03e-3 at step 9000, results/delta_checks/README.md).
# SPLIT: n/a (cached statistics; selects nothing)
"""
import importlib.util, json, numpy as np, torch
spec = importlib.util.spec_from_file_location("co", "/mnt/home/nghosh/lora/results/fspace/coupled_opt.py")
co = importlib.util.module_from_spec(spec); spec.loader.exec_module(co)
def gains(m):
    return torch.tensor(np.concatenate([co.raw_y[s["key"]][m] for s in co.sides]), device=co.DEV)
raw = co.d["side_stats"]["raw"]
co.raw_y = {k: {m: np.asarray(v["y"][m], dtype=np.float64)[: len(v["tau"])] for m in v["y"]} for k, v in raw.items()}
y_pol = gains("polon"); R = co.own_reservoir(y_pol)
lad = json.load(open("/mnt/home/nghosh/lora/results/fspace/polon_ladder_clean.json"))
A = np.array([lr for lr, _ in lad]) / 0.12; Lr = np.array([l for _, l in lad])
N, S = [], []
for a in A:
    L, n_, s_, _ = co.loss_grad_own(y_pol, float(a), R, beta=1.0, want_grad=False); N.append(n_); S.append(s_)
N, S = np.array(N), np.array(S); i1 = int(np.argmin(abs(A - 1)))
dN, dS, dR = N - N[i1], S - S[i1], Lr - Lr[i1]
beta = float((dS @ (dR - dN)) / (dS @ dS))
print(f"clean ladder beta = {beta:.4f} (old mixed-config fit 0.052)")
for a, p, rr in zip(A, dN + beta * dS, dR): print(f"  alpha {a:.3f}: model dL {p:+.4f}  real dL {rr:+.4f}")
L0 = co.loss_grad_own(y_pol, 1.0, R, beta=beta, want_grad=False)
print(f"polon alpha=1: L {L0[0]:.5f}")
for m in ["th1e-08", "th1e-06", "th0.01", "th1", "I", "cand", "polon4"]:
    Lm = co.loss_grad_own(gains(m), 1.0, R, beta=beta, want_grad=False)
    print(f"  {m:8s}: model dL vs polon {Lm[0]-L0[0]:+.5f} (noise {Lm[1]-L0[1]:+.5f}, signal {Lm[2]-L0[2]:+.5f})", flush=True)
print("real: delta=1e-8 - polon = +1.03e-3 (run1, results/delta_checks/README.md)")
print("SHAPE_CHECK_DONE")
