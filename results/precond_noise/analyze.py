"""Preconditioner-noise analysis of the pn_wrap.py dumps (see the brief in results/precond_noise/README-less; all
definitions here). Per side and rule R in {main = cand (applied), sh = phi (shadow)}, steps t in the window:
  S_t   = diag(Dinv_t) X_t,  X_t = I + U_t diag(kp_t - 1) U_tᵀ       (the d-side factor the step applies: z = m S)
  Y_t   = S_t S_tᵀ                                                   (the d-side metric, scale immaterial)
  W(Y, m) = polar(m S) Sᵀ   (exact polar from the SVD of the r x d matrix m S), Ŵ = W / ‖W‖_F
  x_t   = log D_t - mean_j log D_t,  D = Dinv^-2                    (scale-free log diagonal)
(1) dlogD = rms_j |x_{t+1} - x_t| (mean over t); ac1 = lag-1 autocorrelation of the increments x_{t+1} - x_t
    (pooled over j, t): -0.5 = white noise around a fixed level, ~0 = random walk, -> +1 = smooth drift;
    dYv = ‖u_{t+1} - u_t‖_F, u_s = m_t Y_s / ‖m_t Y_s‖_F (scale-free change of Y's action on the momentum m_t).
(2) dcos = 1 - cos_F(W(Y_{t+1}, m_t), W(Y_t, m_t)).
(3) q = ½ E[δŴᵀ T δŴ] / E[Ŵᵀ T Ŵ], δŴ = Ŵ(Y_{t+1}, m_t) - Ŵ(Y_t, m_t), quadratic forms tr(X T Xᵀ) with T the
    nearest saved running ZᵀZ: the noise share of the step's own second-order cost (½ E|δ|² = Var for white noise).
Check: cos_F(W_main(Y_t, m_t), d_main_t) (per-side exact polar vs the applied paired-msign direction).
usage: python analyze.py <dump dir> <out json>"""
import glob, json, os, re, sys
import torch

dd, outp = sys.argv[1], sys.argv[2]
dev = "cuda" if torch.cuda.is_available() else "cpu"
files = glob.glob(os.path.join(dd, "step*_*.pt"))
tags = sorted({re.match(r"step\d+_(.*)\.pt", os.path.basename(f)).group(1) for f in files})
Tfiles = {int(re.search(r"T_step(\d+)", f).group(1)): f for f in glob.glob(os.path.join(dd, "T_step*.pt"))}
Tcache = {s: torch.load(f) for s, f in Tfiles.items()}


def S_of(r):
    U, kp, Dinv = r["U"].to(dev), r["kp"].to(dev), r["Dinv"].to(dev)
    return U, kp, Dinv


def apply_S(m, U, kp, Dinv):          # m S = (m Dinv) X
    z = m * Dinv
    return z + ((z @ U) * (kp - 1.0)) @ U.T


def apply_St(o, U, kp, Dinv):         # o Sᵀ = (o X) Dinv
    return (o + ((o @ U) * (kp - 1.0)) @ U.T) * Dinv


def W_of(m, st):
    z = apply_S(m, *st)
    Uz, _, Vh = torch.linalg.svd(z, full_matrices=False)
    W = apply_St(Uz @ Vh, *st)
    return W / W.norm()


def Y_act(m, st):
    return apply_St(apply_S(m, *st), *st)


def cosF(a, b):
    return ((a * b).sum() / (a.norm() * b.norm())).item()


res = {}
for tag in tags:
    steps = sorted(int(re.match(rf"step(\d+)_{re.escape(tag)}\.pt", os.path.basename(f)).group(1))
                   for f in files if f.endswith(f"_{tag}.pt"))
    recs = {s: torch.load(os.path.join(dd, f"step{s}_{tag}.pt")) for s in steps}
    out = {"d": int(recs[steps[0]]["m"].shape[1]), "n_steps": len(steps), "steps": [steps[0], steps[-1]]}
    chk = [cosF(W_of(recs[s]["m"].to(dev), S_of(recs[s]["main"])), recs[s]["d_main"].to(dev)) for s in steps]
    out["check_cos_main_vs_applied"] = sum(chk) / len(chk)
    for rn in ("main", "sh"):
        x = []
        for s in steps:
            lD = -2.0 * recs[s][rn]["Dinv"].double().log()
            x.append(lD - lD.mean())
        x = torch.stack(x)
        inc = x[1:] - x[:-1]
        dlog = inc.square().mean(1).sqrt().mean().item()
        a, b = inc[:-1], inc[1:]
        ac1 = ((a * b).sum() / (a.square().sum() * b.square().sum()).sqrt()).item()
        dYv, dcos, num, den = [], [], [], []
        for s0, s1 in zip(steps[:-1], steps[1:]):
            if s1 != s0 + 1:
                continue
            m = recs[s0]["m"].to(dev)
            st0, st1 = S_of(recs[s0][rn]), S_of(recs[s1][rn])
            u0, u1 = Y_act(m, st0), Y_act(m, st1)
            dYv.append((u1 / u1.norm() - u0 / u0.norm()).norm().item())
            W0, W1 = W_of(m, st0), W_of(m, st1)
            dcos.append(1.0 - cosF(W0, W1))
            T = Tcache[min(Tcache, key=lambda k: abs(k - s0))][tag].to(dev)
            dW = W1 - W0
            num.append(0.5 * ((dW @ T) * dW).sum().item())
            den.append(((W0 @ T) * W0).sum().item())
        out[rn] = {"dlogD_rms": dlog, "dlogD_ac1": ac1, "dYv": sum(dYv) / max(len(dYv), 1),
                   "dcos": sum(dcos) / max(len(dcos), 1), "q_noise_share": sum(num) / sum(den) if sum(den) > 0 else float("nan"),
                   "n_pairs": len(dcos)}
    out["ratio_sh_over_main"] = {k: out["sh"][k] / out["main"][k] if out["main"][k] else float("nan")
                                 for k in ("dlogD_rms", "dYv", "dcos", "q_noise_share")}
    res[tag] = out
    print(tag, json.dumps(out), flush=True)
json.dump(res, open(outp, "w"), indent=1)
