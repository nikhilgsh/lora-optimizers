"""Known-answer test of the coupled final-loss model (results/fspace/coupled_opt.py, own-channel signal) on the arms'
d-side metrics: does it reproduce the training order polon < L1 < candidate (Table B, docs/plans/damped_inverse_case.md)?

The model code is coupled_opt.py executed unchanged except (i) the state file it loads and (ii) which y-rules it keeps
(all rules in the file instead of polon/cand). Per state, the own-channel reservoir R_u is built at the state's OWN
metric (the metric the run that produced the state trained with), as coupled_opt does at the polon state.
For each rule: final loss L(alpha) on an alpha = lr/0.12 grid, alpha* by a parabola in log alpha, L(alpha=1), and the
per-unit split of L(alpha=1) into noise / signal and head (j < 256) / tail (j >= 256) directions.

usage: CO_SECULAR=1 python rank_arms.py <state_file> <own_rule> <rules,comma> <tag> [beta]
# SPLIT: n/a (cached statistics; selects nothing)
"""
import json, math, os, sys, time, types
import numpy as np, torch

state, own, rules, tag = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
BETA = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0684      # clean-ladder refit (results/fspace/shape_check.log)
src = open("/mnt/home/nghosh/lora/results/fspace/coupled_opt.py").read()
old_path = '"/mnt/home/nghosh/lora/results/matched_states/fx_s4500_polon.pt"'
old_rules = 'for m in ("polon", "cand")'
assert src.count(old_path) == 1 and src.count(old_rules) == 1
src = src.replace(old_path, repr(state)).replace(old_rules, 'for m in s["y"]')
src = src.replace('if __name__ == "__main__":', 'if False:')
co = types.ModuleType("co"); co.__file__ = "coupled_opt_patched"; exec(compile(src, "coupled_opt_patched", "exec"), co.__dict__)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
assert co.d["meta"]["step"] == 4500 and abs(co.d["meta"]["eta"] - 0.5) < 1e-9, co.d["meta"]["step"]
J = torch.tensor(np.concatenate([np.arange(len(s["tau"])) for s in co.sides]))
HEAD = (J < 256)


def gy(m):
    return torch.tensor(np.concatenate([s["y"][m] for s in co.sides]), dtype=co.f64, device=co.DEV)


t0 = time.time(); R = co.own_reservoir(gy(own)); print(f"[{tag}] {len(co.sides)} sides, reservoir(own={own}) sum {R.sum().item():.3f} nats [{time.time()-t0:.0f}s]", flush=True)


def ev(y, alpha):
    """One blocks() call: total L and the per-unit split. noise_u = (r/N) sum_i V_ui^2 e(lam_i) (sums to coupled_opt's
    noise term); signal_u = beta R_u [1 + s^2 zeta_u h(G)_uu] (loss_grad_own's signal term)."""
    zeta, _ = co.zeta_of(y, alpha); Zp, w, pad, G, lam, V = co.blocks(zeta)
    e, _ = co.e_and_de(lam); live = (lam > 1e-7).to(co.f64)
    nU = ((co.r / co.NT) * ((V ** 2) * (e * live)[:, None, :]).sum(2))[co.MODE, co.SLOT]
    h, _ = co.h_and_dd(lam); Hd = ((V ** 2) * h[:, None, :]).sum(2)
    bP = torch.zeros(co.L_MODES, co.P, dtype=co.f64, device=co.DEV); bP[co.MODE, co.SLOT] = BETA * R
    sU = (bP * (1 + co.sq * Zp * Hd))[co.MODE, co.SLOT]
    n, s_ = nU.sum().item(), sU.sum().item()
    return {"alpha": alpha, "L": n + s_, "noise": n, "sig": s_, "noise_head": nU[HEAD].sum().item(), "noise_tail": nU[~HEAD].sum().item(),
            "sig_head": sU[HEAD].sum().item(), "sig_tail": sU[~HEAD].sum().item()}


t0 = time.time()
if os.environ.get("RA_CHECK") == "1":                       # split vs loss_grad_own at the own metric (2 extra evals)
    yo = gy(own); chk = ev(yo, 1.0); ref = co.loss_grad_own(yo, 1.0, R, beta=BETA, want_grad=False)
    assert abs(chk["L"] - ref[0]) < 1e-9 and abs(chk["noise"] - ref[1]) < 1e-9, (chk, ref)
    print(f"[{tag}] split matches loss_grad_own (L {ref[0]:.6f}); 2 evals {time.time()-t0:.0f}s", flush=True)
out = {"state": state, "own": own, "beta": BETA, "rules": {}}
F = 1.43
for m in rules:
    y = gy(m); pts = {}
    for a in (1 / F, 1.0, F):
        pts[a] = ev(y, a)
    for _ in range(4):                                     # extend until the grid minimum is interior
        al = sorted(pts); amin = min(al, key=lambda a: pts[a]["L"])
        if amin == al[0]: pts[al[0] / F] = ev(y, al[0] / F)
        elif amin == al[-1]: pts[al[-1] * F] = ev(y, al[-1] * F)
        else: break
    al = sorted(pts); i = min(range(len(al)), key=lambda k: pts[al[k]]["L"]); edge = i in (0, len(al) - 1)
    j = min(max(i, 1), len(al) - 2); x = np.log(al[j - 1:j + 2]); pf = np.polyfit(x, [pts[a]["L"] for a in al[j - 1:j + 2]], 2)
    a_star = float(math.exp(-pf[1] / (2 * pf[0]))) if pf[0] > 0 else al[i]
    st = ev(y, a_star)
    out["rules"][m] = {"grid": {str(a): pts[a]["L"] for a in al}, "edge": edge, "star": st, "at1": pts[1.0]}
    print(f"[{tag}] {m:7s} alpha* {a_star:.3f}{' EDGE' if edge else ''} L* {st['L']:.5f} (n {st['noise']:.5f} s {st['sig']:.5f}) | "
          f"L(a=1) {pts[1.0]['L']:.5f} (n {pts[1.0]['noise']:.5f} s {pts[1.0]['sig']:.5f}) [{time.time()-t0:.0f}s]", flush=True)
    json.dump(out, open(f"/mnt/home/nghosh/lora/results/estimator_rank/rank_{tag}.json", "w"), indent=1)
json.dump(out, open(f"/mnt/home/nghosh/lora/results/estimator_rank/rank_{tag}.json", "w"), indent=1)
print(f"RANK_ARMS_DONE {tag} {len(out['rules'])} of {len(rules)} rules")
