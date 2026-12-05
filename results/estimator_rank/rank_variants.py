"""Tail-signal variants of the coupled final-loss model (rank_arms.py setting), candidate vs L1 vs polon4 at one state.

Per (arm, alpha) one blocks() call caches per-unit noise n_u and the own-channel relaxation factor f_u = 1 + s^2 zeta_u h(G)_uu
(signal_u = beta R_u f_u). Variants differ only in the tail (j >= 256) signal; head and noise are unchanged:
  base   : signal_u = beta R_u f_u (rank_arms.py)
  a_drop : tail signal removed (R_u := 0 for j >= 256)
  b_frz  : tail signal_u = beta R_u f_u^own(alpha): the own rule's relaxation at the same alpha, so it varies with alpha
           but not with the arm (the arm's own tail gains cannot deplete it)
  c_xckpt: tail R_u = 1/2 s2_u rho_band / kappa_u, kappa_u = tau_u N / r, rho_band = pooled floor-free / raw signal ratio
           [C(2000,4500)+C(4500,7000)]/2 over C(4500,4500) for tail directions of polon_seed1 (results/ckpt_signal/
           ckpt_signal.json, 28 sides of layers 5, 11), by band of log10(tau_u / mean_side tau). Band-level transfer only:
           the ckpt_signal basis is polon's, not this state's u_j.
alpha* per variant by a parabola in log alpha over the cached grid {1/1.43, 1, 1.43} (extended if the minimum is at an edge).
usage: CO_SECULAR=1 python rank_variants.py <state_file> <own_rule> <rules,comma> <tag>
# SPLIT: n/a (cached statistics; selects nothing). rho_band comes from a different run's checkpoints (polon_seed1).
"""
import json, math, os, sys, time, types
import numpy as np, torch

state, own, rules, tag = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
BETA = 0.0684
src = open("/mnt/home/nghosh/lora/results/fspace/coupled_opt.py").read()
old_path = '"/mnt/home/nghosh/lora/results/matched_states/fx_s4500_polon.pt"'
old_rules = 'for m in ("polon", "cand")'
assert src.count(old_path) == 1 and src.count(old_rules) == 1
src = src.replace(old_path, repr(state)).replace(old_rules, 'for m in s["y"]').replace('if __name__ == "__main__":', 'if False:')
co = types.ModuleType("co"); exec(compile(src, "coupled_opt_patched", "exec"), co.__dict__)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
assert own in rules
J = torch.tensor(np.concatenate([np.arange(len(s["tau"])) for s in co.sides])); TAIL = J >= 256


def gy(m):
    return torch.tensor(np.concatenate([s["y"][m] for s in co.sides]), dtype=co.f64, device=co.DEV)


t0 = time.time(); R = co.own_reservoir(gy(own))
# (c) floor-free tail reservoir by tau band
edges = np.array([-np.inf, -2, -1.5, -1, -0.5, 0, 0.5, 1, np.inf])
cs = json.load(open("/mnt/home/nghosh/lora/results/ckpt_signal/ckpt_signal.json"))["sides"]
Nn, Rr = np.zeros(8), np.zeros(8)
for s in cs.values():
    t = np.array(s["tau"]); C = {k: np.array(v) for k, v in s["C"].items()}
    ok = t > 0; b = np.digitize(np.log10(np.where(ok, t, 1e-300) / t[ok].mean()), edges) - 1
    sel0 = ok & (np.arange(len(t)) >= 256)
    for q in range(8):
        sel = sel0 & (b == q); Nn[q] += (0.5 * (C["2000_4500"] + C["4500_7000"]))[sel].sum(); Rr[q] += C["4500_4500"][sel].sum()
rho = np.where(Rr > 0, Nn / np.maximum(Rr, 1e-300), Nn.sum() / Rr.sum())
s2 = np.concatenate([s["s2"] for s in co.sides]); tau = np.concatenate([s["tau"] for s in co.sides])
mt = np.concatenate([np.full(len(s["tau"]), s["tau"][s["tau"] > 0].mean()) for s in co.sides])
band = np.digitize(np.log10(np.maximum(tau, 1e-300) / mt), edges) - 1
Rc = torch.tensor(0.5 * s2 * rho[band] / (np.maximum(tau, 1e-30) * co.NT / co.r) * (tau > 0), dtype=co.f64)
print(f"[{tag}] reservoir(own={own}) head {R[~TAIL].sum().item():.3f} tail {R[TAIL].sum().item():.3f} nats; "
      f"(c) tail {Rc[TAIL].sum().item():.3f} nats; rho_band {np.round(rho, 3).tolist()} [{time.time()-t0:.0f}s]", flush=True)

cache = {}


def ev(m, a):
    if (m, a) not in cache:
        zeta, _ = co.zeta_of(gy(m), a); Zp, w, pad, G, lam, V = co.blocks(zeta)
        e, _ = co.e_and_de(lam); live = (lam > 1e-7).to(co.f64)
        nU = ((co.r / co.NT) * ((V ** 2) * (e * live)[:, None, :]).sum(2))[co.MODE, co.SLOT]
        h, _ = co.h_and_dd(lam); Hd = ((V ** 2) * h[:, None, :]).sum(2)
        cache[(m, a)] = (nU, (1 + co.sq * Zp * Hd)[co.MODE, co.SLOT])
        print(f"[{tag}] eval {m} a={a:.3f} [{time.time()-t0:.0f}s]", flush=True)
    return cache[(m, a)]


def total(var, m, a):
    nU, fU = ev(m, a)
    sig = BETA * R * fU
    if var == "a_drop":
        sig = torch.where(TAIL, torch.zeros_like(sig), sig)
    elif var == "b_frz":
        sig = torch.where(TAIL, BETA * R * ev(own, a)[1], sig)
    elif var == "c_xckpt":
        sig = torch.where(TAIL, BETA * Rc * fU, sig)
    return nU.sum().item() + sig.sum().item()


F = 1.43
VARS = ["base", "a_drop", "b_frz", "c_xckpt"]
out = {"state": state, "own": own, "beta": BETA, "rho_band": rho.tolist(), "res": {}}
order = [own] + [m for m in rules if m != own]                          # own first: b_frz needs it at every alpha
for m in order:
    for a in (1 / F, 1.0, F):
        ev(m, a)
for v in VARS:
    for m in order:
        for _ in range(3):
            al = sorted(a for (mm, a) in cache if mm == m); Ls = [total(v, m, a) for a in al]; i = int(np.argmin(Ls))
            if i == 0: ev(own, al[0] / F); ev(m, al[0] / F)
            elif i == len(al) - 1: ev(own, al[-1] * F); ev(m, al[-1] * F)
            else: break
        al = sorted(a for (mm, a) in cache if mm == m); Ls = [total(v, m, a) for a in al]; i = int(np.argmin(Ls))
        j = min(max(i, 1), len(al) - 2); x = np.log(al[j - 1:j + 2]); p = np.polyfit(x, Ls[j - 1:j + 2], 2)
        xs = -p[1] / (2 * p[0]) if p[0] > 0 else x[1]
        out["res"].setdefault(v, {})[m] = {"alpha_star": math.exp(xs), "L_star": float(np.polyval(p, xs)),
                                           "L1": total(v, m, 1.0), "edge": i in (0, len(al) - 1)}
    r0 = out["res"][v]["polon4"]
    print(f"[{tag}] {v:8s} " + " | ".join(f"{m} a*={r['alpha_star']:.2f}{'E' if r['edge'] else ''} dL*={1e4*(r['L_star']-r0['L_star']):+.1f} "
                                        f"dL1={1e4*(r['L1']-r0['L1']):+.1f}" for m, r in out["res"][v].items()), flush=True)
json.dump(out, open(f"/mnt/home/nghosh/lora/results/estimator_rank/variants_{tag}.json", "w"), indent=1)
print(f"RANK_VARIANTS_DONE {tag} {len(out['res'])} of {len(VARS)} variants")
