"""Late-deficit test: measured tail drop D(t) = L(t) - L(9000) per arm vs the delta_traj model's per-arm noise/signal tail drop.
Reuses results/delta_traj/traj.py definitions (exec of its top part, up to the per-case loop); selects nothing.
usage: OMP_NUM_THREADS=1 python tail.py
"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..")
src = open(os.path.join(R, "delta_traj", "traj.py")).read()
MARK = 'res = {"meas": meas'
assert src.count(MARK) == 1
src = src.split(MARK)[0]
g = {"__file__": os.path.join(R, "delta_traj", "traj.py"), "__name__": "traj_lib"}
exec(compile(src, "traj.py", "exec"), g)


def evals(f):
    d = {}
    for ln in open(f):
        if '"event": "eval"' in ln and ln.lstrip().startswith("{"):
            j = json.loads(ln); d[j["step"]] = j["eval_loss"]
    return d


PAIRS = {"orig(seed0)": ("polon_ablate/run0.out", "polon_ablate/run1.out"),
         "rerun(seed1)": ("polon_seed1/ref.out", "polon_seed1/d8.out")}
TS = [2000, 3500, 5000, 6000, 7000, 8000, 9000]
out = {"meas": {}, "model": {}}
print("== 1. measured D(t) = L(t) - L(9000); dD = D_d8 - D_polon (negative = d8 drops less in the tail)")
for pn, (a, b) in PAIRS.items():
    P, Q = evals(os.path.join(R, a)), evals(os.path.join(R, b))
    assert len(P) == 36 and len(Q) == 36, (len(P), len(Q))
    rows = {}
    for t in TS:
        dp, dq = P[t] - P[9000], Q[t] - Q[9000]
        rows[t] = dict(L_polon=P[t], L_d8=Q[t], D_polon=dp, D_d8=dq, dD=dq - dp, gap=Q[t] - P[t])
        print(f"  {pn:12s} t={t:5d} L_polon {P[t]:.5f} L_d8 {Q[t]:.5f} gap {Q[t]-P[t]:+.2e} | "
              f"D_polon {dp:.4e} D_d8 {dq:.4e} dD {dq-dp:+.2e}")
    out["meas"][pn] = rows

keys = g["keys"]
for cname, c in g["CASES"].items():
    Lt = g["noise_traj"](c)
    sig, _ = g["signal_traj"](g["SIG_ROWS"]["permod_b_m_pooled"], c)
    EV = list(g["EVAL"])

    def arm(R_, t):
        idx = [i for i, k in enumerate(keys) if k[0] == R_]
        return float(Lt[t][idx].mean())
    print(f"\n== 2. model case {cname} (c={c:.4f}): per-arm noise L_n(t), signal reservoir L_s(t) (mean over 5 rule seeds)")
    rows = {}
    for t in TS:
        i = EV.index(t)
        rows[t] = dict(n_polon=arm("polon", t), n_d8=arm("polon_d8", t),
                       s_polon=float(sig["polon"][i]), s_d8=float(sig["polon_d8"][i]))
    for t in TS:
        r, e = rows[t], rows[9000]
        Dn_p, Dn_q = r["n_polon"] - e["n_polon"], r["n_d8"] - e["n_d8"]
        Ds_p, Ds_q = r["s_polon"] - e["s_polon"], r["s_d8"] - e["s_d8"]
        r.update(Dn_polon=Dn_p, Dn_d8=Dn_q, Ds_polon=Ds_p, Ds_d8=Ds_q, dD_model=(Dn_q + Ds_q) - (Dn_p + Ds_p),
                 dDn=Dn_q - Dn_p, dDs=Ds_q - Ds_p)
        print(f"  t={t:5d} Ln polon {r['n_polon']:.3e} d8 {r['n_d8']:.3e} (Δ {r['n_d8']-r['n_polon']:+.2e}) | "
              f"Ls polon {r['s_polon']:.3e} d8 {r['s_d8']:.3e} (Δ {r['s_d8']-r['s_polon']:+.2e}) | "
              f"Dn polon {Dn_p:.3e} d8 {Dn_q:.3e} | Ds polon {Ds_p:.3e} d8 {Ds_q:.3e} | "
              f"dD_model {r['dD_model']:+.2e} (noise {r['dDn']:+.2e}, sig {r['dDs']:+.2e})")
    for t in (3500, 5000):
        print(f"  share of L_noise(t) gone by 9000, t={t}: polon {1-rows[9000]['n_polon']/rows[t]['n_polon']:.3f}, "
              f"d8 {1-rows[9000]['n_d8']/rows[t]['n_d8']:.3f}; Δn(9000)/Δn(t) "
              f"{(rows[9000]['n_d8']-rows[9000]['n_polon'])/(rows[t]['n_d8']-rows[t]['n_polon']):.3f}")
    out["model"][cname] = {"c": c, "rows": rows}
json.dump(out, open(os.path.join(HERE, "tail.json"), "w"), indent=1)
print("TAIL_OK")
