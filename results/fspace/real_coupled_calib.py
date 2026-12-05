"""Shared-mode coupling model driven by real per-side statistics (fx_s4500_polon.pt), calibrated on cross-fit mu2.
Direction u = (side s, T-eigendirection j), own-side relaxation zeta_u (side_traj.py convention, r row replicas).
Output vector of u: c e_l(u) + sqrt(1-c^2) e_u, with shared mode l(u) = floor(L * rank_j / d_s) (tau-quantile alignment).
Then tr Z^2 = r [ (1-c^4) sum zeta^2 + c^4 sum_l (sum_{u in l} zeta_u)^2 ] and m_u = 1 + c^4 (Z_l - zeta_u)/zeta_u.
c^4 is fit to th1e-08's cross-fit mu2; checks: th1e-06 mu2 (near metric), head m at polon gains vs results/head_xf.
# SPLIT: n/a (cached statistics; selects nothing)
"""
import json, math, numpy as np, torch
L_MODES, T, NT = 2048, 9000, 23456
d = torch.load("results/matched_states/fx_s4500_polon.pt", map_location="cpu", weights_only=False)
raw, meta, names = d["side_stats"]["raw"], d["meta"], d["names"]
nu, et = float(meta["nu"]), float(meta["eta"])
def zetas(metric):
    out = {}
    for key, s in raw.items():
        tau = np.clip(s["tau"].double().numpy(), 0, None); r = s["r"]; sp = s["s_p"]
        if not tau.sum() > 0 or not sp > 0: continue
        K = 2 * (sp * T / (2 * et)) / ((r / NT) * math.sqrt(nu))
        y = np.asarray(s["y"][metric], dtype=np.float64)[: len(tau)]
        out[key] = (K * tau * y / math.sqrt(float((tau * y * y).sum())), s["d"], r)
    return out
def mode_sums(zs):
    Zl = np.zeros(L_MODES); own2 = 0.0
    for key, (z, dd, r) in zs.items():
        l = np.minimum((np.arange(len(z)) * L_MODES) // dd, L_MODES - 1)
        np.add.at(Zl, l, z); own2 += (z ** 2).sum()
    return Zl, own2
def xf(metric):
    j = json.load(open(f"results/theta_ladder_xf/m3_s4500_{metric}.json")); zf = j["zfac"]
    m2 = np.array([p["mu2_CD"] for p in j["m3"]]) * zf ** 2
    return m2.mean(), m2.std(ddof=1) / math.sqrt(len(m2))
r = 256
res = {}
for m in ["th1e-08", "th1e-06", "th0.01", "th1"]:
    Zl, own2 = mode_sums(zetas(m)); res[m] = (r * own2, r * (Zl ** 2).sum())
mu, se = xf("th1e-08"); own, sh = res["th1e-08"]
c4 = (mu - own) / (sh - own)
print(f"fit on th1e-08: xf mu2 {mu:.3e} ± {se:.1e}; own {own:.3e}, fully-shared {sh:.3e} -> c^4 = {c4:.4f} (c = {c4**0.25:.3f})")
for m in ["th1e-06", "th0.01", "th1"]:
    own, sh = res[m]; pred = (1 - c4) * own + c4 * sh; mu, se = xf(m)
    print(f"  predict {m:8s}: model mu2 {pred:.3e} vs xf {mu:.3e} ± {se:.1e}  ratio {pred/mu:.2f}")
# head m at polon gains vs head_xf (head = top n_head by tau of that side)
zs = zetas("polon"); Zl, _ = mode_sums(zs)
print("head m: side, model median, measured median (results/head_xf)")
rows = []
for f in ["results/head_xf/attn.json", "results/head_xf/mlp.json"]:
    for k, v in json.load(open(f))["per_side"].items():
        key = (names.index(v["name"]), v["side"])
        if key not in zs or v["n_head"] < 4: continue
        z, dd, _ = zs[key]; l = np.minimum((np.arange(len(z)) * L_MODES) // dd, L_MODES - 1)
        mm = 1 + c4 * (Zl[l] - z) / np.maximum(z, 1e-30)
        rows.append((k, v["module"], np.median(mm[: v["n_head"]]), v["m_head_med"]))
for k, mod, a, b in rows: print(f"  {k:4s} {mod:9s} model {a:7.1f}  measured {b:7.1f}")
a = np.array([x[2] for x in rows]); b = np.array([x[3] for x in rows])
print(f"log-ratio model/measured: median {np.median(np.log(a/b)):.2f}, spread (sd) {np.std(np.log(a/b)):.2f}; corr(log) {np.corrcoef(np.log(a), np.log(b))[0,1]:.2f}")
print("CALIB_DONE")
