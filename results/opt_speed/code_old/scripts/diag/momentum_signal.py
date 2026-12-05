"""Signal in the momentum: does M ≈ a ḡ + b G Σ^1/2 (lora_playground.momentum_model) describe the real momenta better
than the crude M = G T̃^1/2, and does the signal change which d-side metric candidate is best?

Per module side (inputs, damping and candidates as scripts/diag/oracle_window.py; T̃ = ca T + cb I, D = ca q + cb):
  truth: T (merged passes, undamped), G1, G2 the two passes' mean factor gradient (r x d; B side transposed);
         split_signal_noise -> s2 = ‖ḡ‖², rtrS = r tr Σ, ρ_g = s2 / rtrS, ḡ, Σ.
  task 2 (measured vs model, stored EMA m_t: a, b² = ema_coeffs(β)):
         level  mean ‖m‖² vs a² s2 + b² rtrS;
         cos2   mean cross_cos2(m, G1, G2) vs cos2_pred;
         span   mean ‖m P1‖² / ‖m‖² (P1 = row space of G1) vs span_frac_pred (signal / noise in P1 from pass 2 only).
  task 3: candidate_forms built on the real momenta (z grids selected per geometry), each scored (mean 1 - cos to the
         dense step with T̃, Frobenius and T̃-weighted) on momentum arms
           real      the recorded window momenta (stored EMA m_t)
           syn_T     G T̃^1/2                 (the crude model)
           syn_noise G Σ^1/2                 (the model's noise part alone)
           syn_ema   ḡ + b_ema G Σ^1/2       (signal + noise, stored-EMA coefficients)
           syn_nest  ḡ + b_nest G Σ^1/2      (signal + noise, the cw_nesterov vector the step consumes)
           syn_meas  a_meas ḡ + b_ema G Σ^1/2  (a_meas = window mean of <m, ḡ>/‖ḡ‖², the measured signal coefficient)
           real_nest (--every1 only) m̂_t = (1 + β) m_t - β m_{t-1}, the consumed vector rebuilt from consecutive m
         (synthetic arms share the Gaussian draws). Surrogates: J_T,w (C = r T̃) and its signal version (C = a² ḡᵀḡ +
         b² r Σ, surrogate_jt_signal).
--every1: momenta recorded every step (offsets 0..n): the window is offsets 1..n, per-step g_t = (m_t - β m_{t-1})/(1-β)
         also measured (level vs r tr T, cos² vs ρ_g / (1 + ρ_g)).

    python scripts/diag/momentum_signal.py --moms m.pt --acc p1.pt,p2.pt --out <json> [--layer L] [--every1]
    python scripts/diag/momentum_signal.py --summarize <json> [<json> ...]
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch

from lora_playground.metric_oracle import candidate_forms, cos_err, dense_step, lowrank_step, surrogate_jt
from lora_playground.momentum_model import (cos2_pred, cross_cos2, ema_coeffs, span_frac_pred,
                                            spearman, split_signal_noise, surrogate_jt_signal)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge  # noqa: E402
from head_block_score import truth  # noqa: E402

BETA1 = 0.9   # the run's --beta1 (asserted against the truth pass's recorded command below)


def orient(Gb, r):
    """truth()'s Gbar is r x d for A and d x r for B: return r x d."""
    return Gb if Gb.shape[0] == r else Gb.mT


def summarize(paths):
    """Medians over the sides of the given result files (the tables of docs/notes/momentum_model.md)."""
    rows = [r for p in paths for r in json.load(open(p))["rows"]]
    med = statistics.median
    print(f"sides {len(rows)}")
    keys = ["rho_g", "rho_M_ema", "pass_cos", "cos2_meas", "cos2_pred", "a_meas", "span_meas", "span_pred",
            "span_noise_only"]
    out = {k: med([r[k] for r in rows]) for k in keys}
    out["level_ratio"] = med([r["level_meas"] / r["level_pred"] for r in rows])
    if "g_level_meas" in rows[0]:
        out["g_level_ratio"] = med([r["g_level_meas"] / r["g_level_pred"] for r in rows])
        out["nest_level_ratio"] = med([r["nest_level_meas"] / r["nest_level_pred"] for r in rows])
        for k in ("g_cos2_meas", "g_cos2_pred", "nest_cos2_meas", "nest_cos2_pred"):
            out[k] = med([r[k] for r in rows])
        out["g_alpha_mean"] = med([sum(r["g_alpha_by_off"]) / len(r["g_alpha_by_off"]) for r in rows])
    print("signal:", json.dumps({k: round(v, 4) for k, v in out.items()}))
    n_off = len(rows[0]["alpha_by_off"])
    print("alpha_m by offset (median over sides):",
          [round(med([r["alpha_by_off"][j] for r in rows]), 2) for j in range(n_off)])
    print("| arm | geom | Spearman vs real (min) | mean abs diff | mean diff | best = real's best |")
    print("|---|---|---|---|---|---|")
    for an in rows[0]["cmp"]:
        for g in ("fro", "T"):
            c = [r["cmp"][an][g] for r in rows]
            print(f"| {an} | {g} | {med([x['rho'] for x in c]):.3f} ({min(x['rho'] for x in c):.2f}) | "
                  f"{med([x['mad'] for x in c]):.4f} | {med([x['bias'] for x in c]):+.4f} | "
                  f"{sum(x['best'] == x['best_real'] for x in c)}/{len(c)} |")
    for k in rows[0]["surrogate_rho"]:
        print(f"surrogate {k} vs real T-error: median Spearman {med([r['surrogate_rho'][k] for r in rows]):.3f}")
    cands = list(rows[0]["errs"]["real"]["fro"])
    for g in ("fro", "T"):
        print(g, "median error per candidate:",
              {an: {n: round(med([r["errs"][an][g][n] for r in rows]), 3) for n in cands} for an in rows[0]["errs"]})


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--summarize":
        return summarize(sys.argv[2:])
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", required=True)
    ap.add_argument("--acc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--nsyn", type=int, default=20, help="synthetic momenta per arm")
    ap.add_argument("--every1", action="store_true", help="momenta recorded every step (rebuild g_t and m̂_t)")
    ap.add_argument("--only", default="", help="comma list of '<layer>.<module>.<side>'")
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.float32 if dev.type == "cuda" else torch.float64   # as oracle_window (GPU fp32) / surrogate_check (CPU fp64)
    mm = torch.load(a.moms, map_location="cpu", weights_only=False, mmap=True)
    moms, fixed, names = mm["moms"], mm["fixed"], mm["names"]
    p1, p2 = (torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(","))
    assert f"--beta1 {BETA1}" in p1["meta"]["command"] and "--cw_nesterov" in p1["meta"]["command"]
    # merge only the H / S accumulators of the pairs scored (truth() reads nothing else; the full merge reads ~12 GB)
    keep = {i for i, (L, _) in names.items() if a.layer is None or L == a.layer}
    sub = lambda p: dict(meta=p["meta"], used=p["used"],
                         acc={k: v for k, v in p["acc"].items()
                              if int(k.split("|")[0]) in keep and k.split("|")[1][:1] in "HS" and k.split("|")[1][1:2] in "AB"})
    pay = merge([sub(p1), sub(p2)])
    N2 = p2["meta"]["N"]
    offs = sorted({o for o, _, _ in moms})
    win = offs[1:]
    if a.every1:
        assert offs == list(range(offs[-1] + 1)), "every1 needs consecutive offsets"
    a_e, b2_e = ema_coeffs(BETA1)
    a_n, b2_n = ema_coeffs(BETA1, kind="nesterov")
    only = set(a.only.split(",")) if a.only else None
    rows = []
    for i, (L, mod) in sorted(names.items()):
        for side in "AB":
            if (only and f"{L}.{mod}.{side}" not in only) or (a.layer is not None and L != a.layer):
                continue
            ts = time.time()
            f = fixed[(i, side)]
            D, q, U, K = (f[x].to(dev, dt) for x in ("D", "q", "U", "K"))
            d = D.numel()
            ca, cb = torch.linalg.lstsq(torch.stack([q, torch.ones_like(q)], 1).double(), D.double().unsqueeze(1)).solution.squeeze(1).tolist()
            T = truth(pay, i, side, dev)[0].to(dt)
            T2, Gb2 = truth(p2, i, side, dev)
            Ms = torch.stack([moms[(o, i, side)] for o in win]).to(dev, dt)
            r = Ms.shape[-2]
            G1 = orient(truth(p1, i, side, dev)[1], r).to(dt)
            G2 = orient(Gb2, r).to(dt)
            assert G1.shape == (r, d) == G2.shape, (G1.shape, G2.shape, r, d)
            Tt = ca * T + cb * torch.eye(d, dtype=dt, device=dev)
            w, V = torch.linalg.eigh(Tt)
            Tis, Th = (V * w.rsqrt()) @ V.mT, (V * w.sqrt()) @ V.mT
            sp = split_signal_noise(T, G1, G2, r)
            s2, rtrS, gbar = sp["s2"], sp["rtrS"], sp["gbar"]
            gSg = ((gbar @ sp["Sigma"]) * gbar).sum().item()
            row = dict(layer=L, module=mod, side=side, d=d, r=r, ca=ca, cb=cb, s2=s2, rtrS=rtrS, rho_g=sp["rho_g"],
                       rtrT=r * T.trace().item(), Sigma_neg_frac=sp["Sigma_neg"] / max(rtrS / r, 1e-300),
                       rho_M_ema=sp["rho_g"] * a_e ** 2 / b2_e, rho_M_nest=sp["rho_g"] * a_n ** 2 / b2_n)
            # ---- task 2: measured vs predicted signal share of the stored EMA m_t
            n2 = (Ms * Ms).sum((-2, -1))
            row["level_meas"] = n2.mean().item()
            row["level_pred"] = a_e ** 2 * s2 + b2_e * rtrS
            c2 = cross_cos2(Ms, G1, G2)
            row["cos2_meas"], row["cos2_by_off"] = c2.mean().item(), c2.tolist()
            Gm = 0.5 * (G1 + G2)
            row["pass_cos"] = s2 / ((G1 * G1).sum() * (G2 * G2).sum()).sqrt().item()
            row["alpha_by_off"] = ((Ms * Gm).sum((-2, -1)) / s2).tolist()      # model: a (= 1 stationary)
            row["cos2_pred"] = cos2_pred(s2, rtrS, a_e, b2_e, gSg)
            P1 = torch.linalg.qr(G1.mT).Q                                   # d x r, row space of pass-1 ḡ
            row["span_meas"] = (((Ms @ P1) ** 2).sum((-2, -1)) / n2).mean().item()
            sigP = ((G2 @ P1) ** 2).sum().item()                            # ‖ḡP1‖² + r tr(P1 Σ) / N2
            trPT = (P1 * (T2.to(dt) @ P1)).sum().item()                     # tr(P1 T), pass 2 only
            noiseP = (r * trPT - sigP) / (1 - 1 / N2)                       # r tr(P1 Σ)
            sigP = sigP - noiseP / N2
            row["span_pred"] = span_frac_pred(sigP, noiseP, s2, rtrS, a_e, b2_e)
            row["span_noise_only"] = noiseP / rtrS                           # what pure noise would give
            row["span_sig_frac"] = sigP / s2 if s2 > 0 else float("nan")
            arms = {"real": Ms}
            if a.every1:
                Mall = torch.stack([moms[(o, i, side)] for o in offs]).to(dev, dt)
                g = (Mall[1:] - BETA1 * Mall[:-1]) / (1 - BETA1)
                arms["real_nest"] = (1 + BETA1) * Mall[1:] - BETA1 * Mall[:-1]
                row["g_level_meas"] = (g * g).sum((-2, -1)).mean().item()
                row["g_level_pred"] = row["rtrT"]
                row["g_cos2_meas"] = cross_cos2(g, G1, G2).mean().item()
                row["g_alpha_by_off"] = ((g * Gm).sum((-2, -1)) / s2).tolist()  # model: 1 + noise
                row["g_cos2_pred"] = cos2_pred(s2, rtrS, 1.0, 1.0, gSg)
                row["nest_level_meas"] = (arms["real_nest"] ** 2).sum((-2, -1)).mean().item()
                row["nest_level_pred"] = a_n ** 2 * s2 + b2_n * rtrS
                row["nest_cos2_meas"] = cross_cos2(arms["real_nest"], G1, G2).mean().item()
                row["nest_cos2_pred"] = cos2_pred(s2, rtrS, a_n, b2_n, gSg)
            # ---- task 3: candidates on each momentum arm
            gen = torch.Generator(device=dev).manual_seed(1000 + 2 * i + (side == "B"))
            Gs = torch.randn(a.nsyn, r, d, dtype=dt, device=dev, generator=gen)
            GS = Gs @ sp["Sigma_half"]
            # measured signal coefficient of the recorded momenta (model: a_e = 1): mean over the window of <m, ḡ> / ‖ḡ‖²
            a_meas = max(sum(row["alpha_by_off"]) / len(win), 0.0)
            row["a_meas"] = a_meas
            arms.update(syn_T=Gs @ Th, syn_noise=GS, syn_ema=a_e * gbar + b2_e ** 0.5 * GS,
                        syn_nest=a_n * gbar + b2_n ** 0.5 * GS, syn_meas=a_meas * gbar + b2_e ** 0.5 * GS)
            del Gs, GS
            refs_real = dense_step(Ms, Tis)
            forms = {}
            for geom, W in (("fro", None), ("T", Tt)):
                fm, zb, not_pd, _, _ = candidate_forms(Tt, D, U, K, Ms, refs_real, W=W)
                forms[geom] = fm
                row[f"zgrid_{geom}"], row[f"not_pd_{geom}"] = zb, not_pd
            cands = list(forms["fro"])
            errs = {}
            for an, X in arms.items():
                R = dense_step(X, Tis)
                errs[an] = {geom: {n: cos_err(lowrank_step(X, *forms[geom][n]), R, W).mean().item() for n in cands}
                            for geom, W in (("fro", None), ("T", Tt))}
            row["errs"] = errs
            cmp = {}
            for an in arms:
                if an == "real":
                    continue
                cmp[an] = {}
                for geom in ("fro", "T"):
                    e_r, e_s = errs["real"][geom], errs[an][geom]
                    cmp[an][geom] = dict(rho=spearman([e_r[n] for n in cands], [e_s[n] for n in cands]),
                                         mad=sum(abs(e_s[n] - e_r[n]) for n in cands) / len(cands),
                                         bias=sum(e_s[n] - e_r[n] for n in cands) / len(cands),
                                         best=min(cands, key=e_s.get), best_real=min(cands, key=e_r.get))
            row["cmp"] = cmp
            # surrogates (T geometry), noise-only C = r T̃ vs signal + noise C = a² ḡᵀḡ + b² r Σ (EMA and Nesterov)
            C_e = a_e ** 2 * gbar.mT @ gbar + b2_e * r * sp["Sigma"]
            C_n = a_n ** 2 * gbar.mT @ gbar + b2_n * r * sp["Sigma"]
            sur = {n: dict(J_Tw=surrogate_jt(Tt, *forms["T"][n]),
                           J_Tw_ema=surrogate_jt_signal(Tt, *forms["T"][n], C_e),
                           J_Tw_nest=surrogate_jt_signal(Tt, *forms["T"][n], C_n)) for n in cands}
            row["surrogate"] = sur
            row["surrogate_rho"] = {k_: spearman([sur[n][k_] for n in cands], [errs[arm]["T"][n] for n in cands])
                                    for k_, arm in (("J_Tw", "real"), ("J_Tw_ema", "real"), ("J_Tw_nest", "real"))}
            row["sec"] = round(time.time() - ts, 1)
            rows.append(row)
            print(json.dumps(dict(layer=L, module=mod, side=side, d=d, rho_g=round(sp["rho_g"], 4),
                                  cos2=(round(row["cos2_meas"], 3), round(row["cos2_pred"], 3)),
                                  span=(round(row["span_meas"], 3), round(row["span_pred"], 3)),
                                  level=round(row["level_meas"] / row["level_pred"], 3),
                                  rho={an: (round(c["fro"]["rho"], 2), round(c["T"]["rho"], 2)) for an, c in cmp.items()},
                                  sec=row["sec"])), flush=True)
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            json.dump(dict(moms=a.moms, acc=a.acc, beta1=BETA1, nsyn=a.nsyn, every1=a.every1, window=win,
                           coeffs=dict(ema=(a_e, b2_e), nesterov=(a_n, b2_n)), rows=rows), open(a.out, "w"), indent=1)
    print(f"MOMENTUM_SIGNAL_OK rows {len(rows)} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
