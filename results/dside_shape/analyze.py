"""CPU analysis of results/dside_shape/step{N}.pt: where does the full-Phi D-step reshape D vs polon's diagonal.
Per member (one LoRA pair's side), d coordinates:
  D_phi = oiD;  D_pol = rdinv(q)^-2 (variant A: q/q_max + delta);  r = centred log(D_phi / D_pol)
  N_jj = l(1-u_j) + sum_i K_i U_ji^2;  u_j = sum_i U_ji^2;  kappa_j = sum_i K_i U_ji^2 / l
  R_jj = (1-u_j)/l + sum_i U_ji^2 / K_i  (R = N^-1);  Y_jj = R_jj / D_j
Medians over members within (side, d)."""
import collections, json, sys
import numpy as np
import torch

DIR = "/mnt/home/nghosh/lora/results/dside_shape"


def cen(x):
    return x - x.mean(-1, keepdim=True)


def corr(a, b):
    a, b = cen(a), cen(b)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-30)


def rank(x):
    return x.argsort(-1).argsort(-1).double()


def member_stats(st, delta, variant):
    D = st["oiD"].double(); m = st["oim"].double(); q = st["q"].double()
    U = st["oiU"].double(); K = st["oiK"].double(); l = st["oil"].double()
    on = (D.amax(-1) > 0) & (st["oion"] > 0)
    qmax = q.amax(-1, keepdim=True)
    Dpol = (q / qmax + delta) if variant != "B" else (q + delta * qmax)
    U2 = U.square()
    u = U2.sum(-1)
    kl = (U2 * K.unsqueeze(1)).sum(-1)
    N = l.unsqueeze(-1) * (1 - u).clamp_min(0) + kl
    kap = kl / l.unsqueeze(-1)
    Rd = (1 - u).clamp_min(0) / l.unsqueeze(-1) + (U2 / K.unsqueeze(1)).sum(-1)
    lD, lDp, lq, lN = D.log(), Dpol.log(), q.clamp_min(1e-300).log(), N.log()
    r = cen(lD - lDp)
    absr = r.abs()
    d = D.shape[-1]
    order = kap.argsort(-1, descending=True)
    rs = absr.gather(-1, order)
    rr = r.gather(-1, order)
    t1, t10 = max(1, d // 100), max(1, d // 10)
    # step scale: Y_phi / Y_pol = D_pol / D_phi, centred in log (cw_merged_fro removes the side scale)
    lY_phi, lY_pol = (Rd / D).log(), (Rd / Dpol).log()
    dY = cen(lY_phi - lY_pol)              # = -r
    out = {
        "rms_r": r.square().mean(-1).sqrt(),
        # decomposition r = a - b: a = cen log(m/q) (running-diagonal mismatch), b = cen log N (model diagonal)
        "rms_a_logm_q": cen(m.clamp_min(1e-300).log() - lq).square().mean(-1).sqrt(),
        "rms_b_logN": cen(lN).square().mean(-1).sqrt(),
        "corr_r_a": corr(r, m.clamp_min(1e-300).log() - lq),
        "corr_a_b": corr(m.clamp_min(1e-300).log() - lq, lN),
        "corr_a_logq": corr(m.clamp_min(1e-300).log() - lq, lq),
        "corr_b_logq": corr(lN, lq),
        "corr_r_mlogN": corr(r, -lN),
        "rms_resid_r_plus_logN": cen(r + lN).square().mean(-1).sqrt(),
        "corr_r_u": corr(r, u), "spear_r_u": corr(rank(r), rank(u)),
        "corr_r_logNl": corr(r, (N / l.unsqueeze(-1)).log()),
        "corr_r_log1pkap": corr(r, (1 + kap).log()),
        "spear_r_kap": corr(rank(r), rank(kap)),
        "frac_absr_top1_kap": rs[..., :t1].sum(-1) / absr.sum(-1),
        "frac_absr_top10_kap": rs[..., :t10].sum(-1) / absr.sum(-1),
        "mean_r_top1_kap": rr[..., :t1].mean(-1), "mean_r_top10_kap": rr[..., :t10].mean(-1),
        "mean_r_bot50_kap": rr[..., d // 2:].mean(-1),
        "r_p01": r.quantile(0.01, dim=-1), "r_p99": r.quantile(0.99, dim=-1),
        "kap_med": kap.median(-1).values, "kap_p99": kap.quantile(0.99, dim=-1), "kap_max": kap.amax(-1),
        "u_med": u.median(-1).values, "u_p99": u.quantile(0.99, dim=-1),
        "K_max_over_l": (K / l.unsqueeze(-1)).amax(-1),
        "dY_p99": dY.quantile(0.99, dim=-1), "dY_p01": dY.quantile(0.01, dim=-1),
        "dY_top1_kap": dY.gather(-1, order)[..., :t1].mean(-1),
        "NR_med": (N * Rd).median(-1).values, "NR_p99": (N * Rd).quantile(0.99, dim=-1),
        "corr_logDphi_logq": corr(lD, lq), "corr_logDpol_logq": corr(lDp, lq),
        "slope_logDphi_on_logq": (cen(lD) * cen(lq)).sum(-1) / cen(lq).square().sum(-1),
        "frac_guard_phi": (D <= D.amax(-1, keepdim=True) * delta * 1.0001).double().mean(-1),
    }
    return {k: v[on] for k, v in out.items()}, int(on.sum()), int(on.numel()), d


def main(steps):
    res = {}
    for s in steps:
        rec = torch.load(f"{DIR}/step{s}.pt", map_location="cpu", weights_only=False)
        groups = collections.defaultdict(lambda: collections.defaultdict(list))
        counts = collections.Counter(); total = collections.Counter()
        for name, st in rec["stores"].items():
            side = name[-1]
            o, n_on, n, d = member_stats(st, rec["delta"] if rec["rdinv_delta"] is None else rec["rdinv_delta"],
                                         rec["rdinv_variant"])
            counts[(side, d)] += n_on; total[(side, d)] += n
            for k, v in o.items():
                groups[(side, d)][k].append(v)
        res[s] = {f"{sd}{d}": dict({k: float(torch.cat(v).median()) for k, v in g.items()},
                                   n_on=counts[(sd, d)], n=total[(sd, d)])
                  for (sd, d), g in sorted(groups.items())}
    json.dump(res, open(f"{DIR}/analysis.json", "w"), indent=1)
    keys = list(next(iter(next(iter(res.values())).values())).keys())
    for s, g in res.items():
        print(f"== step {s}")
        cols = list(g)
        print(f"{'stat':28s}" + "".join(f"{c:>10s}" for c in cols))
        for k in keys:
            print(f"{k:28s}" + "".join(f"{g[c][k]:10.3g}" for c in cols))


if __name__ == "__main__":
    main([int(x) for x in (sys.argv[1:] or ["100", "200", "400"])])
