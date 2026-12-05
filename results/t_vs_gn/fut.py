"""Future-drift gain of the two d-side metrics built at t0, on the long_cand run (candidate steps, Φ shadow).
At t0: Y_cand = Dc^-1/2 N_cand^-1 Dc^-1/2 (main rule's U, K, ℓ; Dc = (q + δ q_max)/q_max, the candidate's `_rdinv`
diagonal of polon's Q / P), Y_Φ = oiD^-1/2 N_Φ^-1 oiD^-1/2 (shadow rule "sh": lrshoi{U,K,l,D}); Cd_raw(t0) = E ξᵀξ
from the t0 batches. For a drift source t (t0 itself = baseline, or t1 > t0), with Ḡ1, Ḡ2 = the two 50-batch shares:
  ρ(t) = tr(Ḡ1 Y Ḡ2ᵀ) / (ν tr(Y Cd_raw(t0)))      (Prop. 5's row SNR, summed over rows, with that drift)
  split by each rule's OWN tracked span: Y = Y_U + Y_⊥, Y_U = D^-1/2 U K^-1 Uᵀ D^-1/2, Y_⊥ = D^-1/2 ℓ^-1 (I-UUᵀ) D^-1/2;
  ρ_span = tr(Ḡ1 Y_U Ḡ2ᵀ)/(ν tr(Y_U Cd_raw)), ρ_comp likewise.
  alignment: Δ = X(t1) - X(t0) per factor (rows); cos = -tr(Δ Ḡ(t0)ᵀ) / sqrt(tr(Δ Y^-1 Δᵀ) tr(Ḡ1(t0) Y Ḡ2(t0)ᵀ)), the
  cosine in the metric Y^-1 between Δ and the rule's linearised t0 step -Ḡ(t0) Y.
Rows: A side = A (r x d_in), B side = Bᵀ (r x d_out).  If the checkpoint has no shadow (test mode), Φ = main rule with oiD.
usage: python fut.py <t0 ckpt dir> <t0 share dirs (2, comma)> <out json> [<t1>:<t1 ckpt dir>:<t1 share dirs (2, comma)> ...]"""
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: helpers
from jfun import DELTA, NU, ORDER, dev, moments  # noqa: E402
from jfun_bar import load  # noqa: E402
from t_vs_gn import adapter_factors  # noqa: E402

from lora_playground.checkpoint import read_checkpoint  # noqa: E402


def rule_state(st, s, rule, d):
    if rule == "phi":
        pre = "lrsh" if f"lrshoiU_{s}" in st else "lr"
        U = st[f"{pre}oiU_{s}"]; K = st[f"{pre}oiK_{s}"]; l = st[f"{pre}oil_{s}"]; D = st[f"{pre}oiD_{s}"]
    else:
        U, K, l = st[f"lroiU_{s}"], st[f"lroiK_{s}"], st[f"lroil_{s}"]
        q = st["Q" if s == "A" else "P"].to(torch.float64)
        D = (q + DELTA * q.max()) / q.max()
    U = torch.linalg.qr(U.to(dev, torch.float64))[0]
    K, l, D = K.to(dev, torch.float64), l.to(dev, torch.float64), D.to(dev, torch.float64)
    assert (D > 0).all() and (K > 0).all() and l > 0, (rule, s)
    Di, Dh = D.rsqrt(), D.sqrt()
    I = torch.eye(d, dtype=torch.float64, device=dev)
    YU = Di[:, None] * ((U / K) @ U.T) * Di[None, :]
    Yp = Di[:, None] * ((I - U @ U.T) / l) * Di[None, :]
    Yinv = Dh[:, None] * (l * (I - U @ U.T) + (U * K) @ U.T) * Dh[None, :]
    return YU, Yp, Yinv


def factors(ckpt):
    return {n: (B.double().to(dev), A.double().to(dev))
            for n, (B, A) in adapter_factors(read_checkpoint(ckpt, adapter_in_memory=True)["adapter"]).items()}


def rows_of(fac, n, s):
    B, A = fac[n]
    return A if s == "A" else B.T


def main():
    ck0, sh0, outp = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
    t1s = [a.split(":") for a in sys.argv[4:]]
    ck = read_checkpoint(ck0); ps_all = ck["payload"]["pair_state"]; t0 = ck["meta"]["step"]
    f0 = factors(ck0)
    f1 = {t: factors(c) for t, c, _ in t1s}
    stems = sorted(s[:-3] for s in os.listdir(sh0[0]) if s.startswith("L"))
    stems.sort(key=lambda t: (int(t.split("_")[0][1:]) not in (3, 11) or not any(k in t for k in ("q_proj", "v_proj")), t))
    res = []
    for stem in stems:
        P0, (name, side, r) = load(sh0, stem)
        d = P0[0]["sG"].shape[1]
        n0 = sum(p["n"] for p in P0); G0 = moments(P0, 0)[0]
        Cd_raw = (sum(p["sGtG"] for p in P0) / n0 - G0.T @ G0) * n0 / (n0 - 1)
        L = int(re.search(r"layers\.(\d+)", name).group(1)); st = ps_all[7 * L + ORDER.index(name.split(".")[-1])]
        srcs = [(t0, P0)] + [(int(t), load(dirs.split(","), stem)[0]) for t, _, dirs in t1s]
        row = {"name": name, "side": side, "d": d, "t0": t0, "rules": {}}
        X0 = rows_of(f0, name, side)
        for rule in ("phi", "cand"):
            YU, Yp, Yinv = rule_state(st, side, rule, d)
            Y = YU + Yp
            den = {k: NU * (M * Cd_raw).sum().item() for k, M in (("all", Y), ("span", YU), ("comp", Yp))}
            out = {}
            G01, G02 = moments(P0[:1], 0)[0], moments(P0[1:], 0)[0]
            sig0 = (G01 @ Y @ G02.T).trace().item()
            for t, P in srcs:
                G1, G2 = moments(P[:1], 0)[0], moments(P[1:], 0)[0]
                o = {f"rho_{k}": (G1 @ M @ G2.T).trace().item() / den[k] for k, M in (("all", Y), ("span", YU), ("comp", Yp))}
                o["span_share_signal"] = (G1 @ YU @ G2.T).trace().item() / (G1 @ Y @ G2.T).trace().item()
                if t != t0:
                    Dl = rows_of(f1[str(t)], name, side) - X0
                    o["cos_disp_vs_t0step"] = (-(Dl * G0).sum() / ((Dl @ Yinv * Dl).sum().sqrt() * max(sig0, 1e-300) ** 0.5)).item()
                out[str(t)] = o
            row["rules"][rule] = out
            del YU, Yp, Yinv, Y
        res.append(row)
        R = row["rules"]
        print(f"== {stem} " + " | ".join(f"t={t}: rho phi {R['phi'][t]['rho_all']:.4f} cand {R['cand'][t]['rho_all']:.4f} "
                                         f"(span {R['phi'][t]['rho_span']:.3f}/{R['cand'][t]['rho_span']:.3f}, comp "
                                         f"{R['phi'][t]['rho_comp']:.4f}/{R['cand'][t]['rho_comp']:.4f})"
                                         + (f" cos {R['phi'][t]['cos_disp_vs_t0step']:.3f}/{R['cand'][t]['cos_disp_vs_t0step']:.3f}"
                                            if 'cos_disp_vs_t0step' in R['phi'][t] else "") for t in R["phi"]), flush=True)
        json.dump(res, open(outp, "w"), indent=1)
        torch.cuda.empty_cache()
    print("FUT_OK", len(res))


if __name__ == "__main__":
    main()
