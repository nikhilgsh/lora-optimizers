"""Tables from a dimuon_cond_onestep.py result JSON (joint step per direction x pair weighting; per-pair medians).
Usage: python scripts/diag/dimuon_cond_onestep_summary.py <result.json> [more.json ...] [--merge_out merged.json]
Several JSONs (direction shards of one configuration) are merged: joint rows by (direction, norm), first file wins;
per-pair rows by direction, preferring rows that carry the per-pair GN form h. The shards must share ckpt and data
arguments (asserted).
"""
import json
import statistics
import sys


SAME = ("ckpt", "n_g", "n_loss", "n_ctx", "micro_batch", "data_offset", "grid", "outlier_frac", "precision")


def merge(paths):
    ds = [json.load(open(p)) for p in paths]
    out = dict(ds[0])
    for d in ds[1:]:
        for k in SAME:
            assert d["args"][k] == out["args"][k], (k, d["args"][k], out["args"][k])
    seen = {(r["direction"], r["norm"]) for r in out["joint"]}
    out["joint"] = list(out["joint"])
    out["per_pair"] = dict(out["per_pair"])
    out["sources"] = list(paths)
    for d in ds[1:]:
        out["joint"] += [r for r in d["joint"] if (r["direction"], r["norm"]) not in seen]
        seen |= {(r["direction"], r["norm"]) for r in d["joint"]}
        for k, rows in d["per_pair"].items():
            if k not in out["per_pair"] or ("h" in rows[0] and "h" not in out["per_pair"][k][0]):
                out["per_pair"][k] = rows
        if out.get("fresh") is None:
            out["fresh"] = d.get("fresh")
    return out


def main(*argv):
    argv = list(argv)
    mo = None
    if "--merge_out" in argv:
        i = argv.index("--merge_out")
        mo = argv[i + 1]
        del argv[i:i + 2]
    d = merge(argv)
    if mo:
        json.dump(d, open(mo, "w"), indent=1)
    print(f"L0={d['L0']:.6f} repeat={d['L0_repeat']:.6f} end={d['L0_end']:.6f} fresh={d.get('fresh')} sec={d['sec']}")
    hdr = ("dir", "norm", "a=g1", "g1_h1", "g1_h2", "c=h", "h_h1", "h_h2", "b", "g1²/2h", "g1²/2heff", "LS best", "LS fit",
           "g1out%", "hoo%", "hbb%", "2hob%", "n2out")
    print(" | ".join(hdr))
    for r in d["joint"]:
        q = r["ls_quadfit"]
        print(" | ".join([r["direction"], r["norm"]] + [f"{x:.3e}" if isinstance(x, float) else str(x) for x in (
            r["g1"], r["g1_h1"], r["g1_h2"], r["c"], r["h_ctx_half1"], r["h_ctx_half2"], r["b"], r["pred_gn"],
            r["pred_eff"], -r["ls_best_dL"], (-q["dL_star"] if q["dL_star"] is not None else None))]
            + [f"{100 * r[k]:.1f}" for k in ("share_g1_out", "share_h_oo", "share_h_bb", "share_h_2ob")]
            + [f"{r['n2_out']:.4f}"]))
    print("\nline search (t, measured dL, quadratic prediction from the line-search batches' gradient):")
    for r in d["joint"]:
        print(r["direction"], r["norm"], " ".join(f"({float(t):.3f},{v:.2e},{r['ls_pred_curve'][t]:.2e})"
                                                  for t, v in r["ls_curve"].items()))
    print("\nper pair (medians over pairs; pair-weighting invariant): a, c, g1²/2h, frac g1>0, frac_g1_out, n2_out/n2")
    for k, rows in d["per_pair"].items():
        med = lambda f: statistics.median([f(r) for r in rows if "h" in r] or [float("nan")])
        print(k, f"a={statistics.median(r['a'] for r in rows):.3e}",
              f"c={med(lambda r: r['c']):.3e}", f"pred={med(lambda r: r['pred_gn'] or 0):.3e}",
              f"sum_pred={sum((r.get('pred_gn') or 0) for r in rows):.3e}",
              f"frac_g1>0={sum(r['g1'] > 0 for r in rows) / len(rows):.2f}",
              f"g1out/g1={statistics.median(r['g1_out'] / r['g1'] for r in rows):.3f}",
              f"n2out/n2={statistics.median(r['n2_out'] / r['n2'] for r in rows):.4f}")





def kfac_tables(paths):
    """Compact tables for the fixed-slice K-FAC / r-side / noise shards (pair weighting)."""
    rows, noise = {}, {}
    L0s = set()
    for p in paths:
        d = json.load(open(p))
        L0s.add(round(d["L0"], 9))
        for r in d["joint"]:
            rows[r["direction"]] = r
        noise.update(d.get("noise") or {})
    print(f"L0 over shards: {sorted(L0s)}")
    print("direction | a | c | g1²/2h | LS best (pred from LS grad) | g1 out% | h oo/bb/2ob %")
    for k, r in rows.items():
        print(f"{k} | {r['g1']:.3e} | {r['c']:.3e} | {r['pred_gn']:.3e} | {-r['ls_best_dL']:.3e} ({r['pred_ls_eff']:.3e}) | "
              f"{100 * r['share_g1_out']:.1f} | {100 * r['share_h_oo']:.1f}/{100 * r['share_h_bb']:.1f}/{100 * r['share_h_2ob']:.1f}")
    print("\nnoise: direction | signal frac | g1 | h_signal | h_noise (halves) | c_noise | c_signal | noise oo/bb/2ob % | η* | -ΔL(η*)")
    for k, v in noise.items():
        sh = v["h_noise_shares"]
        print(f"{k} | {v['signal_fraction']:.3f} | {v['g1']:.3e} | {v['h_signal']:.3e} | {v['h_noise']:.3e} "
              f"({v['h_noise_halves'][0]:.3e}, {v['h_noise_halves'][1]:.3e}) | {v['c_noise']:.3e} | "
              f"{(v['c_signal'] or float('nan')):.3e} | {100 * sh['oo']:.1f}/{100 * sh['bb']:.1f}/{100 * sh['two_ob']:.1f} | "
              f"{v['eta_star']:.3e} | {-v['dL_star']:.3e}")



def snr_table(paths):
    """SNR-weighted d-side test: one row per direction (evaluation draws), -ΔL* at B = 16 and extrapolated to B = 64,
    128 via h_noise * 16 / B; for SNR rows the B-specific direction (f recomputed with s * B / 16) is used."""
    noise = {}
    for p in paths:
        noise.update(json.load(open(p)).get("noise") or {})
    dl = lambda v, B: v["g1"] ** 2 / (2 * (v["h_signal"] + v["h_noise"] * 16 / B))
    mu = noise.get("muon")
    print("direction | sig | g1 | h_sig | h_noise (halves) | η* | -ΔL*(16) | /muon | -ΔL*(64) | -ΔL*(128)")
    for k, v in noise.items():
        if "_B64" in k or "_B128" in k:
            continue
        r64 = noise.get(k + "_B64", v)
        r128 = noise.get(k + "_B128", v)
        print(f"{k} | {v['signal_fraction']:.4f} | {v['g1']:.3e} | {v['h_signal']:.3e} | {v['h_noise']:.3e} "
              f"({v['h_noise_halves'][0]:.3e}, {v['h_noise_halves'][1]:.3e}) | {v['eta_star']:.3f} | {dl(v, 16):.3e} | "
              f"{(dl(v, 16) / dl(mu, 16)) if mu else float('nan'):.3f} | {dl(r64, 64):.3e} | {dl(r128, 128):.3e}")



def gram_stats(r, w=None, u=None, B=16):
    """Noise-test quantities from a Gram row (E, H, Gb) with draw weights w (K) and batch weights u (nb);
    w = u = 1 is the point estimate. Returns dict(sig, g1, h_sig, h_noise, eta, dL) with dL = -ΔL*(B) =
    g1² / (2 (h_sig + h_noise 16 / B))."""
    import numpy as np
    E, H, Gb = (np.asarray(r[k]) for k in ("E", "H", "Gb"))
    K, nb = E.shape[0], Gb.shape[0]
    w = np.ones(K) if w is None else w
    u = np.ones(nb) if u is None else u
    g1 = (u / nb) @ Gb @ (w / K)
    hm, em = w @ H @ w / K ** 2, w @ E @ w / K ** 2
    hn = (w @ np.diag(H) - K * hm) / (K - 1)
    en = (w @ np.diag(E) - K * em) / (K - 1)
    hs = hm - hn / K
    htot = hs + hn * 16 / B
    return dict(sig=(em - en / K) / (w @ np.diag(E) / K), g1=g1, h_sig=hs, h_noise=hn, eta=g1 / htot,
                dL=g1 * g1 / (2 * htot), hn_halves=None)


def snr_boot_table(paths, n_boot=2000, seed=0):
    """Paired bootstrap (draws resampled jointly across rows; held-out batches likewise) of -ΔL* and its ratio to
    muon and dimuon, B = 16 and the linear-noise extrapolation to B = 64, 128 (SNR rows use their B-specific f)."""
    import numpy as np
    rows = {}
    for p in paths:
        for k, v in (json.load(open(p)).get("noise") or {}).items():
            if v.get("gram"):
                rows[k] = v
    K = len(rows["muon"]["E"])
    nb = len(rows["muon"]["Gb"])
    rng = np.random.default_rng(seed)
    W = [rng.multinomial(K, np.ones(K) / K).astype(float) for _ in range(n_boot)]
    U = [rng.multinomial(nb, np.ones(nb) / nb).astype(float) for _ in range(n_boot)]
    base = [k for k in rows if "_B64" not in k and "_B128" not in k]

    def at(k, B):
        kk = f"{k}_B{B}" if B != 16 and f"{k}_B{B}" in rows else k
        return rows[kk]
    out = {}
    for B in (16, 64, 128):
        pt = {k: gram_stats(at(k, B), B=B) for k in base}
        bs = {k: np.array([gram_stats(at(k, B), w, u, B)["dL"] for w, u in zip(W, U)]) for k in base}
        for k in base:
            rec = dict(point=pt[k], dL=pt[k]["dL"])
            for ref in ("muon", "dimuon"):
                rat = bs[k] / bs[ref]
                rec[f"ratio_{ref}"] = pt[k]["dL"] / pt[ref]["dL"]
                rec[f"ci_{ref}"] = [float(np.percentile(rat, 2.5)), float(np.percentile(rat, 97.5))]
            rec["ci_dL"] = [float(np.percentile(bs[k], 2.5)), float(np.percentile(bs[k], 97.5))]
            out.setdefault(k, {})[B] = rec
    print(f"paired bootstrap: {n_boot} resamples of the {K} evaluation draws and the {nb} held-out batches")
    for B in (16, 64, 128):
        print(f"\nB = {B}" + ("" if B == 16 else " (linear-noise extrapolation h_noise 16/B; SNR rows with f from s B/16)"))
        print("row | sig | g1 | h_sig | h_noise | η* | -ΔL* [95% CI] | ÷muon [CI] | ÷dimuon [CI]")
        for k in base:
            r = out[k][B]
            p = r["point"]
            print(f"{k} | {p['sig']:.4f} | {p['g1']:.3e} | {p['h_sig']:.3e} | {p['h_noise']:.3e} | {p['eta']:.3f} | "
                  f"{r['dL']:.3e} [{r['ci_dL'][0]:.3e}, {r['ci_dL'][1]:.3e}] | {r['ratio_muon']:.3f} "
                  f"[{r['ci_muon'][0]:.3f}, {r['ci_muon'][1]:.3f}] | {r['ratio_dimuon']:.3f} "
                  f"[{r['ci_dimuon'][0]:.3f}, {r['ci_dimuon'][1]:.3f}]")
    return out



def snr_rel_table(paths, N=1024):
    """even/odd split-half Spearman of the N-draw SNR estimate (each half N/2 draws), median over layers per module
    type, side and basis; Spearman-Brown projection to the full N: R_N = 2 r / (1 + r)."""
    types = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    rel = {}
    for p in paths:
        for r in json.load(open(p)).get("snr_rel") or []:
            rel[(r["i"], r["side"], r["basis"])] = r
    print(f"\nSNR reliability at N = {N}: even/odd halves ({N // 2} draws each), median over layers")
    print("module/side/basis | split-half r | Spearman-Brown R_N | frac s=0")
    out = {}
    for t in types:
        for side in "AB":
            for basis in ("eig", "coord"):
                xs = [v for (i, sd, b), v in rel.items() if types[i % 7] == t and sd == side and b == basis]
                if not xs:
                    continue
                r = statistics.median(x["spearman_even_odd"] for x in xs)
                fz = statistics.median(x["frac_zero"] for x in xs)
                out[f"{t}/{side}/{basis}"] = dict(r_half=r, R_N=2 * r / (1 + r), frac_zero=fz, n=len(xs))
                print(f"{t}/{side}/{basis} | {r:.3f} | {2 * r / (1 + r):.3f} | {fz:.3f}")
    return out



def multi_b_table(spec, n_boot=2000, seed=0, refs=("dimuon", "d_only", "muon")):
    """spec: {B: [gram result files evaluated on draws taken AT batch B]} (no 16/B scaling). For each B, paired
    bootstrap (the 16 draws and the 64 ḡ batches resampled jointly across rows) of -ΔL*(row) / -ΔL*(ref). Also the
    outlier share of h_noise (point) for rows run with --gram_split."""
    import numpy as np
    out = {}
    for B, paths in spec.items():
        rows = {}
        for p in paths:
            rows.update({k: v for k, v in (json.load(open(p)).get("noise") or {}).items() if v.get("gram")})
        K, nb = len(next(iter(rows.values()))["E"]), len(next(iter(rows.values()))["Gb"])
        rng = np.random.default_rng(seed)
        W = [rng.multinomial(K, np.ones(K) / K).astype(float) for _ in range(n_boot)]
        U = [rng.multinomial(nb, np.ones(nb) / nb).astype(float) for _ in range(n_boot)]
        bs = {k: np.array([gram_stats(v, w, u)["dL"] for w, u in zip(W, U)]) for k, v in rows.items()}
        for k, v in rows.items():
            pt = gram_stats(v)
            rec = dict(dL=pt["dL"], g1=pt["g1"], h_sig=pt["h_sig"], h_noise=pt["h_noise"], sig=pt["sig"], eta=pt["eta"])
            if "H_oo" in v:
                Hn = lambda M: (np.trace(np.asarray(M)) - np.asarray(M).sum() / K) / (K - 1)
                hn_full = Hn(v["H"])
                rec["noise_share_oo"] = Hn(v["H_oo"]) / hn_full
                rec["noise_share_2ob"] = 2 * Hn(v["H_ob"]) / hn_full
            for ref in refs:
                if ref in rows:
                    rat = bs[k] / bs[ref]
                    rec[f"r_{ref}"] = pt["dL"] / gram_stats(rows[ref])["dL"]
                    rec[f"ci_{ref}"] = [float(np.percentile(rat, 2.5)), float(np.percentile(rat, 97.5))]
            out.setdefault(k, {})[B] = rec
    Bs = list(spec)
    print("row | " + " | ".join(f"B={B}: -ΔL*, ÷dimuon [CI], ÷d_only [CI], ÷muon" for B in Bs) + " | noise oo share")
    for k in out:
        cells = []
        for B in Bs:
            r = out[k].get(B)
            if r is None:
                cells.append("-")
                continue
            f = lambda ref: (f"{r[f'r_{ref}']:.3f} [{r[f'ci_{ref}'][0]:.3f}, {r[f'ci_{ref}'][1]:.3f}]"
                             if f"r_{ref}" in r else "-")
            cells.append(f"{r['dL']:.3e}, {f('dimuon')}, {f('d_only')}, "
                         + (f"{r['r_muon']:.3f}" if "r_muon" in r else "-"))
        sh = next((out[k][B].get("noise_share_oo") for B in Bs if B in out[k] and "noise_share_oo" in out[k][B]), None)
        print(f"{k} | " + " | ".join(cells) + f" | {'' if sh is None else f'{sh:.3f}'}")
    return out


if __name__ == "__main__":
    if sys.argv[1] == "--multib":
        # --multib --out=<json> 16=<f1,f2,...> 64=<...> 128=<...>
        spec = {int(x.split("=")[0]): x.split("=", 1)[1].split(",") for x in sys.argv[2:] if not x.startswith("--out=")}
        res = multi_b_table(spec)
        o = [x for x in sys.argv[2:] if x.startswith("--out=")]
        if o:
            json.dump(res, open(o[0][6:], "w"), indent=1, default=float)
    elif sys.argv[1] == "--snrrel":
        snr_rel_table(sys.argv[2:])
    elif sys.argv[1] == "--snrboot":
        res = snr_boot_table([x for x in sys.argv[2:] if not x.startswith("--out=")])
        outp = [x for x in sys.argv[2:] if x.startswith("--out=")]
        if outp:
            json.dump(res, open(outp[0][6:], "w"), indent=1, default=float)
    elif sys.argv[1] == "--snr":
        snr_table(sys.argv[2:])
    elif sys.argv[1] == "--kfac":
        kfac_tables(sys.argv[2:])
    else:
        main(*sys.argv[1:])
