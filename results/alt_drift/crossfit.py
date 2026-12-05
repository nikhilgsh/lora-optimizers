"""Cross-fit of the two d-side fixed points: fit (D, U, K, ℓ) on one half of the data, score on the other.
FPs (fa_fixed.py): Φ/FA (D = T_jj / N_jj, N = PPCA_k(C(D))) and cand (D = diag T, PPCA_k of corr T).
Held out, at the fit (D, U): K_i^ho = u_iᵀ C_ho u_i, ℓ^ho = (tr C_ho - Σ K^ho) / (d - k), C_ho = D^-1/2 T_ho D^-1/2.
Criterion (the note's (2)), profiled over the scale of Y and divided by d:
  φ(Y; T) = log(tr(Y T) / d) - (1/d) log det Y  (+1, dropped),   lower is better,
  tr(Y T) = (tr C - Σ u_iᵀ C u_i) / ℓ + Σ u_iᵀ C u_i / K_i,   log det Y = -Σ log D - (d - k) log ℓ - Σ log K.
Rows: "diag" = Y = diag(T_fit)^-1 (k = 0, the reference), the two FPs, and the tracker's own state.
modes:  ckpt <ckpt dir> <share dirs comma, 4> <out json> [stem ...]   fit {1,2} / score {3,4} and swapped
        dump <dump dir> <fit step> <score step> <out json> [tag ...]  fit T_fit (debiased EMA at the fit step), score on
            the later blocks only: E_s - β^(s-f) E_f with E = (1 - β^t) T_t (disjoint from the fit window)"""
import glob, json, math, os, re, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # bootstrap: sibling scratch module
import fa_fixed as F

DEV, DT = F.DEV, F.DT
BETA = 0.99


def quad(C, U):
    return (U * (C @ U)).sum(0)


def phi_crit(C, D, U, K, l):
    """φ of Y = D^-1/2 N^-1 D^-1/2 on T, given C = D^-1/2 T D^-1/2 (scale-profiled, per d)."""
    d, k = U.shape
    q = quad(C, U)
    tr = (C.diagonal().sum() - q.sum()) / l + (q / K).sum()
    ld = -D.log().sum() - (d - k) * torch.log(l) - K.log().sum()
    return (torch.log(tr / d) - ld / d).item()


def heldout(Tho, D, U, K, l):
    d, k = U.shape
    w = D.rsqrt()
    C = w[:, None] * Tho * w[None, :]
    Kh = quad(C, U)
    lh = (C.diagonal().sum() - Kh.sum()) / (d - k)
    r_in, r_ho = K / l, Kh / lh
    return {"in_max": r_in.max().item(), "in_min": r_in.min().item(), "ho_max": r_ho.max().item(),
            "ho_min": r_ho.min().item(), "phi_ho": phi_crit(C, D, U, K, l)}


def fit_both(Tf, Dw, Uw, iters):
    d, k = Uw.shape
    D, U, K, l, info = F.fa_fixed(Tf, Dw, Uw, iters, 1e-7)
    dT = Tf.diagonal().clone()
    w = dT.rsqrt()
    C = w[:, None] * Tf * w[None, :]
    if d <= 2048:
        Uc, Kc, lc = F.ppca_exact(C, k)
    else:
        Uc, Kc, lc, _, _ = F.ppca_iter(C, torch.linalg.qr(Uw)[0], 400)
    Kc, lc = F.clip(Kc, lc, d)
    return {"phi": (D, U, K, l), "cand": (dT, Uc, Kc, lc)}, info


def score(Tf, Tho, fits, trackers):
    d = Tf.shape[0]
    out = {}
    dT = Tf.diagonal()
    w = dT.rsqrt()
    Cd = w[:, None] * Tho * w[None, :]
    out["diag"] = {"phi_ho": (torch.log(Cd.diagonal().sum() / d) + dT.log().sum() / d).item()}
    for nm, st in list(fits.items()) + list(trackers.items()):
        out[nm] = heldout(Tho, *st)
    return out


def main():
    mode = sys.argv[1]
    iters = int(os.environ.get("FA_ITERS", "3000"))
    res = {}
    if mode == "ckpt":
        from lora_playground.checkpoint import read_checkpoint
        ck, tdirs, outp = sys.argv[2], sys.argv[3].split(","), sys.argv[4]
        stems = sys.argv[5:] or sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(tdirs[0], "L*.pt")))
        pstate = read_checkpoint(ck)["payload"]["pair_state"]
        for stem in stems:
            t0 = time.time()
            parts = [torch.load(os.path.join(td, stem + ".pt"), weights_only=False) for td in tdirs]
            name, side = parts[0]["name"], parts[0]["side"]
            def avg(ps):
                n = sum(sum(q["n_half"]) for q in ps)
                return (sum(q["emp_h0"].to(DEV, DT) * q["n_half"][0] + q["emp_h1"].to(DEV, DT) * q["n_half"][1]
                            for q in ps) / n), n
            A, nA = avg(parts[:2]); B, nB = avg(parts[2:])
            del parts
            L = int(re.search(r"layers\.(\d+)", name).group(1))
            st = pstate[7 * L + F.ORDER.index(name.split(".")[-1])]
            Ut = torch.linalg.qr(st[f"lroiU_{side}"].to(DEV, DT))[0]
            trk = {"tracker_phi": (st[f"lroiD_{side}"].to(DEV, DT), Ut, st[f"lroiK_{side}"].to(DEV, DT),
                                   st[f"lroil_{side}"].to(DEV, DT))}
            d, k = Ut.shape
            o = {"d": d, "k": k, "batches_per_half": [nA, nB], "rows_per_half_over_d": [nA * 256 / d, nB * 256 / d]}
            for tag, (Tf, Th) in (("fit12_score34", (A, B)), ("fit34_score12", (B, A))):
                fits, info = fit_both(Tf, trk["tracker_phi"][0], Ut, iters)
                o[tag] = score(Tf, Th, fits, trk)
                o[tag]["fa_info"] = {x: info[x] for x in ("iters", "fa_residual_maxlog", "n_guard")}
            res[stem] = o
            o["seconds"] = time.time() - t0
            print(stem, json.dumps({t: {m: {x: round(v, 4) for x, v in o[t][m].items()} for m in o[t]}
                                    for t in ("fit12_score34",)})[:900], f"{o['seconds']:.0f}s", flush=True)
            json.dump(res, open(outp, "w"), indent=1)
    else:
        dd, fs, ss, outp = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
        Tf_all, Ts_all = torch.load(os.path.join(dd, f"T_step{fs}.pt")), torch.load(os.path.join(dd, f"T_step{ss}.pt"))
        for tag in (sys.argv[6:] or sorted(Tf_all)):
            t0 = time.time()
            Tf = Tf_all[tag].to(DEV, DT)
            Ef, Es = (1 - BETA ** fs) * Tf, (1 - BETA ** ss) * Ts_all[tag].to(DEV, DT)
            Th = (Es - BETA ** (ss - fs) * Ef) / (1 - BETA ** (ss - fs))      # blocks fs+1..ss only, unit weight sum
            rec = torch.load(os.path.join(dd, f"step{fs}_{tag}.pt"))
            trk = {}
            for nm, key in (("tracker_phi", "sh"), ("tracker_cand", "main")):
                R = rec[key]
                trk[nm] = (R["Dinv"].to(DEV, DT) ** -2, R["U"].to(DEV, DT), R["K"].to(DEV, DT), R["l"].to(DEV, DT))
            d, k = trk["tracker_phi"][1].shape
            fits, info = fit_both(Tf, trk["tracker_phi"][0], trk["tracker_phi"][1], iters)
            o = {"d": d, "k": k, "score_blocks": ss - fs, "score_rows_over_d": (ss - fs) * 256 / d,
                 "fit_eff_rows_over_d": 256 / (1 - BETA) / d,
                 "fit_f_score_later": score(Tf, Th, fits, trk), "fa_info": {x: info[x] for x in ("iters", "fa_residual_maxlog", "n_guard")}}
            o["seconds"] = time.time() - t0
            res[f"{tag}@{fs}->{ss}"] = o
            print(tag, json.dumps({m: {x: round(v, 4) for x, v in o["fit_f_score_later"][m].items()}
                                   for m in o["fit_f_score_later"]})[:900], f"{o['seconds']:.0f}s", flush=True)
            json.dump(res, open(outp, "w"), indent=1)


if __name__ == "__main__":
    main()
