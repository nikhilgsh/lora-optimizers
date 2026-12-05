"""Model the M2+M3p final-loss residual e = pred - actual as a shared part plus a shape part.

    e ~ delta(log T, log peak S, log r) + g(shape features)

delta: polynomial of total degree 1 or 2 (lora_playground.s_loss_model.delta_design); GP check: delta replaced by
a GP on (log peak S, log r) with kernel C * RBF(2 length scales) + White, fitted to e - g with g from the
polynomial fit. g: linear in <= 3 of SHAPE_FEATURES (s_loss_model.shape_covariates), standardized.
Both parts are fitted jointly by least squares on the TRAIN runs (complete; s_loss_fit.py split). Train runs all
have T = 9000, so the log T columns are unidentified and dropped: delta has no T dependence.

Feature subset: chosen by leave-one-family-out CV on train (folds cosine, lin0, wsd50: fit on the other train
runs, predict the held-out family). Scored on held-out runs only:
  (a) RMS of the corrected final error over complete held-out runs;
  (b) matched pairs among held-out runs (same rank, T, lr; different family): difference error
      (e_A - e_B after correction), its RMS against sigma = 0.0017, and sign accuracy of the predicted
      final-loss difference (pred_A - pred_B vs actual_A - actual_B).

    python scripts/analysis/s_loss_correction.py
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import os

import numpy as np

from lora_playground import s_loss_model as M
from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
OUT = os.path.join(ROOT, "results/s_loss_model")
V = "M2+M3p joint"
SIGMA = 0.0017
FOLDS = ("cosine", "lin0", "wsd50")
_spec = importlib.util.spec_from_file_location("s_loss_dataset", os.path.join(os.path.dirname(__file__), "s_loss_dataset.py"))
DS = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(DS)


def load():
    rows = {r["run_id"]: r for r in json.load(open(os.path.join(OUT, "dataset.json")))}
    fits = json.load(open(os.path.join(OUT, "fits.json")))
    S_m = fits["params"][V]["extras"]["S_m"]["value"]
    runs = []
    for x in fits["runs"]:
        if not x["complete"]:
            continue
        r = rows[x["run_id"]]
        c = M.shape_covariates(DS.s_per_step(r), S_m)
        runs.append(dict(x, cov=c, e=x[V]["final_err"], pred=x[V]["final_err"] + x["final_loss"]))
    return runs


def mats(runs, feats, order):
    lT = np.log([x["horizon"] for x in runs]); lp = np.log([x["cov"]["peak"] for x in runs])
    lr = np.log([x["rank"] for x in runs])
    D = M.delta_design(lT, lp, lr, order)
    G = np.column_stack([[x["cov"][f] for x in runs] for f in feats]) if feats else np.zeros((len(runs), 0))
    return D, G, np.array([x["e"] for x in runs])


def lofo(train, feats, order):
    err = []
    for fam in FOLDS:
        a = [x for x in train if x["family"] != fam]; b = [x for x in train if x["family"] == fam]
        m = M.LinearCorrection().fit(*mats(a, feats, order))
        D, G, y = mats(b, feats, order)
        err.append(y - m.predict(D, G))
    return float(np.sqrt(np.mean(np.concatenate(err) ** 2)))


def pairs(held):
    key = {}
    for x in held:
        if x["family"] in ("constS", "prescribedS_cosine", "S_replay"):
            continue  # nominal lr does not set S in schedule-driven runs, so lr is no match key
        key.setdefault((x["rank"], x["horizon"], x["lr"]), []).append(x)
    return [(a, b) for v in key.values() for a, b in itertools.combinations(v, 2) if a["family"] != b["family"]]


def score(model_pred, held, prs, label):
    """model_pred(list) -> corrected residual for each run."""
    ec = model_pred(held)
    idx = {x["run_id"]: i for i, x in enumerate(held)}
    d_err, sign_ok = [], []
    for a, b in prs:
        ea, eb = ec[idx[a["run_id"]]], ec[idx[b["run_id"]]]
        d_err.append(ea - eb)
        act = a["final_loss"] - b["final_loss"]
        pred = act + ea - eb
        sign_ok.append(np.sign(pred) == np.sign(act))
    d_err = np.array(d_err)
    grp = {}
    for x, v in zip(held, ec):
        g = "constS(T=2000)" if x["family"] == "constS" else ("T<9000 decay" if x["horizon"] in (6000, 7000, 7500, 8000)
                                                               else x["family"] + f"(T={x['horizon']})")
        grp.setdefault(g, []).append(v)
    sub = "; ".join(f"{g} n={len(v)} RMS {np.sqrt(np.mean(np.square(v))):.4f}" for g, v in sorted(grp.items()))
    print(f"  {label:<44} HO RMS {np.sqrt(np.mean(ec ** 2)):.4f} (mean {ec.mean():+.4f}); pairs n={len(prs)} "
          f"diff-err RMS {np.sqrt(np.mean(d_err ** 2)):.4f} = {np.sqrt(np.mean(d_err ** 2)) / SIGMA:.2f} sigma, "
          f"sign {int(np.sum(sign_ok))}/{len(prs)}\n      by group: {sub}")
    return ec, d_err


def main():
    runs = load()
    train = [x for x in runs if x["train"]]; held = [x for x in runs if not x["train"]]
    prs = pairs(held)
    print(f"train {len(train)} runs (T=9000 only), held-out {len(held)}; held-out matched pairs:")
    for a, b in prs:
        print(f"   r{a['rank']} T={a['horizon']} lr={a['lr']:g}: {a['family']} {a['final_loss']:.4f} vs {b['family']} "
              f"{b['final_loss']:.4f}  actual diff {a['final_loss'] - b['final_loss']:+.4f}, "
              f"M2+M3p diff err {a['e'] - b['e']:+.4f}")
    feats = M.SHAPE_FEATURES
    cands = []
    for order in (1, 2):
        for k in range(0, 4):
            for fs in itertools.combinations(feats, k):
                cands.append((lofo(train, fs, order), order, fs))
    cands.sort()
    print("\nLOFO CV on train (folds cosine/lin0/wsd50), RMS of predicted residual error; best 6 and no-g baselines:")
    base = [c for c in cands if not c[2]]
    for c in cands[:6] + base:
        print(f"   order {c[1]} g={list(c[2])}: {c[0]:.4f}")
    lofo_none = float(np.sqrt(np.mean(np.concatenate([[x["e"] for x in train if x["family"] == f] for f in FOLDS]) ** 2)))
    print(f"   uncorrected residual RMS on those folds: {lofo_none:.4f}")

    print("\nfixed feature sets (order 1 delta): LOFO RMS")
    fixed = [("drop_x_N",), ("tau_lost",), ("drop_x_N", "frac_decay", "tau_decay"), ("tau_lost", "frac_decay", "tau_decay"),
             ("tau_lost", "frac_decay"), ("tau_lost", "drop")]
    for fs in fixed:
        print(f"   g={list(fs)}: {lofo(train, fs, 1):.4f}")
    print("\nheld-out scores (corrected e = actual-model residual minus predicted correction):")
    score(lambda h: np.array([x["e"] for x in h]), held, prs, "M2+M3p uncorrected")
    out = {}
    for lo, order, fs in [base[0]] + cands[:2] + [(lofo(train, f, 1), 1, f) for f in fixed]:
        m = M.LinearCorrection().fit(*mats(train, fs, order))
        lab = f"order {order} delta + g{list(fs)}"
        ec, _ = score(lambda h, m=m, fs=fs, order=order: (lambda D, G, y: y - m.predict(D, G))(*mats(h, fs, order)),
                      held, prs, lab)
        out[lab] = dict(lofo=lo, coef=m.coef.tolist(), dropped_delta_cols=m.dropped, g_mean=m.mu.tolist(),
                        g_sd=m.sd.tolist(), feats=list(fs), order=order)
    # GP check on the shared part, with g from the best polynomial fit
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel as Ck, WhiteKernel
    _, order, fs = cands[0]
    m = M.LinearCorrection().fit(*mats(train, fs, order))
    Xg = lambda h: np.column_stack([np.log([x["cov"]["peak"] for x in h]), np.log([x["rank"] for x in h])])
    D, G, y = mats(train, fs, order)
    resid = y - m.parts(D, G)[1]
    k = (Ck(1e-5, (1e-9, 1e-2)) * RBF(length_scale=[1.0, 1.0], length_scale_bounds=(0.1, 10.0))
         + WhiteKernel(1e-6, (1e-10, 1e-3)))
    gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=5, random_state=0).fit(Xg(train), resid - resid.mean())
    gp_mu = resid.mean()
    print(f"  GP kernel after fit: {gp.kernel_}")
    score(lambda h: (lambda D, G, y: y - m.parts(D, G)[1] - gp_mu - gp.predict(Xg(h)))(*mats(h, fs, order)), held, prs,
          f"GP delta + g{list(fs)}")
    print(f"\nbest g coefficients (standardized features; order {order} delta): "
          + ", ".join(f"{f} {c:+.4f} (sd {s:.3g})" for f, c, s in zip(fs, m.coef[m.nd:], m.sd)))
    print(f"delta columns dropped as constant on train (0=1, 1=lT, 2=lp, 3=lr, ...): {m.dropped}")
    with open(os.path.join(OUT, "correction.json"), "w") as fh:
        json.dump(dict(fits=out, pairs=[(a["run_id"], b["run_id"]) for a, b in prs]), fh)
    print(f"wrote {os.path.join(OUT, 'correction.json')}")


if __name__ == "__main__":
    main()
