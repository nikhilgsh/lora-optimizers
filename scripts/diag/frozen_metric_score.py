"""Score USED / FROZEN metrics saved by scripts/diag/frozen_metric.py, in the optimizer's own
diag + rank-k family, without forming any d x d matrix.

A metric is M = D^1/2 (I + U C Uᵀ) D^1/2, C = diag(K - 1) (U from int8 storage, so UᵀU ~ I but
not exactly: everything below uses the k x k Woodbury forms, no orthonormality assumed).
KL at the best overall scale of S (the method normalizes the metric's scale away):
    KL(F‖S) = 1/2 [ d log(tr(S⁻¹F)/d) + logdet S - logdet F ].
Rows per (pair, side), and one summary line per file / pair of files:
    kl_used      KL(FROZEN ‖ USED)                   staleness
    kl_useddiag  KL(FROZEN ‖ USED's diagonal alone)
    kl_diagdiag  KL(diag-part FROZEN ‖ diag-part USED)  diagonal staleness alone
    kl_ref       KL(FROZEN ‖ diag(FROZEN))          the low-rank structure's size
    closed_used  1 - kl_used / kl_ref
Noise floor: --floor a.pt b.pt scores FROZEN(a) against FROZEN(b) (same checkpoint, disjoint data).
--cross a.pt b.pt scores USED(a) against FROZEN(b) (positive control: an earlier state).

usage:
  frozen_metric_score.py --files f1.pt f2.pt ...           (USED vs FROZEN of each)
  frozen_metric_score.py --floor rep0.pt rep1.pt
  frozen_metric_score.py --cross used_from.pt frozen_from.pt
  [--out results.json]
"""
import argparse
import json
import statistics as st

import torch

MODS = ["q", "k", "v", "o", "gate", "up", "down"]


def _parts(M):
    D, U, K = M[0].double(), M[1], M[2]
    if U is None:
        return D, None, None
    return D, U.double(), (K.double() - 1.0)


def logdet(M):
    D, U, C = _parts(M)
    ld = D.log().sum()
    if U is not None:
        k = C.shape[0]
        ld = ld + torch.linalg.slogdet(torch.eye(k, dtype=D.dtype) + (U.T @ U) * C.unsqueeze(0))[1]
    return ld.item()


def trace_inv(S, F):
    """tr(S⁻¹ F) for S, F in the diag + rank-k family."""
    Ds, Us, Cs = _parts(S)
    Df, Uf, Cf = _parts(F)
    e2 = Df / Ds                                   # G = E (I + Uf Cf Ufᵀ) E, E = diag(sqrt(Df/Ds))
    e = e2.sqrt()
    tr = e2.sum()
    if Uf is not None:
        EUf = e.unsqueeze(1) * Uf
        tr = tr + (EUf.square().sum(0) * Cf).sum()
    if Us is not None:
        # R_s⁻¹ = I - Us Cs (I + UsᵀUs Cs)⁻¹ Usᵀ ; tr(R_s⁻¹ G) = tr G - tr(Cs W⁻¹ UsᵀGUs), W = I + UsᵀUs Cs
        k = Cs.shape[0]
        W = torch.eye(k, dtype=Ds.dtype) + (Us.T @ Us) * Cs.unsqueeze(0)
        EUs = e.unsqueeze(1) * Us
        Gs = EUs.T @ EUs
        if Uf is not None:
            # Usᵀ G Us = (E Us)ᵀ (E Us) + (Usᵀ E Uf) Cf (Ufᵀ E Us)
            X = EUs.T @ Uf
            Gs = Gs + (X * Cf.unsqueeze(0)) @ X.T
        tr = tr - torch.trace(Cs.unsqueeze(1) * torch.linalg.solve(W, Gs))
    return tr.item()


def kl(F, S):
    d = F[0].shape[0]
    import math
    return 0.5 * (d * math.log(trace_inv(S, F) / d) + logdet(S) - logdet(F))


def diag_of(M):
    D, U, C = _parts(M)
    if U is None:
        return (D, None, None)
    return (D * (1.0 + (U.square() * C.unsqueeze(0)).sum(1)), None, None)


def diag_part(M):
    return (M[0], None, None)


def score(F, U):
    ref = kl(F, diag_of(F))
    ku = kl(F, U)
    return dict(kl_used=ku, kl_useddiag=kl(F, diag_part(U)), kl_diagdiag=kl(diag_part(F), diag_part(U)),
                kl_ref=ref, closed_used=1.0 - ku / ref if ref > 0 else float("nan"))


def table(pairs, tag):
    """pairs: {(i, side): (F, S)} -> rows + summary."""
    rows = []
    for (i, s), (F, S) in sorted(pairs.items()):
        r = dict(pair=i, module=MODS[i % 7], side=s, d=int(F[0].shape[0]), **score(F, S))
        rows.append(r)
    summ = {"tag": tag}
    for k in ("kl_used", "kl_useddiag", "kl_diagdiag", "kl_ref"):
        summ[k + "_sum"] = sum(r[k] for r in rows)
        summ[k + "_med"] = st.median(r[k] for r in rows)
    summ["closed_used_med"] = st.median(r["closed_used"] for r in rows)
    return rows, summ


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--files", nargs="+")
    g.add_argument("--floor", nargs=2)
    g.add_argument("--cross", nargs=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = []
    if a.files:
        for f in a.files:
            d = torch.load(f, map_location="cpu", weights_only=False)
            rows, s = table({k: (d["frozen"][k], d["used"][k]) for k in d["used"]}, f"USED vs FROZEN {f}")
            s.update(step=d["step"], seqs=d["step"] * d["batch_rows"], refreshes=d["refreshes_during"],
                     drift=d["param_drift"])
            out.append(dict(summary=s, rows=rows))
    else:
        x = torch.load((a.floor or a.cross)[0], map_location="cpu", weights_only=False)
        y = torch.load((a.floor or a.cross)[1], map_location="cpu", weights_only=False)
        src = "frozen" if a.floor else "used"
        rows, s = table({k: (y["frozen"][k], x[src][k]) for k in y["frozen"]},
                        f"{'FLOOR' if a.floor else 'CROSS'} {src}({x['step']}) vs FROZEN({y['step']})")
        s.update(step=y["step"], seqs=y["step"] * y["batch_rows"])
        out.append(dict(summary=s, rows=rows))
    for o in out:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o["summary"].items()}))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
