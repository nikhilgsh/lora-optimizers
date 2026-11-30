"""Signal-to-noise of the mean gradient in the rule's tracked span vs its complement (the bulk the level ℓ controls),
one rule's own lr-0.12 run (lin_<rule>_lr0.12, redo shares at w̄ of steps 250 and 500).
Span Q = orth(D^1/2 U) of the rule's tracker state at step t0 (raw coordinates, as lag_an.py); P = I − Q Qᵀ.
G^(t, a): mean gradient (r x d rows) at w̄ of step t from share dir a (independent batch sets a = 1, 2); T_t the
empirical second moment E[ZᵀZ] (Z = g/√r) at w̄ of step t, both share dirs pooled.
  S_X(t, t') = <G^(t) Π_X, G^(t') Π_X> / r       (signal energy in X; independent batches so unbiased)
  N_X(t)     = tr(Π_X T_t Π_X) − S_X(t, t)        (per-batch noise energy in X)
  SNR_X      = S_X / N_X
"now(t)": G^(t,1) against G^(t,2); "persist": G^(250) (pooled) against G^(500) (pooled), noise at 250.
Reported per side: SNR_span, SNR_bulk and the ratio bulk/span for now(250), now(500), persist; k, d.
usage: python snr_bulk.py <rule> <ckpt250> <shares250 d1,d2> <shares500 d1,d2> <out json>"""
import json
import os
import sys

import torch

sys.path.insert(0, "/mnt/home/nghosh/lora/results/common")      # shared results helper dir, not a package
from states import Checkpoint, pair_index, side  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
rule, ckp, sh1, sh2, outp = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4].split(","), sys.argv[5]
ck = Checkpoint(ckp)


def load(dirs, stem):
    P = [torch.load(os.path.join(d, stem + ".pt"), weights_only=False, map_location=dev) for d in dirs]
    r = P[0]["zsum_emp"].shape[0]
    G = [p["zsum_emp"].double() * r ** 0.5 / sum(p["n_half"]) for p in P]
    n = sum(sum(p["n_half"]) for p in P)
    T = sum(p["emp_h0"].double() * p["n_half"][0] + p["emp_h1"].double() * p["n_half"][1] for p in P) / n
    return P[0]["name"], P[0]["side"], r, G, T


res = []
for stem in sorted(s[:-3] for s in os.listdir(sh1[0]) if s.startswith("L")):
    name, s, r, Ga, Ta = load(sh1, stem)
    _, _, _, Gb, Tb = load(sh2, stem)
    f = side(ck, pair_index(name), s, rule, dev=dev)
    Q = torch.linalg.qr(f["D"].sqrt()[:, None] * f["U"])[0]

    def split(X, Y, T):
        tot = (X * Y).sum() / r
        sp = ((X @ Q) * (Y @ Q)).sum() / r
        nU = torch.einsum("di,de,ei->", Q, T, Q) - sp
        nP = torch.trace(T) - torch.einsum("di,de,ei->", Q, T, Q) - (tot - sp)
        sU, sP = sp.item(), (tot - sp).item()
        return sU / nU.item(), sP / nP.item()

    out = {"name": name, "side": s, "d": Q.shape[0], "k": Q.shape[1]}
    for tag, (X, Y, T) in (("now250", (Ga[0], Ga[1], Ta)), ("now500", (Gb[0], Gb[1], Tb)),
                           ("persist", ((Ga[0] + Ga[1]) / 2, (Gb[0] + Gb[1]) / 2, Ta))):
        su, sb = split(X, Y, T)
        out[f"snr_span_{tag}"], out[f"snr_bulk_{tag}"] = su, sb
        out[f"ratio_{tag}"] = sb / su if su != 0 else float("nan")
    res.append(out)
json.dump(res, open(outp, "w"), indent=1)
print("SNR_BULK_OK", rule, len(res))
