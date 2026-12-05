"""Paired bootstrap CIs of -ΔL*(row) / -ΔL*(control) for SNR rows vs their f=1 and shuffled-f controls (same draws,
same ḡ batches resampled jointly). Usage: python scripts/diag/snr_contrast.py <out.json> <gram result jsons...>"""
import json
import sys

import numpy as np

from dimuon_cond_onestep_summary import gram_stats

PAIRS = [("snrE_q", "denseK_q"), ("snrE_h", "denseK_h"), ("wiener", "wiener_f1"), ("snrD_q", "diagK_q"),
         ("snrD_h", "diagK_h"), ("snrE_q", "snrE_q_shuf"), ("snrE_h", "snrE_h_shuf"), ("wiener", "wiener_shuf"),
         ("snrD_q", "snrD_q_shuf"), ("snrD_h", "snrD_h_shuf"), ("diagK_q", "d_only"), ("denseK_q", "diagK_q")]


def main(out, *paths, n_boot=2000, seed=1):
    rows = {}
    for p in paths:
        rows.update({k: v for k, v in (json.load(open(p)).get("noise") or {}).items() if v.get("gram")})
    K, nb = len(rows["muon"]["E"]), len(rows["muon"]["Gb"])
    rng = np.random.default_rng(seed)
    W = [rng.multinomial(K, np.ones(K) / K).astype(float) for _ in range(n_boot)]
    U = [rng.multinomial(nb, np.ones(nb) / nb).astype(float) for _ in range(n_boot)]
    res = {}
    for B in (16, 128):
        at = lambda k: rows.get(f"{k}_B{B}", rows[k]) if B != 16 else rows[k]
        for a, b in PAIRS:
            pt = gram_stats(at(a), B=B)["dL"] / gram_stats(at(b), B=B)["dL"]
            bs = np.array([gram_stats(at(a), w, u, B)["dL"] / gram_stats(at(b), w, u, B)["dL"] for w, u in zip(W, U)])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            res[f"{a}/{b}@B{B}"] = dict(ratio=pt, ci=[lo, hi])
            print(f"B={B} {a} / {b}: {pt:.3f} [{lo:.3f}, {hi:.3f}]")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
