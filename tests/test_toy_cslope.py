import math

import numpy as np

from lora_playground.toy.experiments.cslope import seed_readout


def _fake(ranks, slopes, nu=1.0):
    """rank_noise-shaped dict with F = S^nu and N chosen so c(r, S) = S^slope_r exactly."""
    Sg = list(np.exp(np.linspace(np.log(1e-3), np.log(1e-1), 25)))
    S = np.asarray(Sg); rows = {}
    for r, sc in zip(ranks, slopes):
        F = S ** nu; c = S ** sc; N = F / (S / 4 * c)
        rows[str(r)] = {"SF_star": 0.01, "per_S": {"L_T": list(F + 1.0), "L_drain": [1.0] * 25, "N_drain": list(N)}}
    return {"S_grid": Sg, "batches": {"16": {"rows": rows}}}


def test_delta_recovers_known_slopes():
    ranks = [4, 8, 16, 32, 64]; slopes = [0.1 * math.log2(r) for r in ranks]
    o, rk = seed_readout(_fake(ranks, slopes, nu=1.3), "16", 4, 64, 2)
    assert rk == ranks
    assert abs(o["delta"] - (slopes[-1] - slopes[0])) < 1e-6
    assert abs(o["delta_fit"] - 0.1 * math.log2(16)) < 1e-6     # linear in ln r, so the fit equals the end-point gap
    assert all(abs(o["nu"][r] - 1.3) < 1e-6 for r in ranks)
    assert abs(o["S"][1] / o["S"][0] - (100 ** (2 / 24))) < 1e-9
    # s_c = nu - 1 - s_N
    assert all(abs(o["s_c"][r] - (o["nu"][r] - 1 - o["s_N"][r])) < 1e-9 for r in ranks)


def test_nonpositive_floor_is_nan_not_crash():
    d = _fake([4, 64], [0.0, 0.0]); d["batches"]["16"]["rows"]["64"]["per_S"]["L_drain"] = [5.0] * 25
    o, _ = seed_readout(d, "16", 4, 64, 2)
    assert math.isnan(o["delta"])
