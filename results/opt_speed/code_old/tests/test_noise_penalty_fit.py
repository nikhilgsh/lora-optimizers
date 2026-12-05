"""CPU tests of the Phi / rho fit in scripts/analysis/noise_penalty_fit.py."""
import importlib.util
import math
import os

import numpy as np

_P = os.path.join(os.path.dirname(__file__), "..", "scripts", "analysis", "noise_penalty_fit.py")
_spec = importlib.util.spec_from_file_location("noise_penalty_fit", _P)
npf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(npf)


def test_phi_flat_spectrum_and_interpolation():
    eig = np.ones(100); D = 100.0
    # flat spectrum: Phi = r_eff / 100 with r_eff = r D / (r + D)
    for r in (16, 64):
        assert math.isclose(npf.phi(eig, eig.sum(), D, r), npf.r_eff(r, D) / 100, rel_tol=1e-12)
    eig2 = np.array([4.0, 2.0, 1.0, 1.0])
    # r_eff = 1.5 -> (4 + 0.5 * 2) / 8
    r = 1.5 * 4 / (4 - 1.5)   # solves r D / (r + D) = 1.5 with D = 4
    assert math.isclose(npf.phi(eig2, 8.0, 4.0, r), 5.0 / 8, rel_tol=1e-12)


def test_fit_rho_recovers_planted_value():
    Pb = np.array([0.08, 0.13, 0.2, 0.28, 0.36])
    rho, c = 0.55, 0.7
    lnN = c + np.log1p(-rho * Pb)
    f = npf.fit_rho(Pb, lnN, np.full(5, 1e-3))
    assert abs(f["rho"] - rho) < 1e-5 and abs(f["c"] - c) < 1e-5 and f["chi2"] < 1e-6
    assert f["rho_lo"] <= rho <= f["rho_hi"]


def test_phibar_weights_and_two_point_and_gamma():
    rows = [dict(eig_mid=[1.0] * 50, trC=50.0, D=50.0), dict(eig_mid=[2.0, 0.0] + [0.0] * 48, trC=2.0, D=1.0)]
    pb = npf.phibar(rows, [3.0, 1.0], 16)
    expect = 0.75 * npf.r_eff(16, 50.0) / 50 + 0.25 * 1.0 * min(1.0, npf.r_eff(16, 1.0))
    assert math.isclose(pb, expect, rel_tol=1e-12)
    rho = 0.4; P16, P256 = 0.1, 0.3
    ratio = (1 - rho * P256) / (1 - rho * P16)
    assert math.isclose(npf.rho_two_point(P16, P256, ratio), rho, rel_tol=1e-12)
    g = npf.gamma_from_rho(0.5, 0.036, 2000)
    assert math.isclose(1 - math.exp(-g * 0.036 * 2000), 0.5, rel_tol=1e-12)
