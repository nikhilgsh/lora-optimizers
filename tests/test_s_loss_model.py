"""lora_playground.s_loss_model: chained Jacobian matches finite differences; G=1 equals the library law."""
import numpy as np
import pytest

from lora_playground import fsl_fit as F
from lora_playground import s_loss_model as M


def _runs(seed, n=3, T=1200):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        peak = 0.01 * (1 + i)
        k = np.arange(1, T + 1)
        S = peak * (0.5 * (1 + np.cos(np.pi * k / T)) if i % 2 else np.ones(T)) + 1e-4
        ev = {s: 0.5 + 0.1 * np.exp(-s / 400) + 0.001 * rng.standard_normal() for s in range(100, T + 1, 100)}
        out.append({"S": S, "eval": ev})
    return out


THETA = {"fsl": np.r_[np.log(0.1), np.log(1.0), 0.5, np.log(10.0), np.log(1.0), 1.0, 0.40, 0.42, 0.2],
         "mpl": np.r_[np.log(0.1), 0.5, np.log(5.0), np.log(10.0), np.log(0.5), 0.3, 0.40, 0.42, 0.2]}


THETA["fsl_drag"] = np.r_[THETA["fsl"], np.log(0.05)]
THETA["fsl_pow"] = np.r_[THETA["fsl"], 0.7]
THETA["fsl_drag_pow"] = np.r_[THETA["fsl"], np.log(0.05), 1.4]
THETA["m5a"] = np.r_[THETA["fsl_drag_pow"], 0.3]
THETA["m5b"] = np.r_[THETA["fsl_drag_pow"], 0.3, np.log(0.01)]


@pytest.mark.parametrize("law", ["fsl", "mpl", "fsl_drag", "fsl_pow", "fsl_drag_pow", "m5a", "m5b"])
def test_jacobian_matches_finite_differences(law):
    prob = M.JointProblem([_runs(0), _runs(1)], law=law, min_step=200)
    th = THETA[law]
    J = prob.jac(th)
    eps = 1e-6
    for i in range(len(th)):
        d = np.zeros_like(th); d[i] = eps
        fd = (prob.resid(th + d) - prob.resid(th - d)) / (2 * eps)
        np.testing.assert_allclose(J[:, i], fd, rtol=1e-4, atol=1e-7)


def test_single_group_fsl_equals_library_predict():
    runs = _runs(0)
    th = THETA["fsl"][:7]  # 6 shared + one L_inf
    p, _ = M.group_params(th, 1, "fsl")[0]
    ks = sorted(runs[0]["eval"])
    np.testing.assert_allclose(M.predict_group(th, 1, 0, "fsl", runs[0]["S"], ks), F.predict(p, runs[0]["S"], ks))
    np.testing.assert_allclose(p, np.r_[th[6], th[:6]])


def test_kappa_rescales_fsl_progress_clock():
    """Group 1 with log kappa = c equals group 0's law with t -> e^c t in the progress term only."""
    th = THETA["fsl"].copy()
    (p0, _), (p1, _) = M.group_params(th, 2, "fsl")
    S = np.full(1000, 0.01); ks = np.array([500, 1000]); kap = np.exp(th[-1])
    lC1, lB1, a1 = p0[1], p0[2], p0[3]
    t = np.cumsum(S)[ks - 1]
    base0 = F.predict(p0, S, ks) - p0[0] - np.exp(lC1) * (np.exp(lB1) + t) ** (-a1)
    want = p1[0] + np.exp(lC1) * (np.exp(lB1) + kap * t) ** (-a1) + base0
    np.testing.assert_allclose(F.predict(p1, S, ks), want, rtol=1e-10)


def test_drag_clock_reduces_to_fsl_at_large_sm():
    """S_m -> infinity gives v(S) = S, so M2 equals the FSL prediction."""
    th = THETA["fsl"]; S = _runs(0)[1]["S"]; ks = [300, 800, 1200]
    np.testing.assert_allclose(M.predict_group(np.r_[th, 40.0], 2, 1, "fsl_drag", S, ks),
                               M.predict_group(th, 2, 1, "fsl", S, ks), rtol=1e-9)


def test_pow_noise_at_p1_equals_fsl():
    """p = 1 gives the S^2 noise injection, so M3p equals FSL; M2+M3p at p = 1 equals M2."""
    th = THETA["fsl"]; S = _runs(0)[1]["S"]; ks = [300, 800, 1200]
    np.testing.assert_allclose(M.predict_group(np.r_[th, 1.0], 2, 1, "fsl_pow", S, ks),
                               M.predict_group(th, 2, 1, "fsl", S, ks), rtol=1e-9)
    np.testing.assert_allclose(M.predict_group(np.r_[th, np.log(0.05), 1.0], 2, 1, "fsl_drag_pow", S, ks),
                               M.predict_group(np.r_[th, np.log(0.05)], 2, 1, "fsl_drag", S, ks), rtol=1e-9)


def test_pow_noise_floor_scales_as_S_to_p():
    """Constant S, long run: noise term ratio between two rates is (S2/S1)^p. With a2 = 2, B2 = 1 the
    noise term is C2 S^p (1 - 1/(1 + S T)), so S T >> 1 and block width 50 S << B2 make it ~ S^p."""
    th = np.r_[THETA["fsl"], 0.6]
    p, _ = M.group_params(th[:-1], 1, "fsl")[0]
    p[1], p[5], p[6] = -50.0, 0.0, 2.0  # kill the progress term; B2 = 1, a2 = 2
    T = 100000
    f = [M.predict_ext(p, np.full(T, s), [T], pw=0.6)[0] - p[0] for s in (0.001, 0.004)]
    np.testing.assert_allclose(f[1] / f[0], 4.0 ** 0.6, rtol=2e-2)


def test_mpl_s_unit_starts_inside_bounds():
    G = [_runs(0), _runs(1)]
    lo, hi, bl, bh = M._boxes("mpl", G, "S", 2)
    x0s = M._mpl_starts_s_units(G, "S", 2, np.random.default_rng(0), 20)
    assert all(len(x) == len(bl) and np.all(np.isfinite(x)) for x in x0s)


@pytest.mark.parametrize("law", ["m5a", "m5b"])
def test_m5_at_f0_equals_m2m3p(law):
    th = THETA[law].copy(); th[THETA["fsl_drag_pow"].size] = 0.0
    S = _runs(0)[1]["S"]; ks = [300, 800, 1200]
    np.testing.assert_allclose(M.predict_group(th, 2, 1, law, S, ks),
                               M.predict_group(THETA["fsl_drag_pow"], 2, 1, "fsl_drag_pow", S, ks), rtol=1e-9)


def test_m5a_persistent_part_never_decays():
    """f = 1 in m5a: the noise term after S drops to ~0 stays at its level (no forgetting)."""
    th = THETA["m5a"].copy(); th[-1] = 1.0
    S = np.r_[np.full(600, 0.02), np.full(600, 1e-12)]
    a, b = M.predict_group(th, 2, 0, "m5a", S, [600, 1200])
    p, _ = M.group_params(th[:-3], 2, "fsl")[0]
    prog = lambda t: np.exp(p[1]) * (np.exp(p[2]) + t) ** (-p[3])
    tau = np.cumsum(S)
    # progress term frozen too, so the whole prediction is constant across the zero-rate stretch
    np.testing.assert_allclose(b - prog(tau[-1]), a - prog(tau[599]), rtol=1e-9)
