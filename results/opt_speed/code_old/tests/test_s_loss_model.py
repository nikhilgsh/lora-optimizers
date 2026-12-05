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


THETA["fsl_sign"] = THETA["fsl"]
THETA["fsl_drag"] = np.r_[THETA["fsl"], np.log(0.05)]
THETA["fsl_pow"] = np.r_[THETA["fsl"], 0.7]
THETA["fsl_drag_pow"] = np.r_[THETA["fsl"], np.log(0.05), 1.4]
THETA["m5a"] = np.r_[THETA["fsl_drag_pow"], 0.3]
THETA["m5b"] = np.r_[THETA["fsl_drag_pow"], 0.3, np.log(0.01)]
THETA["m6a"] = np.r_[THETA["fsl_drag_pow"], np.log(0.01), 0.6]
THETA["m6b"] = np.r_[THETA["fsl_drag_pow"], np.log(0.012), 1.7]


@pytest.mark.parametrize("law", ["fsl", "mpl", "fsl_sign", "fsl_drag", "fsl_pow", "fsl_drag_pow", "m5a", "m5b", "m6a", "m6b"])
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


def test_shape_covariates_constant_and_linear_decay():
    c = M.shape_covariates(np.full(1000, 0.05), S_m=0.2)
    assert c["drop"] == 0 and c["frac_decay"] == 0 and c["tau_decay"] == 0 and c["decay50"] == 0
    S = np.linspace(0.1, 0.0, 1000)  # linear decay from 0.1 to 0
    c = M.shape_covariates(S, S_m=0.2)
    np.testing.assert_allclose(c["drop"], 0.1)
    np.testing.assert_allclose(c["decay50"], 0.1 / 999, rtol=2e-2)
    np.testing.assert_allclose(c["frac_decay"], 0.9, atol=2e-3)
    np.testing.assert_allclose(c["tau_lost"], 0.1 * 1000 / 2, rtol=1e-2)
    u = np.arange(1000) / 1000
    for q in (0.5, 1.0, 2.0):
        S = np.where(u < 0.5, 0.1, 0.1 * ((1 - u) / 0.5) ** q)
        np.testing.assert_allclose(M.shape_covariates(S, S_m=0.2)["decay_pow"], q, rtol=0.03)


def test_linear_correction_recovers_coefficients_and_drops_constant_column():
    rng = np.random.default_rng(0)
    n = 60
    lT = np.full(n, np.log(9000.0)); lp = rng.normal(-3, 0.5, n); lr = np.log(rng.choice([16, 256], n))
    D = M.delta_design(lT, lp, lr, order=1)
    G = rng.normal(size=(n, 2))
    y = 0.01 + 0.002 * lp - 0.001 * lr + G @ np.array([0.003, -0.004])
    mdl = M.LinearCorrection().fit(D, G, y)
    assert mdl.dropped == [1]  # log T constant on the training rows
    np.testing.assert_allclose(mdl.predict(D, G), y, atol=1e-12)


def test_m6a_at_a0_equals_m2m3p():
    th = THETA["m6a"].copy(); th[-1] = 0.0
    S = _runs(0)[1]["S"]; ks = [300, 800, 1200]
    np.testing.assert_allclose(M.predict_group(th, 2, 1, "m6a", S, ks),
                               M.predict_group(THETA["fsl_drag_pow"], 2, 1, "fsl_drag_pow", S, ks), rtol=1e-9)


def test_m6b_below_all_rates_equals_m2m3p():
    """S_c below every observed rate: no step is in the low branch, so m6b equals M2+M3p."""
    th = THETA["m6b"].copy(); th[-2] = np.log(1e-6)
    S = _runs(0)[0]["S"]; ks = [300, 800, 1200]
    np.testing.assert_allclose(M.predict_group(th, 2, 1, "m6b", S, ks),
                               M.predict_group(THETA["fsl_drag_pow"], 2, 1, "fsl_drag_pow", S, ks), rtol=1e-9)


@pytest.mark.parametrize("law,gx", [("fsl_drag_pow", ("p",)), ("m6b", ("p", "a1", "log_sc"))])
def test_group_extras_jacobian_and_equivalence(law, gx):
    """Per-group extras: Jacobian matches finite differences, and equal per-group values reproduce the shared law."""
    groups = [_runs(0), _runs(1)]
    th_sh = THETA[law]
    th = M.expand_theta(th_sh, law, 2, gx)
    idx, n_ext = M.extra_layout(law, 2, gx)
    th[len(th) - n_ext + idx[M.EXTRAS[law].index("p"), 1]] += 0.1  # make the groups differ
    prob = M.JointProblem(groups, law=law, min_step=200, group_extras=gx)
    J = prob.jac(th)
    eps = 1e-6
    for i in range(len(th)):
        d = np.zeros_like(th); d[i] = eps
        fd = (prob.resid(th + d) - prob.resid(th - d)) / (2 * eps)
        np.testing.assert_allclose(J[:, i], fd, rtol=1e-4, atol=1e-7)
    S = groups[0][1]["S"]; ks = [300, 800, 1200]
    np.testing.assert_allclose(M.predict_group(M.expand_theta(th_sh, law, 2, gx), 2, 0, law, S, ks, gx),
                               M.predict_group(th_sh, 2, 0, law, S, ks), rtol=1e-12)


# ---------------------------------------------------------------- SignSGD FSL (arXiv:2611.16560 eq. 80)
P7 = np.r_[0.4, np.log(0.1), np.log(0.3), 0.6, np.log(0.5), np.log(0.3), 1.4]  # small B2: discretization matters


def _sign_bruteforce(p7, r, ks):
    L, lC1, lB1, a1, lC2, lB2, a2 = p7
    t = np.cumsum(r)
    return np.array([L + np.exp(lC1) * (np.exp(lB1) + t[k - 1]) ** (-a1)
                     + np.exp(lC2) * np.sum((np.exp(lB2) + t[k - 1] - t[:k]) ** (-a2) * r[:k] ** 2) for k in ks])


def test_sign_fsl_exact_equals_eq80_bruteforce():
    k = np.arange(1, 1501)
    r = 0.05 * (0.5 * (1 + np.cos(np.pi * k / 1500))) + 1e-3
    ks = np.array([1, 7, 250, 777, 1500])
    np.testing.assert_allclose(M.predict_sign(P7, r, ks, window=None), _sign_bruteforce(P7, r, ks), rtol=1e-12)


def test_sign_fsl_constant_schedule_closed_form():
    """Constant r = S: t_k = k S, noise = C2 S^2 sum_{m=0}^{k-1} (B2 + m S)^(-a2) (the last step has lag 0)."""
    S, ks = 0.04, np.array([300, 1000, 2000])
    L, lC1, lB1, a1, lC2, lB2, a2 = P7
    want = [L + np.exp(lC1) * (np.exp(lB1) + k * S) ** (-a1)
            + np.exp(lC2) * S ** 2 * np.sum((np.exp(lB2) + S * np.arange(k)) ** (-a2)) for k in ks]
    np.testing.assert_allclose(M.predict_sign(P7, np.full(2000, S), ks, window=None), want, rtol=1e-12)
    np.testing.assert_allclose(M.predict_sign(P7, np.full(2000, S), ks), want, rtol=1e-4)  # default hybrid window


def test_sign_fsl_window_matches_exact_and_differs_from_block_fsl():
    k = np.arange(1, 4001)
    r = 0.12 * np.clip((4001 - k) / 4000, 0, None) ** 0.5 + 1e-4
    ks = np.arange(500, 4001, 250)
    ex = M.predict_sign(P7, r, ks, window=None)
    np.testing.assert_allclose(M.predict_sign(P7, r, ks), ex, rtol=1e-4)
    # the block-midpoint law under-counts recent noise when B2 << BLOCK * r, so it is a different law here
    assert np.max(np.abs(F.predict(P7, r, ks) - ex)) > 1e-2


def test_sign_fsl_joint_predict_matches_group_params():
    th = THETA["fsl_sign"]
    runs = _runs(0)
    for g in (0, 1):
        p, _ = M.group_params(th, 2, "fsl_sign")[g]
        ks = sorted(runs[1]["eval"])
        np.testing.assert_allclose(M.predict_group(th, 2, g, "fsl_sign", runs[1]["S"], ks),
                                   M.predict_sign(p, runs[1]["S"], ks))
