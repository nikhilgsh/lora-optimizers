"""lora_playground.metric_oracle on synthetic problems (CPU, float64).

Checked:
- the O(r d k) factored step equals msign(M Q̂^-1/2) Q̂^-1/2 built densely, and msign matches the SVD polar factor;
- when the true metric IS diagonal + rank k (in the step's diagonal D), the eigen init is exact (error 0) and the
  oracle fitted from a random start recovers it (train and test error ~0), for real-style and synthetic momenta;
- the oracle never ends worse than its best init on train, and its train error respects the rank lower bound;
- the lower bound is 0 for an exactly representable metric and positive for a full-rank perturbation;
- the loss gradient matches finite differences (gradcheck).
"""
import torch

from lora_playground import metric_oracle as mo

DT = torch.float64


def _orth(d, k, g):
    return torch.linalg.qr(torch.randn(d, k, dtype=DT, generator=g)).Q


def _problem(d=24, r=4, k=3, L=6, seed=0, exact=True, noise=0.5):
    g = torch.Generator().manual_seed(seed)
    D = torch.rand(d, dtype=DT, generator=g) * 2 + 0.5
    ds = D.sqrt()
    U0 = _orth(d, k, g)
    K0 = torch.tensor([8.0, 3.0, 0.2][:k], dtype=DT)
    R = torch.eye(d, dtype=DT) + U0 @ torch.diag(K0 - 1) @ U0.T
    if not exact:   # full-rank SPD perturbation in the whitened coordinates
        A = torch.randn(d, d, dtype=DT, generator=g) / d ** 0.5
        R = R + noise * A @ A.T
    T = ds[:, None] * R * ds[None, :]
    M = torch.randn(2 * L, r, d, dtype=DT, generator=g)
    return dict(D=D, ds=ds, U0=U0, K0=K0, T=T, Mtr=M[:L], Mte=M[L:], g=g, d=d, r=r, k=k)


def test_factored_step_matches_dense():
    p = _problem()
    U = _orth(p["d"], p["k"], p["g"])
    K = torch.tensor([2.0, 0.5, 5.0], dtype=DT)
    Qh = p["ds"][:, None] * (torch.eye(p["d"], dtype=DT) + U @ torch.diag(K - 1) @ U.T) * p["ds"][None, :]
    ref = mo.dense_step(p["Mtr"], mo.sym_pow(Qh, -0.5))
    got = mo.lowrank_step(p["Mtr"], p["ds"], U, K)
    torch.testing.assert_close(got, ref, rtol=1e-9, atol=1e-10)


def test_msign_matches_svd():
    g = torch.Generator().manual_seed(1)
    X = torch.randn(3, 5, 17, dtype=DT, generator=g)
    Uu, _, Vh = torch.linalg.svd(X, full_matrices=False)
    torch.testing.assert_close(mo.msign(X), Uu @ Vh, rtol=1e-9, atol=1e-10)


def test_eig_init_exact_when_representable():
    p = _problem()
    Ue, Ke = mo.eig_init(p["T"], p["ds"], p["k"])
    ref = mo.dense_step(p["Mte"], mo.sym_pow(p["T"], -0.5))
    e = mo.cos_err(mo.lowrank_step(p["Mte"], p["ds"], Ue, Ke), ref)
    assert e.abs().max() < 1e-10


def test_oracle_recovers_from_random_init():
    p = _problem()
    ref_tr = mo.dense_step(p["Mtr"], mo.sym_pow(p["T"], -0.5))
    ref_te = mo.dense_step(p["Mte"], mo.sym_pow(p["T"], -0.5))
    U1 = _orth(p["d"], p["k"], p["g"])
    one = torch.ones(p["k"], dtype=DT)
    start = mo.cos_err(mo.lowrank_step(p["Mtr"], p["ds"], U1, one), ref_tr).mean().item()
    fit = mo.fit_oracle(p["Mtr"], ref_tr, p["ds"], [("rand", U1, one)], iters=1500, lr=0.05)
    te = mo.cos_err(mo.lowrank_step(p["Mte"], fit["ds"], fit["U"], fit["K"]), ref_te).mean().item()
    assert start > 1e-2, start
    assert fit["train"] < 1e-4 * start / 1e-2 and fit["train"] < 1e-4, (start, fit["train"])
    assert te < 1e-3, te
    # recovered subspace: principal angles to the true U0 near zero
    s = torch.linalg.svdvals(p["U0"].T @ fit["U"])
    assert s.min() > 0.99, s


def test_score_side_exact_problem():
    p = _problem()
    out = mo.score_side(p["T"], p["D"], p["U0"], p["K0"], p["Mtr"], p["Mte"], iters=50, synthetic=4, gen=p["g"])
    for key in ("polon_test", "eig_test", "oracle_b_test", "oracle_a_test", "oracle_a_test_syn", "bound_test"):
        assert abs(out[key]) < 1e-8, (key, out[key])
    assert out["diag_test"] > 1e-2


def test_oracle_not_worse_than_init_and_above_bound():
    for seed in range(4):
        p = _problem(seed=seed, exact=False, d=20, r=3, k=2, L=3)
        ref = mo.dense_step(p["Mtr"], mo.sym_pow(p["T"], -0.5))
        Ue, Ke = mo.eig_init(p["T"], p["ds"], p["k"])
        e0 = mo.cos_err(mo.lowrank_step(p["Mtr"], p["ds"], Ue, Ke), ref).mean().item()
        fit = mo.fit_oracle(p["Mtr"], ref, p["ds"], [("eig", Ue, Ke)], iters=400, lr=0.05)
        b = mo.rank_bound(ref, p["Mtr"], p["D"], p["k"])
        assert fit["train"] <= e0 + 1e-12
        assert fit["train"] >= b - 1e-9, (seed, fit["train"], b)
        assert b > 0


def test_bound_zero_when_representable_and_positive_otherwise():
    p = _problem(d=30, r=2, k=2, L=2)
    ref = mo.dense_step(p["Mtr"], mo.sym_pow(p["T"], -0.5))
    assert mo.rank_bound(ref, p["Mtr"], p["D"], p["k"]) < 1e-12
    q = _problem(d=30, r=2, k=2, L=2, exact=False, noise=2.0)
    refq = mo.dense_step(q["Mtr"], mo.sym_pow(q["T"], -0.5))
    assert mo.rank_bound(refq, q["Mtr"], q["D"], q["k"]) > 1e-6


def test_free_diag_can_only_help():
    p = _problem(exact=False, d=20, r=3, k=2, L=3, seed=5)
    ref = mo.dense_step(p["Mtr"], mo.sym_pow(p["T"], -0.5))
    Ue, Ke = mo.eig_init(p["T"], p["ds"], p["k"])
    a = mo.fit_oracle(p["Mtr"], ref, p["ds"], [("eig", Ue, Ke)], iters=300, lr=0.05)
    b = mo.fit_oracle(p["Mtr"], ref, p["ds"], [("eig", Ue, Ke)], iters=300, lr=0.05, free_diag=True)
    assert b["train"] <= a["curve"][0] + 1e-12
    assert b["train"] <= a["train"] + 1e-3


def test_gradcheck():
    p = _problem(d=8, r=2, k=2, L=2)
    ref = mo.dense_step(p["Mtr"], mo.sym_pow(p["T"], -0.5)).detach()

    def f(Z, lk):
        U = torch.linalg.qr(Z).Q
        return mo.cos_err(mo.lowrank_step(p["Mtr"], p["ds"], U, lk.exp()), ref).mean()
    Z = _orth(8, 2, p["g"]).requires_grad_(True)
    lk = torch.tensor([0.3, -0.2], dtype=DT, requires_grad=True)
    assert torch.autograd.gradcheck(f, (Z, lk))


def test_largest_lambda_misses_small_eigenvalue_direction():
    p = _problem()          # R - I has eigenvalues 7, 2, -0.8: the K = 0.2 direction ranks last by lam, high by KL
    ref = mo.dense_step(p["Mte"], mo.sym_pow(p["T"], -0.5))
    Ut, Kt = mo.eig_init(p["T"], p["ds"], p["k"], "top")
    assert mo.cos_err(mo.lowrank_step(p["Mte"], p["ds"], Ut, Kt), ref).mean() > 1e-3


# --- mutation-audit additions: each kills a mutant the tests above let through ---

def _ev(Ms, refs, ds, U, K):
    return mo.cos_err(mo.lowrank_step(Ms, ds, U, K), refs).mean().item()


def test_fit_returns_its_own_train_error():
    """The reported best train error is the error of the returned (U, K, ds), for a moving fit."""
    p = _problem(exact=False, d=20, r=3, k=2, L=3, seed=2)
    ref = mo.dense_step(p["Mtr"], mo.sym_pow(p["T"], -0.5))
    U1 = _orth(p["d"], p["k"], p["g"])
    for free in (False, True):
        fit = mo.fit_oracle(p["Mtr"], ref, p["ds"], [("rand", U1, torch.ones(p["k"], dtype=DT))], iters=40,
                            lr=0.05, free_diag=free)
        assert fit["it"] > 0
        assert abs(_ev(p["Mtr"], ref, fit["ds"], fit["U"], fit["K"]) - fit["train"]) < 1e-12
        assert fit["train"] == min(fit["curve"])


def test_fit_iters0_returns_init_with_column_signs():
    """iters=0 returns the init itself: U equals U0 column for column (sign fixed to Z's), K equals K0."""
    p = _problem()
    U0 = p["U0"] * torch.tensor([1.0, -1.0, -1.0], dtype=DT)
    fit = mo.fit_oracle(p["Mtr"], p["Mtr"], p["ds"], [("x", U0, p["K0"])], iters=0)
    torch.testing.assert_close(fit["U"], U0, rtol=0, atol=1e-12)
    torch.testing.assert_close(fit["K"], p["K0"], rtol=1e-12, atol=0)


def test_score_side_oracle_test_is_scored_on_test_split():
    """iters=0: the oracle is the best-by-train init, and oracle_b_test is that init's error on M_te."""
    p = _problem(exact=False, d=20, r=3, k=2, L=3, seed=1)
    U = _orth(p["d"], p["k"], p["g"])
    K = torch.tensor([2.0, 0.5], dtype=DT)
    out = mo.score_side(p["T"], p["D"], U, K, p["Mtr"], p["Mte"], iters=0)
    Tis = mo.sym_pow(p["T"], -0.5)
    ref_tr, ref_te = mo.dense_step(p["Mtr"], Tis), mo.dense_step(p["Mte"], Tis)
    inits = {"polon": (U, K), "eig": mo.eig_init(p["T"], p["ds"], 2), "eigtop": mo.eig_init(p["T"], p["ds"], 2, "top")}
    tr_err = {n: _ev(p["Mtr"], ref_tr, p["ds"], *inits[n]) for n in inits}
    best = out["oracle_b_init"]
    assert tr_err[best] <= min(tr_err.values()) + 1e-12          # ties (identical inits) may resolve either way
    assert abs(out["oracle_b_test"] - _ev(p["Mte"], ref_te, p["ds"], *inits[best])) < 1e-12
    assert abs(out["oracle_b_test"] - out["oracle_b_train"]) > 1e-6     # the splits differ, so must the scores


def test_h_is_one_when_polon_is_diag_and_zero_when_exact():
    p = _problem(exact=False, d=20, r=3, k=2, L=3, seed=3)
    U = _orth(p["d"], p["k"], p["g"])
    out = mo.score_side(p["T"], p["D"], U, torch.ones(2, dtype=DT), p["Mtr"], p["Mte"], iters=50)
    assert out["diag_test"] > out["oracle_b_test"]
    assert abs(out["h_oracle_b"] - 1) < 1e-9, out["h_oracle_b"]
    q = _problem(exact=False, noise=0.05, seed=4)
    Ue, Ke = mo.eig_init(q["T"], q["ds"], q["k"])
    out = mo.score_side(q["T"], q["D"], Ue, Ke, q["Mtr"], q["Mte"], iters=0)   # polon == eig init == oracle
    assert out["oracle_b_init"] in ("polon", "eig") and abs(out["h_oracle_b"]) < 1e-12


def test_live_scores_each_momentum_with_its_own_metric():
    p = _problem()
    live = [(p["D"], p["U0"], p["K0"])] * p["Mte"].shape[0]      # exact metric at every momentum
    out = mo.score_side(p["T"], p["D"], p["U0"], torch.ones(3, dtype=DT), p["Mtr"], p["Mte"], iters=0, live=live)
    assert out["polon_live_test"] < 1e-10 < out["polon_test"]


def test_eig_init_top_returns_largest_eigenvalues():
    p = _problem()          # R has eigenvalues 8, 3, 0.2 and 1 (multiplicity d - 3)
    _, Kt = mo.eig_init(p["T"], p["ds"], 3, "top")
    torch.testing.assert_close(Kt.sort().values, torch.tensor([1.0, 3.0, 8.0], dtype=DT))
    _, Ke = mo.eig_init(p["T"], p["ds"], 3)
    torch.testing.assert_close(Ke.sort().values, torch.tensor([0.2, 3.0, 8.0], dtype=DT))


def test_free_diag_recovers_a_misscaled_diagonal():
    """True metric diag + rank k in D' = D * c (c a smooth non-uniform rescale); fitted with the wrong D, only the
    free diagonal can absorb c (a rank-k correction cannot fix a full-rank d x d diagonal mismatch)."""
    p = _problem(d=20, r=3, k=2, L=4, seed=6)
    c = torch.linspace(0.5, 2.0, p["d"], dtype=DT)
    Dt = p["D"] * c
    R = torch.eye(p["d"], dtype=DT) + p["U0"][:, :2] @ torch.diag(p["K0"][:2] - 1) @ p["U0"][:, :2].T
    T = Dt.sqrt()[:, None] * R * Dt.sqrt()[None, :]
    ref = mo.dense_step(p["Mtr"], mo.sym_pow(T, -0.5))
    init = [("eig", *mo.eig_init(T, p["ds"], 2))]
    a = mo.fit_oracle(p["Mtr"], ref, p["ds"], init, iters=300, lr=0.05)
    b = mo.fit_oracle(p["Mtr"], ref, p["ds"], init, iters=300, lr=0.05, free_diag=True)
    assert b["train"] < 0.5 * a["train"], (a["train"], b["train"])
    assert not torch.equal(b["ds"], p["ds"])


def test_synthetic_refs_are_true_steps():
    """Oracle (a) with polon = the exact metric: its synthetic test error is 0 only if the synthetic refs are the
    dense steps msign(G) T^-1/2 of the synthetic momenta G T^1/2 (needs a non-trivial D so T^-1/2 != Q̂ ambiguity)."""
    p = _problem()
    out = mo.score_side(p["T"], p["D"], p["U0"], p["K0"], p["Mtr"], p["Mte"], iters=0, synthetic=4, gen=p["g"])
    assert out["polon_test_syn"] < 1e-10 and out["diag_test_syn"] > 1e-2


# --- filler_form / own_fillers / score_window (fixed-window oracles, redesign) ---
def _dense_metric(ds, U, K):
    return ds[:, None] * (torch.eye(ds.numel(), dtype=DT) + U @ torch.diag(K - 1) @ U.T) * ds[None, :]


def test_filler_form_reproduces_the_filled_metric():
    p = _problem(d=16, k=3)
    U = _orth(16, 3, p["g"])
    K = torch.tensor([5.0, 2.0, 0.7], dtype=DT)
    for z in (torch.rand(16, dtype=DT, generator=p["g"]) * 0.5 + 0.2, torch.tensor(0.3, dtype=DT)):
        zv = z.expand(16)
        C = torch.diag(K) - U.T @ (zv[:, None] * U)
        want = p["ds"][:, None] * (torch.diag(zv) + U @ C @ U.T) * p["ds"][None, :]
        dsp, Up, Kp = mo.filler_form(p["ds"], U, K, z)
        torch.testing.assert_close(_dense_metric(dsp, Up, Kp), want, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(Up.T @ Up, torch.eye(3, dtype=DT), rtol=0, atol=1e-10)
        # U's values are unchanged: Uᵀ (D^-1/2 Q̂ D^-1/2) U = diag(K)
        Rh = want / p["ds"][:, None] / p["ds"][None, :]
        torch.testing.assert_close(U.T @ Rh @ U, torch.diag(K), rtol=1e-10, atol=1e-10)


def test_filler_form_z1_is_identity_map():
    p = _problem(d=16, k=3)
    dsp, Up, Kp = mo.filler_form(p["ds"], p["U0"], p["K0"], 1.0)
    torch.testing.assert_close(_dense_metric(dsp, Up, Kp), _dense_metric(p["ds"], p["U0"], p["K0"]), rtol=1e-10,
                               atol=1e-10)


def test_own_fillers_formulas():
    d, k = 12, 3
    U = torch.eye(d, dtype=DT)[:, :k]                 # U on the first k coordinate axes
    K = torch.tensor([4.0, 2.0, 3.0], dtype=DT)
    z, zj = mo.own_fillers(U, K)
    assert abs(z.item() - (d - 9.0) / (d - k)) < 1e-12
    torch.testing.assert_close(zj[k:], torch.ones(d - k, dtype=DT))     # coordinates outside U: nothing removed


def test_stochastic_fit_recovers_exact_metric():
    p = _problem(d=20, r=3, k=3)
    Tis, Th = mo.sym_pow(p["T"], -0.5), mo.sym_pow(p["T"], 0.5)
    mk = lambda n: (lambda G: (G @ Th, mo.msign(G) @ Tis))(torch.randn(n, 3, 20, dtype=DT, generator=p["g"]))
    Sev, Rev = mk(8)
    U1 = _orth(20, 3, p["g"])
    fit = mo.fit_oracle(Sev, Rev, p["ds"], [("rand", U1, torch.ones(3, dtype=DT))], iters=1500, lr=0.05,
                        batch_fn=lambda: mk(4), eval_every=50)
    assert fit["curve"][0] > 1e-2 and fit["train"] < 1e-3, (fit["curve"][0], fit["train"])


def test_score_window_exact_and_ordering():
    p = _problem()
    M = torch.cat([p["Mtr"], p["Mte"]])
    out = mo.score_window(p["T"], p["D"], p["U0"], p["K0"], M, iters=20, syn_batch=2, syn_eval=4, gen=p["g"])
    for key in ("polon", "eigkl", "oracle_hind", "oracle_q"):
        assert abs(out[key]) < 1e-8, (key, out[key])
    q = _problem(exact=False, d=20, r=3, k=2, L=3, seed=7)
    M = torch.cat([q["Mtr"], q["Mte"]])
    U = _orth(20, 2, q["g"])
    out = mo.score_window(q["T"], q["D"], U, torch.tensor([3.0, 1.5], dtype=DT), M, iters=60, syn_batch=2,
                          syn_eval=4, gen=q["g"])
    best_cand = min(out[n] for n in ("polon", "polon_z", "polon_zj", "polon_zgrid", "eigkl", "eigtop",
                                     "eigtop_zgrid") if n in out)
    assert out["oracle_hind"] <= best_cand + 1e-12     # in-sample oracle starts at the best candidates
    assert out["diag"] > out["oracle_hind"]
    assert out["polon_zgrid"] <= out["polon"] + 1e-12   # z = 1 is on the grid


def test_freeze_holds_parts_fixed():
    p = _problem(exact=False, d=16, r=3, k=2, L=3, seed=8)
    ref = mo.dense_step(p["Mtr"], mo.sym_pow(p["T"], -0.5))
    U1, K1 = _orth(16, 2, p["g"]), torch.tensor([2.0, 0.5], dtype=DT)
    f = mo.fit_oracle(p["Mtr"], ref, p["ds"], [("x", U1, K1)], iters=50, lr=0.05, freeze_U=True)
    torch.testing.assert_close(f["U"], U1, rtol=0, atol=1e-12)
    f = mo.fit_oracle(p["Mtr"], ref, p["ds"], [("x", U1, K1)], iters=50, lr=0.05, freeze_K=True, free_diag=True)
    torch.testing.assert_close(f["K"], K1, rtol=1e-12, atol=0)
    assert f["it"] > 0


def test_cross_fit_scores_against_T_eval():
    p = _problem(exact=False, d=16, r=3, k=2, L=3, seed=9)
    M = torch.cat([p["Mtr"], p["Mte"]])
    U, K = _orth(16, 2, p["g"]), torch.tensor([3.0, 1.5], dtype=DT)
    kw = dict(iters=10, syn_batch=2, syn_eval=3)
    a = mo.score_window(p["T"], p["D"], U, K, M, gen=torch.Generator().manual_seed(0), **kw)
    b = mo.score_window(p["T"], p["D"], U, K, M, gen=torch.Generator().manual_seed(0), T_eval=p["T"], **kw)
    for key in ("polon", "eigkl", "oracle_hind", "oracle_q"):
        assert abs(a[key] - b[key]) < 1e-12, key
    assert b["dense"] < 1e-12
    q = _problem(exact=False, d=16, r=3, k=2, L=3, seed=10)          # a different "truth" draw
    c = mo.score_window(p["T"], p["D"], U, K, M, gen=torch.Generator().manual_seed(0), T_eval=q["T"],
                        q_variants={"diagonly": dict(free_diag=True, freeze_U=True, freeze_K=True)}, **kw)
    ref_ev = mo.dense_step(M, mo.sym_pow(q["T"], -0.5))
    assert abs(c["polon"] - mo.cos_err(mo.lowrank_step(M, p["ds"], U, K), ref_ev).mean().item()) < 1e-12
    assert c["dense"] > 1e-3 and "oracle_q_diagonly" in c


def test_surrogate_exact_and_small_r_limit():
    p = _problem(d=60, k=3)
    assert abs(mo.surrogate_jw(p["T"], p["ds"], p["U0"], p["K0"])) < 1e-12          # Q̂ = T
    assert abs(mo.surrogate_jw(p["T"], 3 * p["ds"], p["U0"], p["K0"])) < 1e-12      # scale-free
    one = torch.ones(3, dtype=DT)
    jw = mo.surrogate_jw(p["T"], p["ds"], p["U0"], one)                             # diagonal only
    G = torch.randn(400, 1, 60, dtype=DT, generator=p["g"])                         # r = 1 << d: msign is a scalar
    M = G @ mo.sym_pow(p["T"], 0.5)
    mc = mo.cos_err(mo.lowrank_step(M, p["ds"], p["U0"], one), mo.msign(G) @ mo.sym_pow(p["T"], -0.5))
    # J_w is 1 - E[num] / sqrt(E‖.‖² E‖.‖²); compare to the same ratio of Monte Carlo means
    Dl = mo.lowrank_step(M, p["ds"], p["U0"], one)
    Rf = mo.msign(G) @ mo.sym_pow(p["T"], -0.5)
    ratio = 1 - (Dl * Rf).sum((-2, -1)).mean() / torch.sqrt((Dl ** 2).sum((-2, -1)).mean() * (Rf ** 2).sum((-2, -1)).mean())
    assert jw > 1e-2 and abs(ratio.item() - jw) < 0.1 * jw, (ratio.item(), jw, mc.mean().item())


def test_surrogate_jt_exact_and_spectral_form():
    p = _problem(d=40, k=3)
    assert abs(mo.surrogate_jt(p["T"], p["ds"], p["U0"], p["K0"])) < 1e-12
    one = torch.ones(3, dtype=DT)
    W = (1 / p["ds"])[:, None] * torch.eye(40, dtype=DT)
    c = torch.linalg.eigvals(W @ W.T @ p["T"]).real                     # eig(Q̂^-1 T), Q̂ = D
    want = 1 - c.mean() / c.pow(2).mean().sqrt()
    assert abs(mo.surrogate_jt(p["T"], p["ds"], p["U0"], one) - want.item()) < 1e-10


def test_weighted_cos_err_and_T_geometry_window():
    p = _problem(d=16, r=3, k=2, L=3, exact=False, seed=11)
    A, B = p["Mtr"], p["Mte"]
    Wh = mo.sym_pow(p["T"], 0.5)
    torch.testing.assert_close(mo.cos_err(A, B, p["T"]), mo.cos_err(A @ Wh, B @ Wh), rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(mo.cos_err(A, B), mo.cos_err(A, B, torch.eye(16, dtype=DT)), rtol=1e-12, atol=1e-12)
    M = torch.cat([p["Mtr"], p["Mte"]])
    U, K = _orth(16, 2, p["g"]), torch.tensor([3.0, 1.5], dtype=DT)
    out = mo.score_window(p["T"], p["D"], U, K, M, iters=30, syn_batch=2, syn_eval=3, gen=p["g"], geom="T")
    ref = mo.dense_step(M, mo.sym_pow(p["T"], -0.5))
    want = mo.cos_err(mo.lowrank_step(M, p["ds"], U, K), ref, p["T"]).mean().item()
    assert abs(out["polon"] - want) < 1e-12 and out["geom"] == "T"
    best = min(out[n] for n in ("polon", "eigkl", "eigtop", "eigtop_zgrid", "polon_zgrid") if n in out)
    assert out["oracle_hind"] <= best + 1e-12
