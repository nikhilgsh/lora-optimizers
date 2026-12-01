"""lora_playground.precond_sharpness on precond="one-sided" (kl-lowrank-polar-lora, cw_merged_fro, lowrank_track="oi",
with and without lowrank_track_level_one): the frozen map rebuilt from the captured state reproduces the optimizer's
applied step. CPU, tiny model; the optimizer is built from the production command line's optimizer flags through
train.py's parser (rank and sizes shrunk)."""
import pytest
import torch

from lora_playground import precond_sharpness as ps
from tests.test_lowrank_refresh_cholqr import Tiny

# the optimizer flags of results/sharpen_decay/lin_cand_lr0.12.base_args.txt (argparse: last occurrence wins there),
# with lowrank_rank 256 -> 4 for the tiny model
ONE_SIDED = ["--optimizer", "kl-lowrank-polar-lora", "--precond", "one-sided", "--cw_merged_fro",
             "--polar_method", "polar_express", "--muon_ns_steps", "6", "--lowrank_rank", "4", "--lowrank_oversample", "4",
             "--lowrank_refresh_every", "200", "--lowrank_refresh_warmup", "--lowrank_sketch_stride", "1",
             "--lowrank_probe", "rademacher", "--cw_momentum_dtype", "bf16", "--precond_delta", "1e-8",
             "--lowrank_track", "oi", "--lowrank_track_start", "first", "--lowrank_track_floor", "--lowrank_track_rebase",
             "--lr", "0.12"]


def _model():
    torch.manual_seed(0)
    m = Tiny()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.3)
    return m


def _set_grads(m, t):
    g = torch.Generator().manual_seed(1000 + t)
    for p in m.parameters():
        p.grad = torch.randn(p.shape, generator=g)


def _opt(m, extra=()):
    from lora_playground.train import build_optimizer_from_args, make_parser
    a = make_parser().parse_args(ONE_SIDED + list(extra))
    o, _ = build_optimizer_from_args(a, m, "kl-lowrank-polar-lora", None, None)
    return o


def _reconstruct(m, o, steps=12):
    for t in range(1, steps):
        _set_grads(m, t)
        o.step()
    _set_grads(m, steps)
    cap = ps.capture(o)
    o.step()
    deltas = [p.detach().float() - p0 for p, p0 in zip(cap["params"], cap["theta0"])]
    fm = ps.build(o, cap)
    ps.fit_scales(fm, deltas)
    return cap, fm, deltas


TOL = 1e-4     # fp32 map vs the fp32 step (same Polar Express, same order of operations up to batching)


@pytest.mark.parametrize("level_one", [False, True])
def test_one_sided_frozen_map_reproduces_the_applied_step(level_one):
    m = _model()
    o = _opt(m, ["--lowrank_track_level_one"] if level_one else [])
    assert o.precond == "one-sided" and o._oi_on and o._oi_level_one is level_one and o.cw_merged_fro
    cap, fm, deltas = _reconstruct(m, o)
    assert cap["lowrank"] and cap["dside"]
    assert max(fm.fit_resid) < TOL, fm.fit_resid
    assert min(fm.scales) > 0
    assert ps.adjoint_error(fm, torch.Generator().manual_seed(0)) < 1e-5
    # the deployed level is the one the flag selects: lam - 1 handed to the map is K - 1 (level one) or K / l - 1
    (idxs,) = [k for k in cap["lowrank"]][:1]
    st = o._store(list(idxs), "A")
    km1 = cap["lowrank"][idxs]["A"][1]
    assert km1.shape[-1] == st["oiK"].shape[-1]


def test_one_sided_level_matters():
    """Negative control: the level-one map does NOT reproduce the K/l step (and vice versa), so the test above can
    fail when the deployed level is wrong."""
    m = _model()
    o = _opt(m)
    for t in range(1, 12):
        _set_grads(m, t)
        o.step()
    _set_grads(m, 12)
    cap = ps.capture(o)
    o.step()
    deltas = [p.detach().float() - p0 for p, p0 in zip(cap["params"], cap["theta0"])]
    # swap in the level-one deployment of the captured tracker state
    for idxs in cap["lowrank"]:
        for side in ("A", "B"):
            st = o._store(list(idxs), side)
            U, _, _ = cap["lowrank"][idxs][side]
            K = st["oiK"].float()
            cap["lowrank"][idxs][side] = (U, K - 1.0, K.rsqrt() - 1.0)
    fm = ps.build(o, cap)
    ps.fit_scales(fm, deltas)
    l = o._store(list(next(iter(cap["lowrank"]))), "A")["oil"]
    if torch.allclose(l, torch.ones_like(l), atol=1e-3):
        pytest.skip("tracked level ~1: the control cannot discriminate")
    assert max(fm.fit_resid) > 10 * TOL, fm.fit_resid


def test_one_sided_identity_r_side_matters():
    """Negative control: the product branch's map (C_B = B^T P B, C_A = A Q A^T) does not reproduce a one-sided step."""
    m = _model()
    o = _opt(m)
    cap, fm, deltas = _reconstruct(m, o)
    o.precond = "product"
    try:
        fm2 = ps.build(o, cap)
    finally:
        o.precond = "one-sided"
    ps.fit_scales(fm2, deltas)
    assert max(fm2.fit_resid) > 10 * TOL, fm2.fit_resid


def test_one_sided_measure_runs_on_a_tiny_lm():
    """End to end: `measure` on a tiny Llama with PEFT LoRA, one-sided oi optimizer, with the internal checks."""
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=1, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=32)
    base = LlamaForCausalLM(cfg)
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=4, target_modules=["q_proj", "v_proj", "up_proj"],
                                            init_lora_weights=False))
    o = _opt(model)
    ids = torch.randint(0, 64, (4, 16), generator=torch.Generator().manual_seed(0))
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}
    for _ in range(6):
        o.zero_grad()
        model(**batch).loss.backward()
        o.step()
    o.zero_grad()
    model(**batch).loss.backward()
    cap = ps.capture(o)
    o.step()
    deltas = [p.detach().float() - p0 for p, p0 in zip(cap["params"], cap["theta0"])]
    ctx, masks = ps.split_contexts([batch], 2, "cpu")
    probe = ps.HeldoutProbe(model, cap["params"], ctx, masks)
    try:
        res = ps.measure(o, cap, deltas, probe, lanczos_iters=8, jvp_factors=4, line_search=True)
    finally:
        probe.restore()
    assert res["fit_resid_max"] < TOL
    assert res["a_max"] == pytest.approx(2 * 1.9 / (1.9 - 2 * 0.9 * 0.9))      # Nesterov, beta1 = 0.9: 13.571
    assert res["adjoint_err_max"] < 1e-5
    assert res["rayleigh_path_relerr"] < 1e-3
    assert res["rayleigh_over_lambda1"] <= 1 + 1e-6
    # 6-step Polar Express (production --muon_ns_steps 6) leaves small singular values of K q not fully at 1 on this
    # random tiny model, so AD through it differs from the closed-form P0 by a few % (0.067 here); recorded, not exact
    assert res["jvp_relerr_max"] < 0.25
    print({k: res[k] for k in ("fit_resid_max", "a_max", "lambda_top", "edge_ratio", "jvp_relerr_max", "c_crit")})


# --------------------------------------------------------------------------------------------- noise-averaged map

def _msign(X):
    U, _, Vh = torch.linalg.svd(X, full_matrices=False)
    return U @ Vh


def _kron_case(r, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    Qc = torch.linalg.qr(torch.randn(r, r, generator=g, dtype=torch.float64)).Q
    Qt = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64)).Q
    c = torch.logspace(0, -1, r, dtype=torch.float64)            # condition 10 on rows, 30 on columns
    t = torch.logspace(0, -1.5, d, dtype=torch.float64)
    Ch = (Qc * c.sqrt()) @ Qc.T
    Th = (Qt * t.sqrt()) @ Qt.T
    return g, Ch, Th, (Qc * c) @ Qc.T, (Qt * t) @ Qt.T


def test_de_gains_match_monte_carlo_of_the_msign_jacobian():
    """W o V' (eq. 6) vs E over Kronecker-Gaussian noise of the antithetic finite difference of the exact msign,
    (F(N + e V) - F(N - e V)) / 2e: relative Frobenius error within the 1/d finite-size term plus MC error."""
    r, d, draws, e = 6, 60, 4000, 1e-4
    g, Ch, Th, C, T = _kron_case(r, d)
    V = torch.randn(r, d, generator=g, dtype=torch.float64)
    acc = torch.zeros(r, d, dtype=torch.float64)
    for _ in range(draws):
        N = Ch @ torch.randn(r, d, generator=g, dtype=torch.float64) @ Th
        acc += (_msign(N + e * V) - _msign(N - e * V)) / (2 * e)
    mc = acc / draws
    c, Vc = torch.linalg.eigh(C)
    t, Vt = torch.linalg.eigh(T)
    W = ps.de_gains(c.numpy(), t.numpy(), 128, dtype=torch.float64)
    de = Vc @ (W * (Vc.T @ V @ Vt)) @ Vt.T
    rel = float((de - mc).norm() / mc.norm())
    lin = torch.linalg.eigh(C * T.trace())
    lin_pred = lin[1] @ torch.diag(lin[0] ** -0.5) @ lin[1].T @ V
    rel_lin = float((lin_pred - mc).norm() / mc.norm())
    print(f"DE vs MC {rel:.3f}, linear prediction vs MC {rel_lin:.3f}")
    assert rel < 0.05 and rel < rel_lin


def test_mean_map_pipeline_matches_monte_carlo_of_the_frozen_step():
    """End to end through NoiseStats / mean_map / mean_half on an identity-K frozen map: the averaged map applied to
    a probe V equals s times the MC average of the antithetic finite difference of the exact msign at noise
    nu/b_seq * C (x) T, with C, T estimated from samples of that model."""
    r, d = 6, 60
    g, Ch, Th, C, T = _kron_case(r, d, seed=1)
    fm = ps.FrozenMap("toy", [], [], [torch.zeros(r, d)], [lambda E: E], [lambda Z: Z],
                      [lambda Z: _msign(Z.double()).float()],
                      mu=0.9, omega=0.9)
    st = ps.NoiseStats(fm)
    for _ in range(3000):
        st.add([(Ch @ torch.randn(r, d, generator=g, dtype=torch.float64) @ Th).float()])
    nu, b = ps.momentum_noise_factor(0.9, True), 16.0
    assert nu == pytest.approx(0.0706, abs=1e-4)
    s = 0.37
    parts, info = st.mean_map([s], b, nu)
    V = torch.randn(r, d, generator=g, dtype=torch.float64)
    half = lambda z: ps.mean_half(parts, [z])[0].double()
    PV = half(half(V))                                                # s Wop(V)
    k = (nu / b) ** 0.5
    acc, e = torch.zeros(r, d, dtype=torch.float64), 1e-4
    for _ in range(4000):
        N = k * (Ch @ torch.randn(r, d, generator=g, dtype=torch.float64) @ Th)
        acc += (_msign(N + e * V) - _msign(N - e * V)) / (2 * e)
    mc = s * acc / 4000
    rel = float((PV - mc).norm() / mc.norm())
    print(f"pipeline vs MC {rel:.3f}")
    assert rel < 0.06


def test_measure_mean_map_on_a_tiny_lm(monkeypatch):
    """LORA_SHARP_MEAN=1 adds the mean edge at two noise sample sizes; no damping enters it."""
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=1, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=32)
    model = get_peft_model(LlamaForCausalLM(cfg), LoraConfig(r=4, lora_alpha=4, target_modules=["q_proj", "up_proj"],
                                                              init_lora_weights=False))
    o = _opt(model)
    ids = torch.randint(0, 64, (32, 16), generator=torch.Generator().manual_seed(0))
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}
    for _ in range(4):
        o.zero_grad(); model(**batch).loss.backward(); o.step()
    o.zero_grad(); model(**batch).loss.backward()
    cap = ps.capture(o)
    o.step()
    deltas = [p.detach().float() - p0 for p, p0 in zip(cap["params"], cap["theta0"])]
    ctx, masks = ps.split_contexts([batch], 32, "cpu")      # GN on contexts [0, 8), noise on the disjoint [8, 32)
    monkeypatch.setenv("LORA_SHARP_MEAN", "1")
    monkeypatch.setenv("LORA_SHARP_GN_CTX", "8")
    monkeypatch.setenv("LORA_SHARP_NOISE_N", "12,24")
    monkeypatch.setenv("LORA_SHARP_MEAN_SLQ", "2")
    monkeypatch.setenv("LORA_SHARP_MEAN_TOPK", "6")
    res = {}
    for damp, bseq in ((1e-3, 16.0), (1e-1, 16.0), (1e-3, 64.0)):
        monkeypatch.setenv("LORA_SHARP_BSEQ", str(bseq))
        probe = ps.HeldoutProbe(model, cap["params"], ctx, masks)
        try:
            res[damp, bseq] = ps.measure(o, cap, deltas, probe, damping=damp, lanczos_iters=8, jvp_factors=2)
        finally:
            probe.restore()
    # DE gain is homogeneous of degree -1/2 in the step noise: 4x the noise units per step doubles P_eff
    # (edge and trace) and quarters c
    r4 = res[1e-3, 64.0]
    r = res[1e-3, 16.0]
    assert r4["edge_ratio_mean_n24"] == pytest.approx(2 * r["edge_ratio_mean_n24"], rel=1e-3)
    assert r4["c_mean_n24"] == pytest.approx(r["c_mean_n24"] / 4, rel=1e-2)
    monkeypatch.delenv("LORA_SHARP_BSEQ")
    probe = ps.HeldoutProbe(model, cap["params"], ctx, masks)
    try:
        with pytest.raises(ValueError, match="LORA_SHARP_BSEQ"):
            ps.measure(o, cap, deltas, probe, damping=1e-3, lanczos_iters=8, jvp_factors=2)
    finally:
        probe.restore()
    res[1e-1] = res[1e-1, 16.0]
    assert r["n_ctx_curvature"] == 8 and r["n_ctx_noise"] == 24
    for n in (12, 24):
        assert r[f"lambda_top_mean_n{n}"][0] > 0
        assert r[f"edge_ratio_mean_n{n}"] == pytest.approx(r[f"lambda_top_mean_n{n}"][0] / r["a_max"])
        assert res[1e-1][f"lambda_top_mean_n{n}"][0] == pytest.approx(r[f"lambda_top_mean_n{n}"][0], rel=1e-6)
    assert len(r["lambda_top_mean_n24"]) == 6 and r["ritz_mean_n24"][0] == r["lambda_top_mean_n24"][0]
    assert len(r["slq_mean_n24"]) == 2
    # Hutchinson trace (4 probes) above the top eigenvalue, and a positive P-weighted noise scale
    assert r["trHP_mean_n24"] > r["lambda_top_mean_n24"][0] and r["c_mean_n24"] > 0 and r["trPCov_mean_n24"] > 0
    for v in r["slq_mean_n24"]:                        # quadrature weights of a unit start vector sum to 1
        assert sum(v["weights"]) == pytest.approx(1.0, abs=1e-6)
        assert max(v["nodes"]) > 0
