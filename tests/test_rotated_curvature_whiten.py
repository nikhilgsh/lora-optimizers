"""RotatedCurvatureWhitenLoRA (kl-rotdiag-polar-lora).

1. Before any basis refresh R = I, so its trajectory must equal the diagonal
   kl-diag-polar step it wraps.
2. A refresh re-expresses the momentum and resets p, q in the new basis; running
   a second refresh on an unchanged dense EMA (same eigenvectors up to sign) must
   leave the next update unchanged. This catches a wrong momentum transform.

CPU, tiny, deterministic, production flags.
"""
import torch
from torch import nn

from lora_playground.optim import CurvatureWhitenLoRA, RotatedCurvatureWhitenLoRA

PROD = dict(betas=(0.9, 0.999), delta=1e-4, curvature_beta=0.99, ns_steps=8,
            polar_method="polar_express", cw_picard_iters=1, cw_nesterov=True,
            precond_method="gram_ns", higham_iters=8, kl_coupled=True, soap_v=False,
            diag_metric=True, use_polar=True)


class Lora(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = Lora(12, 10, 4)
        self.l2 = Lora(10, 12, 4)


def make(seed=0):
    torch.manual_seed(seed)
    m = Tiny()
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    return m


def grads(m, step):
    g = torch.Generator().manual_seed(1000 + step)
    for p in m.parameters():
        p.grad = torch.randn(p.shape, generator=g)


def run(opt_cls, steps, extra_refresh_at=None, **kw):
    m = make()
    opt = opt_cls(m, lr=1e-2, **PROD, **kw)
    for t in range(1, steps + 1):
        grads(m, t)
        opt.step()
        if extra_refresh_at == t:
            opt._refresh_bases()
    return m, opt


def test_no_refresh_matches_diagonal_step():
    m0, _ = run(CurvatureWhitenLoRA, 5)
    m1, _ = run(RotatedCurvatureWhitenLoRA, 5, basis_refresh_every=10 ** 9)
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        torch.testing.assert_close(p1, p0, rtol=1e-5, atol=1e-6)


def test_basis_actually_rotates():
    _, opt = run(RotatedCurvatureWhitenLoRA, 4, basis_refresh_every=2)
    R = opt.pair_state[0]["R_A"]
    assert (R - torch.eye(R.shape[0])).abs().max() > 1e-3
    torch.testing.assert_close(R.T @ R, torch.eye(R.shape[0]), rtol=0, atol=1e-5)


def test_repeat_refresh_is_a_noop_for_the_update():
    m0, _ = run(RotatedCurvatureWhitenLoRA, 4, basis_refresh_every=2)
    m1, _ = run(RotatedCurvatureWhitenLoRA, 4, basis_refresh_every=2, extra_refresh_at=2)
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        torch.testing.assert_close(p1, p0, rtol=1e-4, atol=1e-5)


def test_max_dim_leaves_wide_sides_diagonal():
    _, opt = run(RotatedCurvatureWhitenLoRA, 2, basis_refresh_every=1, basis_max_dim=10)
    st0 = opt.pair_state[0]      # l1: A is 4x12 (d_in=12 > 10), B is 10x4 (d_out=10)
    assert "R_A" not in st0 and "R_B" in st0


def test_rank_k_equal_to_dim_matches_untruncated():
    # k >= d keeps every eigenpair, so the truncation is the identity map up to
    # the free scale g, which the relative damping removes.
    m0, _ = run(RotatedCurvatureWhitenLoRA, 5, basis_refresh_every=2)
    m1, _ = run(RotatedCurvatureWhitenLoRA, 5, basis_refresh_every=2, basis_rank_k=12)
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        torch.testing.assert_close(p1, p0, rtol=1e-4, atol=1e-5)


def test_truncation_is_exact_on_a_diag_plus_rank_k_matrix():
    torch.manual_seed(0)
    d, k = 10, 2
    D = torch.rand(d) + 0.5
    U = torch.randn(d, k)
    C = torch.diag(D) + U @ U.T
    Ck = RotatedCurvatureWhitenLoRA._truncate_diag_lowrank(C, k)
    # Whitened by the construction's diagonal diag(C), the result is a scalar
    # multiple of I plus a rank-k deviation: all but k eigenvalues equal the bulk.
    s = C.diagonal().rsqrt()
    ev = torch.linalg.eigvalsh(s.unsqueeze(1) * Ck * s.unsqueeze(0))
    bulk = ev.median()
    assert int(((ev / bulk - 1).abs() > 1e-4).sum()) <= k


def test_query_dump_matches_dense_inverse(tmp_path):
    # Z_A must equal Q^-1 M_Aᵀ with Q = R diag(q̃) Rᵀ (damped), in original coordinates.
    # Refresh at step 3, dump at step 4: the dump must see the state the step-4
    # update used (a refresh on the dump step would rewrite R, q and m after it).
    _, opt = run(RotatedCurvatureWhitenLoRA, 4, basis_refresh_every=3,
                 dump_query_every=4, dump_query_dir=str(tmp_path), dump_query_pairs="0")
    d = torch.load(tmp_path / "step_000004.pt")
    st = opt.pair_state[0]
    R, qt = st["R_A"], opt._damped_diag(st["Q"])
    Q = (R * qt) @ R.T
    rec = d["pairs"][0]
    torch.testing.assert_close(rec["Z_A"], torch.linalg.solve(Q, rec["M_A"].T), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(rec["M_A"] @ R, st["m_A"], rtol=1e-5, atol=1e-6)


def test_stream_dump_rebuilds_dense_statistic(tmp_path):
    # Q_t = b Q_{t-1} + (1-b)/r g_Aᵀ C_B^-1 g_A rebuilt from the stream must equal
    # the optimizer's own Cd_A after the last streamed step.
    _, opt = run(RotatedCurvatureWhitenLoRA, 4, basis_refresh_every=10 ** 9,
                 dump_stream_dir=str(tmp_path), dump_query_pairs="0")
    files = sorted(tmp_path.glob("step_*.pt"))
    assert len(files) == 4
    Q = None
    for f in files:
        d = torch.load(f)
        rec, b = d["pairs"][0], d["curvature_beta"]
        if Q is None:
            Q = rec["Cd_A_before"].clone()
        r = rec["gA"].shape[0]
        Q = b * Q + (1 - b) / r * rec["gA"].T @ rec["CBinv"] @ rec["gA"]
    torch.testing.assert_close(Q, opt.pair_state[0]["Cd_A"], rtol=1e-5, atol=1e-7)


def test_min_dim_leaves_narrow_sides_diagonal():
    _, opt = run(RotatedCurvatureWhitenLoRA, 2, basis_refresh_every=1, basis_min_dim=11)
    st0 = opt.pair_state[0]      # l1: A side d_in=12 (>= 11, rotated), B side d_out=10 (diagonal)
    assert "R_A" in st0 and "R_B" not in st0


def test_build_optimizer_forwards_basis_min_dim():
    from lora_playground.optim import build_optimizer
    from lora_playground.optim_config import OptimizerConfig
    import dataclasses
    assert "basis_min_dim" in {f.name for f in dataclasses.fields(OptimizerConfig)}
    opt = build_optimizer(make(), "kl-rotdiag-polar-lora", lr=1e-2, basis_min_dim=11,
                          precond_method="gram_ns", cw_picard_iters=1)
    assert opt.basis_min_dim == 11


def test_freeze_spectrum_holds_metric_between_refreshes():
    # Refresh every 3 steps: after the step-3 refresh, Q stays at the eigenvalues it
    # set through steps 4 and 5; without the freeze it moves.
    m, opt = run(RotatedCurvatureWhitenLoRA, 3, basis_refresh_every=3, basis_freeze_spectrum=True)
    q3 = opt.pair_state[0]["Q"].clone()
    torch.testing.assert_close(q3, torch.linalg.eigvalsh(opt.pair_state[0]["Cd_A"]).clamp_min(0))
    for t in (4, 5):
        grads(m, t); opt.step()
    torch.testing.assert_close(opt.pair_state[0]["Q"], q3, rtol=0, atol=0)
    m1, live = run(RotatedCurvatureWhitenLoRA, 5, basis_refresh_every=3)
    assert (live.pair_state[0]["Q"] - q3).abs().max() > 0


def test_split_direction_is_two_masked_msigns():
    # msign(Z m_H) + msign(Z m_T): each term has orthonormal rows on its own coordinates.
    _, opt = run(RotatedCurvatureWhitenLoRA, 1, basis_refresh_every=10 ** 9)
    torch.manual_seed(0)
    Z = torch.randn(2, 4, 12)
    mh = torch.zeros(12); mh[:5] = 1
    states = [{"polar_head_A": mh.clone()}, {"polar_head_A": mh.clone()}]
    out = opt._split_direction_op(Z, states, "v_test", "A")
    ref = (opt._direction_op(Z * mh, [{}, {}], "v_h", "A")
           + opt._direction_op(Z * (1 - mh), [{}, {}], "v_t", "A"))
    torch.testing.assert_close(out, ref)
    assert out[..., 5:].abs().max() > 0 and out[..., :5].abs().max() > 0
    assert opt._split_direction_op(Z, [{}, {}], "v_n", "A").shape == Z.shape   # no mask: unchanged path


def test_split_k_sets_head_and_flattens_tail():
    _, opt = run(RotatedCurvatureWhitenLoRA, 4, basis_refresh_every=2, basis_split_k=3)
    st = opt.pair_state[0]
    head = st["polar_head_A"]
    assert int(head.sum()) == 3
    q = st["Q"][head == 0]
    # the step after the last refresh flattened the tail, then the parent's EMA moved it once
    assert torch.isfinite(q).all()
    m, opt2 = run(RotatedCurvatureWhitenLoRA, 4, basis_refresh_every=2, basis_split_k=3)
    for p in m.parameters():
        assert torch.isfinite(p).all()


class _Attn(nn.Module):
    def __init__(self, d, r):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (Lora(d, d, r), Lora(d, 6, r), Lora(d, 6, r), Lora(d, d, r))


class _Mlp(nn.Module):
    def __init__(self, d, f, r):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = Lora(d, f, r), Lora(d, f, r), Lora(f, d, r)


class _Block(nn.Module):
    def __init__(self, d=10, f=14, r=3):
        super().__init__()
        self.self_attn, self.mlp = _Attn(d, r), _Mlp(d, f, r)


class _Named(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Block(), _Block()])


def _run_named(steps, **kw):
    torch.manual_seed(0)
    m = _Named()
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    opt = RotatedCurvatureWhitenLoRA(m, lr=1e-2, **PROD, **kw)
    for t in range(1, steps + 1):
        grads(m, t)
        opt.step()
    return m, opt


def test_share_input_streams_groups_and_shares_one_basis():
    _, opt = _run_named(4, basis_refresh_every=2, basis_share="input_streams")
    assert sorted(opt._share_groups) == [(0, "attn_in"), (0, "mlp_in"), (1, "attn_in"), (1, "mlp_in")]
    for key, idxs in opt._share_groups.items():
        assert len(idxs) == (3 if key[1] == "attn_in" else 2)
        R0 = opt.pair_state[idxs[0]]["R_A"]
        assert (R0 - torch.eye(R0.shape[0])).abs().max() > 1e-3          # it rotated
        for i in idxs:
            st = opt.pair_state[i]
            torch.testing.assert_close(st["R_A"], R0, rtol=0, atol=0)    # one basis per stream
            assert "R_B" not in st and torch.isfinite(st["Q"]).all()
    for i, st in opt.pair_state.items():
        if i not in opt._share_member:                                     # o_proj, down_proj
            assert "R_A" not in st and "R_B" not in st


def test_share_input_streams_before_refresh_matches_diagonal():
    # R = I and the diagonal EMA untouched until the first refresh.
    torch.manual_seed(0)
    m0 = _Named()
    for p in m0.parameters():
        nn.init.normal_(p, std=0.3)
    opt0 = CurvatureWhitenLoRA(m0, lr=1e-2, **PROD)
    for t in (1, 2, 3):
        grads(m0, t); opt0.step()
    m1, _ = _run_named(3, basis_refresh_every=10 ** 9, basis_share="input_streams")
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        torch.testing.assert_close(p1, p0, rtol=1e-5, atol=1e-6)


def test_share_refresh_carries_the_diagonal_metric_into_the_new_basis():
    # Q_hat = R diag(q) Rᵀ is unchanged by the basis change itself when q is
    # transported as diag(Tᵀ diag(q) T) and T happens to be a permutation/sign flip;
    # in general it is the diagonal part -- check the trace is preserved.
    _, opt = _run_named(2, basis_refresh_every=10 ** 9, basis_share="input_streams")
    st = opt.pair_state[0]
    tr0 = st["Q"].sum().item()
    opt._refresh_bases()
    assert abs(st["Q"].sum().item() - tr0) <= 1e-5 * max(1.0, abs(tr0))


def test_sketch_with_full_rows_matches_the_dense_ema():
    # l >= d: frequent directions never shrinks, so the sketch IS the EMA and the
    # trajectory equals the dense-EMA arm's (up to float error), at any rank_k.
    m0, _ = run(RotatedCurvatureWhitenLoRA, 5, basis_refresh_every=2, basis_rank_k=3)
    m1, opt = run(RotatedCurvatureWhitenLoRA, 5, basis_refresh_every=2, basis_rank_k=3, basis_sketch_rows=64)
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        torch.testing.assert_close(p1, p0, rtol=1e-3, atol=1e-4)
    assert "Cd_A" not in opt.pair_state[0] and opt.pair_state[0]["Sk_A"].shape == (12, 12)


def test_small_sketch_runs_and_differs():
    m0, _ = run(RotatedCurvatureWhitenLoRA, 5, basis_refresh_every=2, basis_rank_k=3)
    m1, opt = run(RotatedCurvatureWhitenLoRA, 5, basis_refresh_every=2, basis_rank_k=3, basis_sketch_rows=4)
    assert opt.pair_state[0]["Sk_A"].shape == (4, 12)
    assert all(torch.isfinite(p).all() for p in m1.parameters())
    assert any((p0 - p1).abs().max() > 1e-6 for p0, p1 in zip(m0.parameters(), m1.parameters()))


def test_nystrom_with_full_columns_matches_the_dense_ema():
    # l = d: Om is a square orthonormal probe, so Nyström recovers Q exactly and
    # re-seeding keeps Ny = Q Om; the trajectory equals the dense-EMA arm's. The
    # first refresh is at step 4, when the EMA is full rank (4 steps x r=4 >= d=12):
    # a rank-deficient EMA's null-space eigenvectors are arbitrary, and the live
    # diagonal then updates in an arbitrary basis even for the dense arm.
    m0, _ = run(RotatedCurvatureWhitenLoRA, 9, basis_refresh_every=4, basis_rank_k=3)
    m1, opt = run(RotatedCurvatureWhitenLoRA, 9, basis_refresh_every=4, basis_rank_k=3, basis_nystrom_cols=64)
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        torch.testing.assert_close(p1, p0, rtol=1e-3, atol=1e-4)
    st = opt.pair_state[0]
    assert "Cd_A" not in st and st["Om_A"].shape == (12, 12) and st["Ny_A"].shape == (12, 12)


def test_nystrom_small_probe_runs_and_differs():
    m0, _ = run(RotatedCurvatureWhitenLoRA, 6, basis_refresh_every=2, basis_rank_k=3)
    m1, opt = run(RotatedCurvatureWhitenLoRA, 6, basis_refresh_every=2, basis_rank_k=3, basis_nystrom_cols=5)
    Om = opt.pair_state[0]["Om_A"]
    assert Om.shape == (12, 5)
    torch.testing.assert_close(Om.T @ Om, torch.eye(5), rtol=0, atol=1e-5)
    assert all(torch.isfinite(p).all() for p in m1.parameters())
    assert any((p0 - p1).abs().max() > 1e-6 for p0, p1 in zip(m0.parameters(), m1.parameters()))


def test_whitened_nystrom_with_full_columns_matches_the_dense_ema():
    # Whitening is a fixed change of coordinates between refreshes: with l = d the
    # reconstruction is still exact, so the trajectory equals the dense-EMA arm's.
    m0, _ = run(RotatedCurvatureWhitenLoRA, 9, basis_refresh_every=4, basis_rank_k=3)
    m1, opt = run(RotatedCurvatureWhitenLoRA, 9, basis_refresh_every=4, basis_rank_k=3,
                  basis_nystrom_cols=64, basis_nystrom_whiten=True)
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        torch.testing.assert_close(p1, p0, rtol=1e-3, atol=1e-4)
    assert (opt.pair_state[0]["Dw_A"] != 1).any()
