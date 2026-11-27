"""lowrank_dense_shadow: along a lowrank_dense_ref run, score the unread polon (P) and polon + MM (M) shadows and the
diagonal against the run's dense metric with the canonical J_T,w (lora_playground.metric_oracle.surrogate_jt).
CPU, tiny tensors; float64 only as the reference."""
import json

import pytest
import torch

from lora_playground import metric_oracle as mo
from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_dense_ref import DELTA, _dense_metric_ref, _force, _grads, _hadamard, _members, _opt, _rhat, _run
from tests.test_lowrank_refresh_cholqr import Tiny
from tests.test_lowrank_sketch_stride import _state_tensors


def _sh(**kw):
    return _opt(lowrank_dense_shadow=True, **kw)


@pytest.mark.parametrize("state,ny", [("fp32", "dense"), ("compact", "resid8")])
def test_shadow_does_not_perturb_the_dense_run(state, ny, capsys):
    kw = dict(state=state, ny=ny, lowrank_refresh_every=4, lowrank_sketch_stride=2)
    (m0, o0), (m1, o1) = _opt(**kw), _sh(**kw)
    _run(m0, o0, 1, 14); _run(m1, o1, 1, 14)
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)
    t0, t1 = _state_tensors(o0), _state_tensors(o1)
    assert t0.keys() == t1.keys()                       # the M shadow registers nothing in pair_state / _lr_store
    for key in t0:
        assert torch.equal(t0[key], t1[key]), key
    assert all(int(s["nref"].min()) == 3 for s in o1._lr_store_m.values())
    assert all(int(s["mmn"].min()) == 2 for s in o1._lr_store_m.values())          # the MM learner ran in the shadow
    assert any((s["mlt"] - 1).abs().max() > 1e-3 for s in o1._lr_store_m.values())
    # one event per refresh round, with per-side dicts and per-width medians
    events = [json.loads(l) for l in capsys.readouterr().out.splitlines() if '"dense_shadow"' in l]
    assert [e["step"] for e in events] == [4, 8, 12]
    e = events[-1]
    assert e == json.loads(json.dumps(o1.last_dense_shadow)) and e["n_sides"] == 6 and e["gamma"] == 0.9
    for key in ("J_P", "J_M", "J_diag", "L_P", "cosT_P", "cosT_M", "cosT_diag"):
        assert len(e[key]) == 6 and all(v is not None and v == v for v in e[key].values())
        assert {f"{key}_med_d48", f"{key}_med_d64"} <= e.keys()
    assert sorted(set(e["width"].values())) == [48, 64] and all(n.endswith((".A", ".B")) for n in e["J_P"])
    # leftover-level diagnostics: per side, per width and per (module, side) medians
    for key in ("z_used", "sum_q", "sum_h", "h_clamp_frac", "q_ratio", "h_ratio", "mlt_logstd", "z_exact_old_M",
                "z_exact_new_M", "z_resid_new_M", "overlap_M", "top_share_M", "u_defect_M", "z_exact_old_P",
                "z_resid_new_P", "overlap_P", "top_share_P", "u_defect_P"):
        assert len(e[key]) == 6 and all(v is not None for v in e[key].values()), key
        assert {f"{key}_med_d48", f"{key}_med_d64"} <= e.keys()
    for key in ("J_P", "J_M", "z_used", "z_exact_old_M", "z_exact_new_M", "overlap_M"):
        assert {f"{key}_med_l1.A", f"{key}_med_l2.B"} <= e.keys()
    assert all(0 < v <= 1 + 1e-4 for v in e["overlap_M"].values()) and all(v < 0.05 for v in e["u_defect_P"].values())
    assert all(v is None for v in events[0]["z_used"].values())            # first refresh: no MM step ran
    assert all(0 <= e["J_P"][n] <= e["J_diag"][n] + 0.05 and -1e-4 <= e["J_M"][n] < 1 for n in e["J_P"])


def test_scores_match_the_canonical_functions_on_the_runs_own_dense_metric():
    """J_P / J_M / J_diag against metric_oracle.surrogate_jt, cosT_* against metric_oracle's lowrank_step /
    dense_step / cos_err with W = T, all in float64 on T = D_t^1/2 C D_t^1/2 built from the run's Td."""
    m, o = _sh(lowrank_refresh_every=5)
    _run(m, o, 1, 15)
    e = o.last_dense_shadow
    assert e["step"] == 15
    n = 0
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        sm = o._lr_store_m[(gkey, side)]
        name = f"{o._shadow_names[i]}.{side}"
        st = o.pair_state[i]
        q = st[dkey].double()
        T = _dense_metric_ref(s["Td"][j].double(), q, DELTA)
        Dt = q / q.max() + DELTA
        UP, KP = o._U(s)[j].double(), s["K"][j].double()
        UM, KM, mlt = o._U(sm)[j].double(), sm["K"][j].double(), sm["mlt"][j].double()
        one = torch.ones_like(KP)
        ref = {"P": (Dt.sqrt(), UP, KP), "M": ((Dt * mlt).sqrt(), UM, KM), "diag": (Dt.sqrt(), UP, one)}
        M = (st["m_A"] if side == "A" else st["m_B"].T).double()
        dense = mo.dense_step(M, mo.sym_pow(T, -0.5))
        for tag, (ds, U, K) in ref.items():
            assert e["J_" + tag][name] == pytest.approx(mo.surrogate_jt(T, ds, U, K), rel=2e-3, abs=2e-4)
            cos = 1 - mo.cos_err(mo.lowrank_step(M, ds, U, K), dense, T).item()
            assert e["cosT_" + tag][name] == pytest.approx(cos, rel=2e-3, abs=2e-4)
        # L_P: dmm_variants.model_L's closed form on the eigenvalues of C = D_t^-1/2 T D_t^-1/2
        lam = torch.linalg.eigvalsh(T / (Dt.sqrt()[:, None] * Dt.sqrt()[None, :])).flip(0)
        k, d = KP.numel(), q.numel()
        lb = lam[k:]
        assert e["L_P"][name] == pytest.approx(1 - (((k + lb.sum() ** 2 / (lb ** 2).sum()) / d) ** 0.5).item(),
                                               rel=2e-3, abs=2e-4)
        assert (mlt - 1).abs().max() > 1e-3 and abs(e["J_M"][name] - e["J_P"][name]) > 1e-5     # M is not P here
        n += 1
    assert n == 6


def test_j_is_zero_when_the_shadow_is_the_dense_metric_itself():
    """Td with C = I + U(K - I)Uᵀ exactly (unit diagonal: Hadamard columns, Σ(K - 1) = 0) and the P shadow set to
    that U, K: the low-rank metric IS the dense one, J_P = 0 and cosT_P = 1; the diagonal's J is not 0."""
    m, o = _sh()
    _grads(m, 1); o.step()                       # momenta
    d, kt = 64, 4
    U0 = _hadamard(d)[:, 1:1 + kt]
    K0 = torch.tensor([3.0, 0.5, 0.3, 0.2], dtype=torch.float64)
    Dg = 0.3 + 0.7 * torch.rand(d, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    # C of Td = diag(x)^1/2-congruence of (Td / τ + δ I): choose Td so that C = R exactly: Td/τ = D_r^1/2 R D_r^1/2 - δ I
    x = Dg / Dg.max()
    Dr = x + DELTA
    Td = Dr.sqrt()[:, None] * _rhat(U0, K0) * Dr.sqrt()[None, :] - DELTA * torch.eye(d, dtype=torch.float64)
    n = 0
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        if s["Td"].shape[-1] != d:
            continue
        sm = o._lr_store_m[(gkey, side)]
        k = s["K"].shape[1]
        Uf = torch.linalg.qr(torch.cat([U0, torch.randn(d, k - kt, dtype=torch.float64)], 1)).Q     # pad to k, K = 1
        Uf[:, :kt] = U0
        s["Td"][j].copy_(Td)
        o.pair_state[i][dkey].copy_(Td.diagonal())
        o._set_U(s, [j], Uf.float().unsqueeze(0))
        s["K"][j].copy_(torch.cat([K0, torch.ones(k - kt, dtype=torch.float64)]))
        o._shadow_recs = []
        o._dense_refresh(s, [j], (idxs, side, dkey, sm))
        rec = o._shadow_recs[-1]
        assert abs(rec["J_P"]) < 2e-5 and abs(rec["cosT_P"] - 1) < 2e-5
        assert rec["J_diag"] > 0.02 and rec["cosT_diag"] < 0.9999
        n += 1
    assert n >= 2


def test_j_m_equals_j_p_when_the_multiplier_is_one_and_the_shadows_share_u_k():
    """Up to and including M's first refresh no MM step has run (xd is exact only after a re-seed): mlt = 1, and M
    differs from P only by its top-λ (not KL) selection of the k Ritz pairs. With P's U, K written into M, the two
    scores coincide."""
    m, o = _sh()
    _run(m, o, 1, 6); _force(o)
    for sm in o._lr_store_m.values():
        assert bool((sm["mlt"] == 1).all()) and bool((sm["mmn"] == 0).all()) and bool((sm["nref"] == 1).all())
    o._shadow_reset()                            # M <- P's sketch state, mlt = 1
    o._shadow_recs = []
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        o._dense_refresh(s, [j], (idxs, side, dkey, o._lr_store_m[(gkey, side)]))
    assert len(o._shadow_recs) == 6
    for rec in o._shadow_recs:
        assert rec["J_M"] == pytest.approx(rec["J_P"], rel=1e-5, abs=1e-6)
        assert rec["cosT_M"] == pytest.approx(rec["cosT_P"], rel=1e-5, abs=1e-6)
        assert rec["J_P"] > 1e-3


@pytest.mark.parametrize("state,ny", [("fp32", "dense"), ("compact", "resid8")])
def test_m_shadow_is_the_state_of_a_real_diag_mm_run(state, ny):
    """The sketch, the diagonals and the MM learner depend on the gradient stream only (not on the parameters), so
    the M shadow of a dense run must be the low-rank state of a lowrank_diag_mm run fed the same gradients."""
    kw = dict(state=state, ny=ny, lowrank_refresh_every=4, lowrank_sketch_stride=2, lowrank_diag_mm_gamma=0.5)
    (ms, osh), (mr, omm) = _sh(**kw), _opt(dense=False, lowrank_diag_mm=True, **kw)
    _run(ms, osh, 1, 17); _run(mr, omm, 1, 17)
    for key, sm in osh._lr_store_m.items():
        sr = omm._lr_store[key]
        assert int(sm["mmn"].min()) >= 3 and (sm["mlt"] - 1).abs().max() > 1e-2
        for x in ("mlt", "xd", "mmA", "mmB", "K", "Dw"):
            torch.testing.assert_close(sm[x], sr[x], rtol=1e-5, atol=1e-6)
        for x in ("mmn", "xdok", "nref"):
            assert torch.equal(sm[x], sr[x])
        torch.testing.assert_close(osh._ny_get(sm), omm._ny_get(sr), rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(osh._U(sm), omm._U(sr), rtol=1e-4, atol=1e-5)


def test_shadow_is_not_checkpointed_and_restarts_from_the_loaded_polon_sketch(tmp_path):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _PeftLikeWrapper
    kw = dict(state="compact", ny="resid8", lowrank_refresh_every=4)
    src_model = _PeftLikeWrapper(Tiny())
    _, src = _sh(model=src_model.inner, **kw)
    _run(src_model.inner, src, 1, 10)
    assert not any(k.startswith(tuple(f"lr{x}_" for x in LR.DMM_STATE)) for st in src.pair_state.values() for k in st)
    ckpt = ckpt_dir_for_step(tmp_path / "sh", step=10)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=10, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    for dense_shadow in (True, False):           # the checkpoint is a plain lowrank_dense_ref one
        dst_model = _PeftLikeWrapper(Tiny())
        _, dst = _opt(model=dst_model.inner, lowrank_dense_shadow=dense_shadow, **kw)
        load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
        for key, sm in dst._lr_store_m.items():
            sp = dst._lr_store[key]
            assert bool((sm["mlt"] == 1).all()) and bool((sm["xdok"] == 0).all()) and bool((sm["mmn"] == 0).all())
            for x in ("K", "Dw", "nref", "gstep", "Uq", "Nyq", "Nyc"):
                assert torch.equal(sm[x], sp[x])
        _run(dst_model.inner, dst, 11, 14); _run(src_model.inner, src, 11, 14)
        for a, b in zip(src_model.inner.parameters(), dst_model.inner.parameters()):
            assert torch.equal(a, b)             # the resumed trajectory is the dense run's either way
        if dense_shadow:
            assert dst.last_dense_shadow["step"] == 12
        src_model = _PeftLikeWrapper(Tiny())     # a fresh source for the second pass
        _, src = _sh(model=src_model.inner, **kw)
        _run(src_model.inner, src, 1, 10)


@pytest.mark.parametrize("kw,match", [
    (dict(dense=False), "lowrank_dense_shadow requires lowrank_dense_ref"),
    (dict(lowrank_probe="gauss"), "MM shadow.*lowrank_probe='rademacher'"),
    (dict(lowrank_diag_mm_gamma=1.0), "MM shadow.*lowrank_diag_mm_gamma"),
    (dict(lowrank_diag_mm=True), "mutually exclusive"),
])
def test_shadow_refuses_unsupported_configurations(kw, match):
    with pytest.raises(ValueError, match=match):
        _sh(**kw)


def test_shadow_cli_flags_round_trip_and_are_never_dropped():
    from lora_playground.optim import build_optimizer
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import make_parser
    P = make_parser()
    assert P.parse_args([]).lowrank_dense_shadow is False
    a = P.parse_args(["--lowrank_dense_ref", "--lowrank_dense_shadow", "--lowrank_diag_mm_gamma", "0.5"])
    assert a.lowrank_dense_shadow is True and a.lowrank_diag_mm_gamma == 0.5
    assert P.parse_args(["--lowrank_dense_shadow", "--no-lowrank_dense_shadow"]).lowrank_dense_shadow is False
    assert "lowrank_dense_shadow" in CONFIG_FIELDS

    def build(**kw):
        torch.manual_seed(0)
        return build_optimizer(Tiny(), optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", lowrank_rank=6, lowrank_oversample=8,
                               lowrank_probe="rademacher", polar_method="polar_express", muon_ns_steps=8, **kw)
    assert build(lowrank_dense_ref=True).lowrank_dense_shadow is False
    o = build(lowrank_dense_ref=True, lowrank_dense_shadow=True, lowrank_diag_mm_gamma=0.5)
    assert o.lowrank_dense_shadow is True and o.lowrank_diag_mm_gamma == 0.5 and len(o._lr_store_m) == len(o._lr_store) == 4
    with pytest.raises(ValueError, match="requires lowrank_dense_ref"):
        build(lowrank_dense_shadow=True)


def test_level_diagnostics_reproduce_the_mm_steps_z_on_a_stationary_stream():
    """Stationary rows, many probes (p = 32) and a short EMA (cb = 0.9: nothing of the re-seeded R̂ is left after a
    100-step window, so the sketched matrix is the dense EMA in the old coordinates): the exact leftover level
    tr(H²) / tr(H) at (Dw_old, U_old) is the z `_dmm_step` used, Σh exactly and Σq within probe noise."""
    from torch import nn
    from tests.test_dense_ref import _stream
    from tests.test_lowrank_refresh_cholqr import PROD
    cov = {}
    for d in (64, 48):
        g = torch.Generator().manual_seed(d)
        U0 = torch.linalg.qr(torch.randn(d, 3, generator=g, dtype=torch.float64)).Q
        K0 = torch.tensor([30.0, 15.0, 8.0], dtype=torch.float64)
        cov[d] = (_rhat(U0, K0.sqrt()) * (0.5 + torch.rand(d, generator=g, dtype=torch.float64)).sqrt()[None, :]).float()
    grads = _stream(cov)
    torch.manual_seed(0)
    m = Tiny()
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    o = LR(m, lr=1e-3, **{**PROD, "curvature_beta": 0.9}, lowrank_rank=6, lowrank_oversample=32,
           lowrank_probe="rademacher", precond="one-sided", lowrank_refresh_every=100, lowrank_dense_ref=True,
           lowrank_dense_shadow=True, lowrank_state="fp32")
    _run(m, o, 1, 300, grads)
    e = o.last_dense_shadow
    assert e["step"] == 300 and len(e["z_used"]) == 6
    for name, z in e["z_used"].items():
        assert e["h_ratio"][name] == pytest.approx(1.0, abs=2e-3) and e["h_clamp_frac"][name] == 0.0
        assert e["q_ratio"][name] == pytest.approx(1.0, abs=0.25)
        assert z == pytest.approx(e["z_exact_old_M"][name], rel=0.25)
        assert e["sum_q"][name] / e["sum_h"][name] == pytest.approx(z, rel=1e-5)
        assert e["u_defect_M"][name] < 1e-4 and e["mlt_logstd"][name] > 0


# ── candidate formulations (idea A / B closed forms; static helpers in float64) ──────────────────────────────────────

def _spd(d, seed):
    g = torch.Generator().manual_seed(seed)
    V = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64)).Q
    lam = torch.cat([torch.tensor([40.0, 25.0, 12.0, 6.0], dtype=torch.float64),
                     0.2 + 1.5 * torch.rand(d - 4, generator=g, dtype=torch.float64)])
    C = (V * lam) @ V.T
    s = C.diagonal().rsqrt()
    return C * s[:, None] * s[None, :]              # unit diagonal, as the dense C


def _J(C, X):
    XC = X @ C
    return (1 - XC.diagonal().sum() / (C.shape[0] * (XC * XC.T).sum()).sqrt()).item()


def _stats(C, Om):
    CO = C @ Om
    return Om.T @ CO, CO.T @ CO, C.shape[0], C.square().sum()


def _x0(S, k):
    th, V = torch.linalg.eigh(S)
    sel = torch.argsort(th - 1 - th.log(), descending=True)[:k]
    return (V[:, sel] * (1 / th[sel] - 1)) @ V[:, sel].T, V, sel


def test_idea_a_on_an_exact_invariant_subspace_is_polons_form_at_the_optimal_level():
    d, m = 40, 6
    C = _spd(d, 0)
    lam, V = torch.linalg.eigh(C)
    Om, lt, lb = V[:, -m:], lam[-m:], lam[:-m]
    S, Z, t1, t2 = _stats(C, Om)
    w0, W, ok = LR._idea_a_fit(S, Z, t1, t2)
    assert ok and w0.item() == pytest.approx((lb.sum() / lb.square().sum()).item(), rel=1e-9)        # S1 / S2
    torch.testing.assert_close(W, torch.diag(1 / lt - w0), rtol=1e-8, atol=1e-10)                    # no leakage term
    JA = LR._idea_j(S, Z, d, t2, w0, W)
    assert JA == pytest.approx(1 - ((m + lb.sum() ** 2 / lb.square().sum()) / d).sqrt().item(), abs=1e-10)   # model_L
    assert JA == pytest.approx(_J(C, w0 * torch.eye(d, dtype=torch.float64) + Om @ W @ Om.T), abs=1e-10)
    wb0, wb = LR._idea_b_fit(Om, C @ Om, t1, t2)                                                     # idea B coincides
    torch.testing.assert_close(wb / wb0, (1 / lt) / w0, rtol=1e-7, atol=0)
    # constrained forms: nothing to gain over the baseline on an invariant subspace (W* = W0)
    one = torch.ones((), dtype=torch.float64)
    W0, Vr, sel = _x0(S, m)
    for diag in (False, True):
        B = Vr if diag else torch.eye(m, dtype=torch.float64)
        Wc, t = LR._idea_c_fit(B.T @ S @ B, B.T @ Z @ B, B.T @ W0 @ B, one, diag=diag)
        assert t == 1.0
        torch.testing.assert_close(B @ Wc @ B.T, W0, rtol=1e-8, atol=1e-10)


def test_constrained_ideas_never_lose_to_the_baseline_and_a_is_optimal_in_its_family():
    d, m, k = 40, 9, 6
    one = torch.ones((), dtype=torch.float64)
    for seed in range(4):
        C = _spd(d, 1 + seed)
        lam, V = torch.linalg.eigh(C)
        g = torch.Generator().manual_seed(7 + seed)
        Om = torch.linalg.qr(V[:, -m:] + 0.35 * torch.randn(d, m, generator=g, dtype=torch.float64)).Q   # inexact Ω
        S, Z, t1, t2 = _stats(C, Om)
        W0, Vr, sel = _x0(S, k)
        J0 = LR._idea_j(S, Z, d, t2, one, W0)
        assert J0 == pytest.approx(_J(C, torch.eye(d, dtype=torch.float64) + Om @ W0 @ Om.T), abs=1e-10)
        Jc = {}
        for rk, B in (("k", Vr[:, sel]), ("m", Vr)):
            Sb, Zb, W0b = B.T @ S @ B, B.T @ Z @ B, B.T @ W0 @ B
            for nm, diag in (("cA", False), ("cB", True)):
                Wb, t = LR._idea_c_fit(torch.diag(Sb.diagonal()) if diag else Sb, Zb, W0b, one, diag=diag)
                W = B @ Wb @ B.T
                assert (W * S).sum().item() == pytest.approx((W0 * S).sum().item(), rel=1e-9)     # numerator kept
                assert torch.linalg.eigvalsh(W)[0] + 1 > 0                                        # deployable
                Jc[nm, rk, t] = LR._idea_j(S, Z, d, t2, one, W)
        vals = {(nm, rk): v for (nm, rk, t), v in Jc.items()}
        full = {(nm, rk) for (nm, rk, t) in Jc if t == 1.0}
        for key, v in vals.items():
            assert v <= J0 + 1e-12, key                                # the guarantee, bound active or not
        for rk in ("k", "m"):
            if {("cA", rk), ("cB", rk)} <= full:
                assert vals["cA", rk] <= vals["cB", rk] + 1e-12       # A ⊇ B in the same Ritz basis
        assert vals["cA", "k"] < J0 - 1e-5                             # and it does gain on an inexact basis
        # unrestricted level: optimal in the family (no perturbation of (w0, W) improves on the closed form)
        w0, W, ok = LR._idea_a_fit(S, Z, t1, t2)
        JA = LR._idea_j(S, Z, d, t2, w0, W)
        tau = torch.linalg.solve(S, Z)
        al, be = t1 - tau.diagonal().sum(), t2 - (tau * tau.T).sum()
        assert ok and JA == pytest.approx(1 - ((m + al ** 2 / be) / d).sqrt().item(), abs=1e-10)
        assert JA <= min(vals.values()) + 1e-12
        for it in range(100):
            dW = torch.randn(m, m, generator=g, dtype=torch.float64)
            eps = 10.0 ** -(1 + it % 4)
            Jp = LR._idea_j(S, Z, d, t2, w0 * (1 + eps * torch.randn((), generator=g, dtype=torch.float64)),
                            W + eps * W.abs().max() * (dW + dW.T))
            assert Jp >= JA - 1e-12


def test_constrained_fit_respects_the_deployment_bound_by_line_search():
    """A statistic pair (S, Z) whose unconstrained minimizer leaves w0 I + W indefinite: the line search stops at
    the bound, keeps the trace constraint, and still does not lose to the baseline on g."""
    m = 5
    one = torch.ones((), dtype=torch.float64)
    S = torch.diag(torch.tensor([9.0, 4.0, 2.0, 1.0, 0.5], dtype=torch.float64))
    Z = S @ S + torch.diag(torch.tensor([0.0, 0.0, 0.0, 30.0, 0.0], dtype=torch.float64))       # heavy leakage on one
    W0 = torch.diag(1 / S.diagonal() - 1)
    g = lambda W: 2 * (W * Z).sum() + ((W @ S) * (W @ S).T).sum()
    Ws, t = LR._idea_c_fit(S, Z, W0, one)
    assert 0 < t < 1 and torch.linalg.eigvalsh(Ws)[0] + 1 >= min(LR.IDEA_POS_FLOOR, 0.5 * 0.1) - 1e-9
    assert (Ws * S).sum().item() == pytest.approx((W0 * S).sum().item(), rel=1e-9) and g(Ws) <= g(W0)


def test_idea_scores_in_the_event_and_next_interval_scores():
    """Stationary stream, short EMA, p = 32, three refreshes: all fields present with per-width and per-side-type
    medians; with exact statistics the constrained fits do not lose to the baseline, A <= B; the unrestricted
    dense-moment A is the family's floor; `_next` = last refresh's frozen candidates against this refresh's C."""
    from torch import nn
    from tests.test_dense_ref import _stream
    from tests.test_lowrank_refresh_cholqr import PROD
    cov = {}
    for d in (64, 48):
        g = torch.Generator().manual_seed(d)
        U0 = torch.linalg.qr(torch.randn(d, 3, generator=g, dtype=torch.float64)).Q
        K0 = torch.tensor([30.0, 15.0, 8.0], dtype=torch.float64)
        cov[d] = (_rhat(U0, K0.sqrt()) * (0.5 + torch.rand(d, generator=g, dtype=torch.float64)).sqrt()[None, :]).float()
    torch.manual_seed(0)
    m = Tiny()
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    o = LR(m, lr=1e-3, **{**PROD, "curvature_beta": 0.9}, lowrank_rank=6, lowrank_oversample=32,
           lowrank_probe="rademacher", precond="one-sided", lowrank_refresh_every=100, lowrank_dense_ref=True,
           lowrank_dense_shadow=True, lowrank_state="fp32")
    grads = _stream(cov)
    _run(m, o, 1, 200, grads)
    e2 = o.last_dense_shadow
    # an independent J_P_next for step 300: polon's U, K as they stand after the step-200 refresh
    frozen = {(gkey, side, j): (o._U(s)[j].double().clone(), s["K"][j].double().clone())
              for idxs, gkey, side, dkey, s, j, i in _members(o)}
    _run(m, o, 201, 300, grads)
    e = o.last_dense_shadow
    assert e2["step"] == 200 and e["step"] == 300
    fam = [f"{nm}_{src}_{rk}" for nm in ("cA", "cB", "A") for src in ("sk", "ex") for rk in ("k", "m")]
    names = ["X0_sk", "X0_ex"] + fam + [f"A_{src}_{rk}_pos" for src in ("sk", "ex") for rk in ("k", "m")]
    keys = [f"J_{n}" for n in names] + [f"J_{n}_next" for n in names] + [
        "J_P_next", "J_M_next", "J_A_new_ex", "J_B_new_ex", "J_topk_ex", "t2_ratio", "A_w0_sk_m", "A_w0_ex_m",
        "A_minev_sk_m", "A_clamp_sk_m", "cA_t_sk_k", "cB_t_ex_m"]
    for key in keys:
        assert len(e[key]) == 6 and all(v is not None for v in e[key].values()), key
        assert f"{key}_med_d64" in e, key
    assert {"A_clamp_sk_m_frac", "J_cA_sk_k_med_l1.A", "J_cA_sk_k_next_med_l2.B", "J_P_next_med_l3.A"} <= e.keys()
    tol = 2e-4
    for n in e["J_P"]:
        for rk in ("k", "m"):
            assert e[f"J_cA_ex_{rk}"][n] <= e["J_X0_ex"][n] + tol and e[f"J_cB_ex_{rk}"][n] <= e["J_X0_ex"][n] + tol
            if e[f"cA_t_ex_{rk}"][n] == 1.0 and e[f"cB_t_ex_{rk}"][n] == 1.0:
                assert e[f"J_cA_ex_{rk}"][n] <= e[f"J_cB_ex_{rk}"][n] + tol
            assert e[f"J_A_ex_{rk}"][n] <= e[f"J_cA_ex_{rk}"][n] + tol          # dense-moment level: the floor
            assert e[f"J_A_ex_{rk}"][n] <= e[f"J_A_sk_{rk}"][n] + tol and e[f"J_A_ex_{rk}"][n] <= e[f"J_A_ex_{rk}_pos"][n] + tol
        assert e["J_A_ex_m"][n] <= e["J_A_ex_k"][n] + tol and e["L_P"][n] <= e["J_topk_ex"][n] + tol
        assert e["J_A_new_ex"][n] <= e["J_B_new_ex"][n] + tol <= e["J_P"][n] + 2e-3
        assert e["J_cA_sk_k"][n] < e["J_diag"][n] and 0.6 < e["t2_ratio"][n] < 1.6
    # J_P_next: the frozen polon metric of step 200 against the dense metric of step 300 (canonical function)
    n = 0
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        name = f"{o._shadow_names[i]}.{side}"
        q = o.pair_state[i][dkey].double()
        T = _dense_metric_ref(s["Td"][j].double(), q, DELTA)
        U, K = frozen[(gkey, side, j)]
        assert e["J_P_next"][name] == pytest.approx(mo.surrogate_jt(T, (q / q.max() + DELTA).sqrt(), U, K),
                                                    rel=2e-3, abs=2e-4)
        n += 1
    assert n == 6 and len(o._shadow_next) == 6
    # retrospective oracles: best core + level on the bases fixed at step 200, from the dense C of step 300
    for key in ("J_A_retro_k", "J_A_retro_m", "J_A_retro_m_pos", "J_Apol_retro", "J_Bpol_retro", "w0_A_retro_m",
                "w0_Apol_retro", "w0_Bpol_retro", "w0_A_sk", "w0_A_ex", "J_topk_opt_ex"):
        assert len(e[key]) == 6 and all(v is not None for v in e[key].values()) and f"{key}_med_d64" in e, key
    assert "J_Apol_retro_med_l1.A" in e and "w0_A_sk_med_l2.B" in e
    for n_ in e["J_P"]:
        assert e["J_Apol_retro"][n_] <= e["J_Bpol_retro"][n_] + tol <= e["J_P_next"][n_] + 2e-3
        assert e["J_A_retro_m"][n_] <= e["J_A_retro_k"][n_] + tol
        for nm in ("A_sk_m", "A_ex_m", "cA_sk_m", "cB_sk_m", "X0_sk"):
            assert e["J_A_retro_m"][n_] <= e[f"J_{nm}_next"][n_] + tol          # the oracle on that basis
        for nm in ("cA_sk_k", "cB_sk_k", "cA_ex_k", "X0_ex"):
            assert e["J_A_retro_m"][n_] <= e[f"J_{nm}_next"][n_] + tol
        assert e["w0_A_ex"][n_] == e["A_w0_ex_m"][n_] and e["J_topk_opt_ex"][n_] == e["L_P"][n_]
        assert e["J_bestk_ex"][n_] <= e["J_topk_opt_ex"][n_] + 1e-6 and 0 <= e["bestk_nbottom"][n_] <= 6
        assert e["bestk_bound_binds"][n_] == 0.0
    assert all("J_P_next" in e2 and v is not None for v in e2["J_cA_sk_k_next"].values())


def test_bestk_reference_is_the_brute_force_best_eigen_subset():
    """C = diag(1, 4, 4), k = 1: correcting the eigenvalue 1 flattens everything (J = 0); the top-1 reference does
    not. Checked through the event on a member whose Td is set so that C has a chosen spectrum."""
    import itertools
    m, o = _sh()
    _grads(m, 1); o.step()
    d = 64
    g = torch.Generator().manual_seed(3)
    lam = torch.cat([torch.tensor([0.05, 0.1, 0.2]), torch.full((d - 3,), 1.0) + 0.3 * torch.rand(d - 3, generator=g)])
    H = _hadamard(d)
    lam = (lam * d / lam.sum()).double()                 # trace d; Hadamard eigenvectors: unit diagonal
    C = (H * lam) @ H.T
    for idxs, gkey, side, dkey, s, j, i in _members(o):
        if s["Td"].shape[-1] != d:
            continue
        k = s["K"].shape[1]
        Td = (1 + DELTA) * C - DELTA * torch.eye(d, dtype=torch.float64)        # x = 1, D_r = 1 + δ: C exactly
        s["Td"][j].copy_(Td)
        o.pair_state[i][dkey].fill_(1.0)
        sm = o._lr_store_m[(gkey, side)]
        pre = {"js": [j], "P": o._shadow_pre(s, [j], idxs, side), "M": o._shadow_pre(sm, [j]), "mm": None}
        pre["P"]["Y"] = (C.float() @ torch.cat([pre["P"]["U"][0], pre["P"]["G"][0]], 1)).unsqueeze(0)
        o._shadow_recs = []
        o._dense_refresh(s, [j], (idxs, side, dkey, sm, pre))
        rec = o._shadow_recs[-1]
        ls = lam.sort().values
        best = min((1 - ((k + ls[nb:d - k + nb].sum() ** 2 / (ls[nb:d - k + nb] ** 2).sum()) / d).sqrt().item(), nb)
                   for nb in range(k + 1))
        assert rec["bestk_nbottom"] == best[1] and best[1] == 3          # the three small eigenvalues, then the top
        assert rec["J_bestk_ex"] == pytest.approx(best[0], abs=2e-5) and rec["J_bestk_ex"] < rec["J_topk_opt_ex"] - 1e-3
        break
    else:
        raise AssertionError("no d = 64 member")
