"""Oracle r-side / d-side reshaping of DiMuon directions in the CE toy (scripts/toy/ce_rside_oracle.py).

1. The r-side linear term and exact GN quadratic form equal autograd's <g_W, U(theta)> and E_x[dz^T Hs dz] (dz the JVP
   of the logits along the merged change U(theta)) on a tiny problem in float64, for both LoRA pairs.
2. The d-side linear term is exact; its sampled-label Fisher converges to the exact GN form.
3. The size metrics N give ||U(theta)||_F^2.
4. The solver: Newton q <= q(theta_I) and <= q(random); TR sits on ||U|| = rho with q <= the base and random
   steps of that size; with H = I (linear term only) Newton = b = the closed-form projection of the population
   gradient (X* = s B^T G Dh^T, Y* = s Eh^T G A^T), and with H = N = I the TR step is rho b / ||b||.
5. In the runner: the scalar oracle reproduces dimuon_mfro's trajectory up to the first step with c* < 0, the r-side oracle
   changes it, and every oracle probe has q_tr <= q_base and q_newton <= q_base.
"""
import argparse
import os
import sys

import pytest
import torch

TOY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "toy")
DT = torch.float64


@pytest.fixture(scope="module")
def mods():
    sys.path.insert(0, TOY)   # scripts/toy holds sibling-importing scripts, not a package (as tests/test_kfac_rside.py)
    import ce_rside_oracle as ro
    import lora_teacher_ce as ce
    import lora_teacher_ce_batched as tb
    yield ro, ce, tb
    sys.path.remove(TOY)


def tiny_ns(ce, **over):
    ap = argparse.ArgumentParser()
    ce.add_args(ap)
    a_ = ap.parse_args([])
    a_.__dict__.update(dict(N=400, d_in=12, d_h=10, V=16, r=3, kstar=3, k=3, oversample=3, n_eval=256,
                            base_scale=1.0, delta_scale=0.3, T_ref=0))
    a_.__dict__.update(over)
    return a_


@pytest.fixture(scope="module")
def setup(mods):
    """A tiny problem in float64 with nonzero B, a population sample, and both pairs' (A, B, Dh, Eh)."""
    ro, ce, tb = mods
    c = tiny_ns(ce, seed=0)
    pb = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v)
          for k, v in ce.make_problem(c, "cpu").items()}
    g = torch.Generator().manual_seed(1)
    s = 0.7
    pairs = []
    for d_in, d_out in ((c.d_in, c.d_h), (c.d_h, c.V)):
        A = torch.randn(c.r, d_in, generator=g, dtype=DT) / d_in ** 0.5
        B = 0.3 * torch.randn(d_out, c.r, generator=g, dtype=DT)
        Dh = torch.randn(c.r, d_in, generator=g, dtype=DT)
        Eh = torch.randn(d_out, c.r, generator=g, dtype=DT)
        pairs.append((A, B, Dh / Dh.norm(), Eh / Eh.norm()))
    x, pstar = ce.sample(pb, c, 3000, torch.Generator().manual_seed(2), "cpu")
    x, pstar = x.double(), pstar.double()
    M1 = pb["W1"] + s * pairs[0][1] @ pairs[0][0]
    M2 = pb["W2"] + s * pairs[1][1] @ pairs[1][0]
    return dict(c=c, pb=pb, s=s, pairs=pairs, x=x, pstar=pstar, M1=M1, M2=M2)


def _logits(st, M1, M2):
    return (st["x"] @ M1.T) @ M2.T + st["pb"]["b"][None]


def _pop_terms(st, slot, U):
    """Autograd reference: <g_W, U> of the population soft-label CE and E[dz^T Hs dz], dz = JVP along U."""
    M = [st["M1"].clone().requires_grad_(True), st["M2"].clone().requires_grad_(True)]
    z = _logits(st, *M)
    L = -(st["pstar"] * torch.log_softmax(z, -1)).sum(-1).mean()
    gW = torch.autograd.grad(L, M[slot])[0]
    Ms = [st["M1"], st["M2"]]
    _, dz = torch.func.jvp(lambda W: _logits(st, *[W if k == slot else Ms[k] for k in (0, 1)]), (Ms[slot],), (U,))
    p = torch.softmax(_logits(st, *Ms), -1)
    quad = ((p * dz * dz).sum(1) - (p * dz).sum(1) ** 2).mean()
    return (gW * U).sum().item(), quad.item()


def _inputs(st, slot):
    x = st["x"]
    h = x @ st["M1"].T
    p = torch.softmax(h @ st["M2"].T + st["pb"]["b"][None], -1)
    return (x if slot == 0 else h), p, p - st["pstar"]


@pytest.mark.parametrize("slot", [0, 1])
def test_rside_system_matches_autograd(mods, setup, slot):
    ro, _, _ = mods
    st = setup
    A, B, Dh, Eh = st["pairs"][slot]
    s = st["s"]
    u, p, e = _inputs(st, slot)
    K = torch.cat([B, Eh], 1)
    K = st["M2"] @ K if slot == 0 else K
    b, H = ro.rside_system(K, torch.cat([u @ Dh.T, u @ A.T], 1), p, e, s, chunk=700)
    N = ro.rside_metric(B, Eh, A, Dh, s)
    r = A.shape[0]
    g = torch.Generator().manual_seed(5)
    for _ in range(3):
        X, Y = torch.randn(r, r, generator=g, dtype=DT), torch.randn(r, r, generator=g, dtype=DT)
        th = torch.cat([X.reshape(-1), Y.reshape(-1)])
        U = s * (B @ X @ Dh + Eh @ Y @ A)
        lin, quad = _pop_terms(st, slot, U)
        assert abs((b @ th).item() - lin) < 1e-10 * (1 + abs(lin))
        assert abs((th @ H @ th).item() - quad) < 1e-9 * (1 + abs(quad))
        assert abs((th @ N @ th).item() - (U * U).sum().item()) < 1e-10 * (U * U).sum().item()
    # the sampled-label Fisher estimator (the d side's) agrees with the exact form to MC accuracy
    _, Hmc = ro.rside_system(K, torch.cat([u @ Dh.T, u @ A.T], 1), p, e, s, mc_labels=64,
                             gen=torch.Generator().manual_seed(9))
    th = torch.cat([torch.eye(r, dtype=DT).reshape(-1)] * 2)
    assert abs((th @ Hmc @ th) / (th @ H @ th) - 1) < 0.05


@pytest.mark.parametrize("slot", [0, 1])
def test_dside_system_matches_autograd(mods, setup, slot):
    ro, _, _ = mods
    st = setup
    A, B, Dh, Eh = st["pairs"][slot]
    s = st["s"]
    u, p, e = _inputs(st, slot)
    Kout = st["M2"] if slot == 0 else None
    K1 = B if Kout is None else Kout @ B
    v = (u @ A.T) @ Eh.T
    b, H = ro.dside_system(K1, Dh, Kout, u, v, p, e, s, torch.Generator().manual_seed(3), chunk=700, mc_labels=256)
    N = ro.dside_metric(B, Eh, A, Dh, s)
    g = torch.Generator().manual_seed(6)
    for _ in range(3):
        xd, yd = 1 + 0.5 * torch.randn(A.shape[1], generator=g, dtype=DT), 1 + 0.5 * torch.randn(B.shape[0], generator=g, dtype=DT)
        th = torch.cat([xd, yd])
        U = s * (B @ Dh * xd[None] + yd[:, None] * Eh @ A)
        lin, quad = _pop_terms(st, slot, U)
        assert abs((b @ th).item() - lin) < 1e-10 * (1 + abs(lin))
        assert abs((th @ H @ th).item() / quad - 1) < 0.05           # sampled-label Fisher vs exact GN
        assert abs((th @ N @ th).item() - (U * U).sum().item()) < 1e-10 * (U * U).sum().item()


def test_solver_bounds_and_closed_forms(mods, setup):
    ro, _, _ = mods
    st = setup
    slot = 1
    A, B, Dh, Eh = st["pairs"][slot]
    s = st["s"]
    u, p, e = _inputs(st, slot)
    b, H = ro.rside_system(torch.cat([B, Eh], 1), torch.cat([u @ Dh.T, u @ A.T], 1), p, e, s)
    N = ro.rside_metric(B, Eh, A, Dh, s)
    r = A.shape[0]
    th0 = torch.cat([torch.eye(r, dtype=DT).reshape(-1)] * 2)
    rho = 0.05
    sol = ro.solve(b[None], H[None], N[None], th0[None], rho, damp=1e-12)
    thN, thT = sol["theta_N"][0], sol["theta_TR"][0]
    q = lambda th: ro.qval(b, H, th).item()
    at = lambda th: th * (rho / ro.unorm(N, th).item())
    assert abs(ro.unorm(N, thT).item() - rho) < 1e-9 * rho
    assert q(thN) <= q(th0) + 1e-15 and q(thT) <= q(at(th0)) + 1e-15
    g = torch.Generator().manual_seed(7)
    for _ in range(20):
        thr = th0 + torch.randn(th0.shape, generator=g, dtype=DT)
        assert q(thN) <= q(thr) + 1e-15 and q(thT) <= q(at(thr)) + 1e-15
    # closed forms: H = I -> Newton = b = s (B^T G Dh^T, Eh^T G A^T); H = N = I -> TR = rho b / ||b||
    G = (e.T @ u) / u.shape[0]                                        # population gradient w.r.t. M2
    closed = torch.cat([(s * B.T @ G @ Dh.T).reshape(-1), (s * Eh.T @ G @ A.T).reshape(-1)])
    I = torch.eye(len(b), dtype=DT)
    solI = ro.solve(b[None], I[None], N[None], th0[None], rho, damp=0.0)
    torch.testing.assert_close(solI["theta_N"][0], closed, rtol=1e-10, atol=1e-13)
    solII = ro.solve(b[None], I[None], I[None], th0[None], rho, damp=0.0)
    torch.testing.assert_close(solII["theta_TR"][0], rho * b / b.norm(), rtol=1e-9, atol=1e-13)


def test_runner_oracle_arms(mods, monkeypatch):
    ro, ce, tb = mods
    monkeypatch.setattr(ro, "N_POP", 2048)
    monkeypatch.setattr(ro, "POP_CHUNK", 1024)
    monkeypatch.setattr(ro, "DIAG_POINTS", 10 ** 6)   # a probe every step
    rec = [i / 10 for i in range(1, 11)]
    opts = ("dimuon_mfro", "dimuon_scalaroracle_mfro", "dimuon_rsideoracle_mfro", "dimuon_rsideoracletr_mfro",
            "dimuon_dsideoracle_mfro", "dimuon_dsideoracletr_mfro")
    cells = [tiny_ns(ce, opt=o, B=64, m=16, N=6400, lr=0.05, seed=0, beta1=0.9) for o in opts]   # few c* < 0
    res = {r["opt"]: r for r in tb.run_batch(cells, "cpu", rec)}
    base = res["dimuon_mfro"]
    for o in opts[1:]:
        r = res[o]
        orc = [p for p in r["probes"] if p["kind"] == "oracle"]
        T = cells[0].N // cells[0].B
        assert len(orc) == 2 * T and {p["slot"] for p in orc} == {"m1", "m2"} and r["mfro_steps"] == 2 * T
        tol = 1e-9
        assert all(p["q_tr"] <= p["q_base"] + tol * abs(p["q_base"]) + 1e-14 for p in orc), o
        assert all(p["q_newton"] <= p["q_base"] + tol * abs(p["q_base"]) + 1e-14 for p in orc), o
        dk = max(abs(k1 - k2) for (_, k1, _), (_, k2, _) in zip(base["curve"], r["curve"]))
        if o == "dimuon_scalaroracle_mfro":
            # the base step, rescaled identically, up to the first step with c* < 0 (then its negative)
            flip = min([p["step"] for p in orc if p["c_star"] < 0], default=T + 1)
            pre = [(k1, k2) for (t, k1, _), (_, k2, _) in zip(base["curve"], r["curve"]) if t < flip]
            assert len(pre) >= 2 and max(abs(k1 - k2) for k1, k2 in pre) < 1e-6
            if flip <= T:
                assert dk > 1e-6
        else:
            assert dk > 1e-5, (o, dk)
