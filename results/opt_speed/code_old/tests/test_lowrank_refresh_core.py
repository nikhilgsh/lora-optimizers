"""--lowrank_refresh_core {eigh, ns} (LowRankCurvatureWhitenLoRA._refresh_members / _ns_core).

"eigh" (default) keeps the top-k eigenpairs of the l x l Rayleigh-Ritz matrix Kfull (U, diagonal K); "ns" forms no
eigendecomposition: the dropped (l - k)-subspace by inverse subspace iteration on H + cI, H = Kfull + Kfull^-1 - 2I,
U = Qg Z, a k x k core Kc = Zᵀ Kfull Z and Kh = Kc^-1/2 by Gram Newton-Schulz.

Checked: the default is "eigh" and allocates no matrix core; _ns_core on a planted spectrum (Kfull eigenvalues on both
sides of 1, a gap at the KL selection boundary) reproduces the eigh core's R̂ = I + U(K - I)Uᵀ and R̂^-1/2 to fp32
tolerance, with Uᵀ U = I; the full optimizer's forced refresh from one state agrees with the eigh core (realized
metric) when the iteration has converged; an "ns" checkpoint resumes bitwise; an "eigh" checkpoint resumes an "ns"
run with the same applied operator (Kc = diag K); an "ns" checkpoint refuses to resume an "eigh" run; incompatible
options refuse; the wrapper renders --lowrank_refresh_core explicitly (positional 51).
"""
import os
import stat
import subprocess
from pathlib import Path

import pytest
import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR, build_optimizer
from tests.test_lowrank_refresh_cholqr import PROD, Tiny

REPO = Path(__file__).resolve().parents[1]
WRAPPER = REPO / "scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh"


def _opt(core, precond="one-sided", state="fp32", steps=12, refresh_every=10 ** 9):
    torch.manual_seed(0)
    m = Tiny()
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    o = LR(m, lr=1e-2, **PROD, lowrank_rank=6, lowrank_oversample=8, lowrank_refresh_every=refresh_every,
           lowrank_state=state, precond=precond, lowrank_refresh_core=core)
    for t in range(1, steps + 1):
        g = torch.Generator().manual_seed(1000 + t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g) * (1 + torch.arange(p.shape[-1]) % 5)
        o.step()
    return m, o


def test_default_is_eigh_without_matrix_core():
    torch.manual_seed(0)
    o = LR(Tiny(), lr=1e-2, **PROD, lowrank_rank=6, lowrank_oversample=8)
    assert o.lowrank_refresh_core == "eigh" and not o._core_mat
    assert all("Kc" not in s for s in o._lr_store.values())
    assert not any(k.startswith("lrKc_") for st in o.pair_state.values() for k in st)


def _planted(n=3, d=40, ell=14, k=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    Qg = torch.linalg.qr(torch.randn(n, d, ell, generator=g))[0]
    V = torch.linalg.qr(torch.randn(n, ell, ell, generator=g))[0]
    # KL mass f = λ - 1 - log λ: kept {0.05, 0.1, 0.2, 3, 5, 8, 20, 60} (f >= 0.9), dropped near 1 (f <= 0.06)
    lam = torch.tensor([0.05, 0.1, 0.2, 3.0, 5.0, 8.0, 20.0, 60.0, 0.75, 0.85, 0.95, 1.05, 1.2, 1.35])
    lam = lam[torch.randperm(ell, generator=g)].expand(n, ell)
    Kfull = (V * lam.unsqueeze(-2)) @ V.transpose(-2, -1)
    Uw = torch.linalg.qr(torch.randn(n, d, k, generator=g))[0]          # an uninformed warm start
    return Qg, Kfull, Uw, lam, V


def _eigh_ref(Qg, lam, V, k, p):
    f = lam - 1 - lam.log()
    sel = f.argsort(-1, descending=True)[:, :k]
    Vk = torch.gather(V, 2, sel.unsqueeze(1).expand(-1, V.shape[1], -1))
    lk = torch.gather(lam, 1, sel)
    U = Qg @ Vk
    return (U * (lk ** p - 1).unsqueeze(1)) @ U.transpose(-2, -1)


@pytest.mark.parametrize("iters", [24, 48])
def test_ns_core_matches_eigh_on_planted_spectrum(iters, monkeypatch):
    monkeypatch.setattr(LR, "NS_SUBSPACE_ITERS", iters)
    torch.manual_seed(0)
    o = LR(Tiny(), lr=1e-2, **PROD, lowrank_rank=6, lowrank_oversample=8, lowrank_refresh_core="ns")
    Qg, Kfull, Uw, lam, V = _planted()
    U, Kc, Kh = o._ns_core(Qg, Kfull, Uw)
    eye = torch.eye(Kc.shape[-1])
    torch.testing.assert_close(U.transpose(-2, -1) @ U, eye.expand_as(Kc), rtol=0, atol=1e-5)
    for core, p in ((Kc, 1.0), (Kh, -0.5)):
        ref = _eigh_ref(Qg, lam, V, 8, p)
        got = U @ (core - eye) @ U.transpose(-2, -1)
        rel = (got - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)
        assert rel.max() < 2e-4, (p, rel)


@pytest.mark.parametrize("precond", ["one-sided", "product"])
@pytest.mark.parametrize("state", ["fp32", "compact"])
def test_forced_refresh_matches_eigh_when_converged(precond, state, monkeypatch):
    # From one optimizer state (no refresh yet, so both cores apply R̂ = I and the trajectories coincide up to the
    # matrix-vs-diagonal apply), one forced refresh. The warm start (the init's random U) is uninformed, so the
    # subspace iteration is run long; compact = U stored int8 (both cores read the quantized U).
    monkeypatch.setattr(LR, "NS_SUBSPACE_ITERS", 300)
    _, oe = _opt("eigh", precond, state)
    _, on = _opt("ns", precond, state)
    oe._lowrank_refresh(force=True)
    on._lowrank_refresh(force=True)
    tol = 1e-3 if state == "fp32" else 2e-2
    for i in range(3):
        for side in "AB":
            Re, Rn = oe.realized_dside_metric(i, side), on.realized_dside_metric(i, side)
            off = (Re - torch.diag(torch.diag(Re))).norm()
            assert ((Re - Rn).norm() / off).item() < tol, (i, side)


def test_ns_run_is_finite_and_refreshes():
    m, o = _opt("ns", steps=25, refresh_every=5)
    assert all(torch.isfinite(p).all() for p in m.parameters())
    for s in o._lr_store.values():
        assert (s["nref"] == 5).all()
        eye = torch.eye(s["Kc"].shape[-1])
        assert (s["Kc"] - eye).abs().amax() > 0
        # Kh = Kc^-1/2: Kh Kc Kh = I
        torch.testing.assert_close(s["Kh"] @ s["Kc"] @ s["Kh"], eye.expand_as(s["Kc"]), rtol=0, atol=2e-3)


@pytest.mark.parametrize("state", ["fp32", "compact"])
def test_ns_run_calls_no_eigendecomposition(state, monkeypatch):
    def banned(*a, **k):
        raise AssertionError("eigendecomposition / SVD called on the lowrank_refresh_core='ns' path")
    for name in ("eigh", "eigvalsh", "svd", "svdvals", "eig"):
        monkeypatch.setattr(torch.linalg, name, banned)
    m, o = _opt("ns", state=state, steps=12, refresh_every=4)
    o._lowrank_refresh(force=True)
    assert all(torch.isfinite(p).all() for p in m.parameters())


def test_ns_basis_fallback_matches_cholqr(monkeypatch):
    # the FᵀF Cholesky fallback (shifted CholQR2, no eigh) gives the same refresh as the Cholesky-QR basis
    _, oa = _opt("ns", steps=12)
    _, ob = _opt("ns", steps=12)
    real = torch.linalg.cholesky_ex
    calls = {"n": 0}

    def failing_ftf(M, *a, **k):     # per (group, side): call 1 = the Nystrom core, call 2 = FᵀF
        L, info = real(M, *a, **k)
        calls["n"] += 1
        return (L, torch.ones_like(info)) if calls["n"] == 2 else (L, info)
    oa._lowrank_refresh(force=True)
    for idxs, gkey in ob._lr_groups.items():
        for side, dkey in (("A", "Q"), ("B", "P")):
            calls["n"] = 0
            monkeypatch.setattr(torch.linalg, "cholesky_ex", failing_ftf)
            ob._refresh_members(idxs, list(range(len(idxs))), side, dkey, ob._lr_store[(gkey, side)], 13)
            monkeypatch.setattr(torch.linalg, "cholesky_ex", real)
    differ = 0
    for i in range(3):
        for side in "AB":
            Ra, Rb = oa.realized_dside_metric(i, side), ob.realized_dside_metric(i, side)
            off = (Ra - torch.diag(torch.diag(Ra))).norm()
            assert ((Ra - Rb).norm() / off).item() < 1e-3, (i, side)
            differ += int(not torch.equal(Ra, Rb))
    assert differ > 0          # the fallback branch ran (it is not bitwise the Cholesky-QR one)


def _ckpt_pair(tmp_path, src_core, dst_core, steps=7):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _PeftLikeWrapper, _ToyModel, _step_once

    def make(model, core):
        return build_optimizer(model, optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", lowrank_rank=2, lowrank_oversample=2,
                               lowrank_refresh_every=3, lowrank_state="compact", lowrank_refresh_core=core)

    def init(model):
        for p in model.parameters():
            nn.init.normal_(p, std=0.3)
        return model
    x, y = torch.randn(2, 8), torch.randn(2, 8)
    torch.manual_seed(0)
    src_model = _PeftLikeWrapper(init(_ToyModel()))
    src = make(src_model.inner, src_core)
    assert src.lowrank_refresh_core == src_core                 # reaches the class through build_optimizer
    for _ in range(steps):
        _step_once(src_model.inner, src, x, y)
    ckpt = ckpt_dir_for_step(tmp_path / "rc", step=steps)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=steps,
                    total_tokens=1, resume_segment=0, cfg_snapshot={"command": "test"})
    torch.manual_seed(99)
    dst_model = _PeftLikeWrapper(init(_ToyModel()))
    dst = make(dst_model.inner, dst_core)
    return (src_model, src), (dst_model, dst), ckpt, (x, y), load_checkpoint, _step_once


def test_ns_checkpoint_resume_is_bitwise(tmp_path):
    (sm, src), (dm, dst), ckpt, (x, y), load_checkpoint, _step_once = _ckpt_pair(tmp_path, "ns", "ns")
    load_checkpoint(ckpt, bare_model=dm, optimizer=dst, scheduler=None)
    for k, s in src._lr_store.items():
        for name in ("Kc", "Kh", "Uq", "Us", "Ny", "Dw", "nref"):
            assert torch.equal(s[name], dst._lr_store[k][name]), (k, name)
    for _ in range(5):                                          # refreshes at 9, 12
        _step_once(sm.inner, src, x, y)
        _step_once(dm.inner, dst, x, y)
    for (k, a), (_, b) in zip(sm.inner.named_parameters(), dm.inner.named_parameters()):
        assert torch.equal(a, b), k


def test_eigh_checkpoint_resumes_ns_with_the_same_operator(tmp_path):
    (sm, src), (dm, dst), ckpt, _, load_checkpoint, _ = _ckpt_pair(tmp_path, "eigh", "ns")
    load_checkpoint(ckpt, bare_model=dm, optimizer=dst, scheduler=None)
    for i in src.pair_state:
        for side in "AB":
            torch.testing.assert_close(dst.realized_dside_metric(i, side), src.realized_dside_metric(i, side),
                                       rtol=1e-6, atol=1e-6)
    for k, s in dst._lr_store.items():
        Kd = src._lr_store[k]["K"].clamp_min(1e-8)
        assert torch.equal(s["Kc"], torch.diag_embed(Kd))
        assert torch.equal(s["Kh"], torch.diag_embed(Kd.rsqrt()))


def test_ns_checkpoint_refuses_eigh_run(tmp_path):
    _, (dm, dst), ckpt, _, load_checkpoint, _ = _ckpt_pair(tmp_path, "ns", "eigh")
    with pytest.raises(ValueError, match="lowrank_refresh_core"):
        load_checkpoint(ckpt, bare_model=dm, optimizer=dst, scheduler=None)


@pytest.mark.parametrize("kw", [dict(lowrank_live_spectrum=True), dict(lowrank_floor_ref="lambda_max"),
                                dict(lowrank_dside_power=0.5), dict(lowrank_refresh_core="svd"),
                                dict(lowrank_refresh_basis="eigh")])
def test_refusals(kw):
    kw = {"lowrank_refresh_core": "ns", **kw}
    with pytest.raises(ValueError):
        LR(Tiny(), lr=1e-2, **PROD, lowrank_rank=6, lowrank_oversample=8, **kw)


def test_train_flag_and_guard():
    from lora_playground.train import build_optimizer_from_args, make_parser
    P = make_parser()
    assert P.parse_args([]).lowrank_refresh_core == "eigh"
    assert P.parse_args(["--lowrank_refresh_core", "ns"]).lowrank_refresh_core == "ns"
    a = P.parse_args(["--optimizer", "kl-diag-polar-lora", "--lowrank_refresh_core", "ns"])
    with pytest.raises(ValueError, match="kl-lowrank-polar-lora option"):
        build_optimizer_from_args(a, Tiny(), "kl-diag-polar-lora", None, None)


def _render(tmp_path, pos):
    stub = tmp_path / "python"
    out = tmp_path / "argv"
    stub.write_text(f'#!/bin/bash\nif [ "$1" = "-m" ]; then exec {os.environ.get("PYTHON_REAL", "python3")} "$@"; '
                    f'fi\nprintf "%s\\n" "$@" > {out}\n')
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "COMPILE": "0", "STEP_COMPILE_MODE": "off",
           "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / "ic")}
    env.pop("CHECKPOINT_DIR", None)
    r = subprocess.run(["bash", str(WRAPPER), *pos], env=env, cwd=REPO, capture_output=True, text=True)
    return r, (out.read_text().split("\n")[:-1] if r.returncode == 0 else None)


def _pos(**at):
    p = ["0.2", "kl-lowrank-polar-lora"] + [""] * 49            # 51 positionals; "" = wrapper default
    for i, v in at.items():
        p[int(i[1:]) - 1] = v
    return p


@pytest.fixture
def real_python(monkeypatch):
    import sys
    monkeypatch.setenv("PYTHON_REAL", sys.executable)


def test_wrapper_renders_core_explicitly(tmp_path, real_python):
    from lora_playground.train import make_parser
    for val, want in (("", "ns"), ("ns", "ns"), ("eigh", "eigh")):          # default ns (with fp32 state)
        r, argv = _render(tmp_path, _pos(p51=val))
        assert r.returncode == 0, r.stderr
        assert argv[argv.index("--lowrank_refresh_core") + 1] == want
        ns, _ = make_parser().parse_known_args(argv[1:])
        assert ns.lowrank_refresh_core == want
    r, _ = _render(tmp_path, _pos(p51="svd"))
    assert r.returncode == 2 and "lowrank_refresh_core (51)" in r.stderr, r.stderr


def test_ns_with_compact_state_refused():
    from lora_playground.train import build_optimizer_from_args, make_parser
    from tests.test_dimuon_lora import _TinyLoRAModel
    a = make_parser().parse_args(["--optimizer", "kl-lowrank-polar-lora", "--lowrank_refresh_core", "ns",
                                  "--lowrank_state", "compact"])
    with pytest.raises(ValueError, match="needs --lowrank_state fp32"):
        build_optimizer_from_args(a, _TinyLoRAModel(), "kl-lowrank-polar-lora", None, None)
