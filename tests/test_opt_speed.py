"""Dead-work removal in LowRankCurvatureWhitenLoRA (kl-lowrank-polar-lora) is bitwise: the precond_method="eigh" basis
refresh under precond one-sided (U_A/U_B unread). CPU, tiny tensors."""
import pytest
import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_dense_ref import _run
from tests.test_lowrank_refresh_cholqr import PROD, Tiny
from tests.test_lowrank_sketch_stride import _state_tensors

POLON = dict(precond_method="eigh", cw_merged_fro=True, lowrank_refresh_every=4, lowrank_refresh_warmup=True,
             lowrank_sketch_stride=1)
TRACK = dict(POLON, lowrank_track="oi", lowrank_track_start="first", lowrank_track_floor=True,
             lowrank_track_diag=True)
STEPS = 10


def _opt(**kw):
    """The polon recipe's live knobs on Tiny: PROD with precond one-sided and the given overrides."""
    torch.manual_seed(0)
    m = Tiny()
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    kw = {**PROD, **dict(lowrank_probe="rademacher", precond="one-sided", lowrank_rank=6, lowrank_oversample=8,
                         lowrank_state="fp32"), **kw}
    return m, LR(m, lr=1e-2, **kw)


def _pair(kw, attr):
    """(new, old) runs of STEPS steps: the old path forced through the test-only private attribute `attr`."""
    out = []
    for force in (False, True):
        m, o = _opt(**kw)
        if force:
            setattr(o, attr, True)
        _run(m, o, 1, STEPS)
        out.append((m, o))
    return out


def _assert_bitwise(new, old, skip=()):
    (m0, o0), (m1, o1) = new, old
    for (n, p0), (_, p1) in zip(m0.named_parameters(), m1.named_parameters()):
        assert torch.equal(p0, p1), n
    s0, s1 = _state_tensors(o0), _state_tensors(o1)
    assert s0.keys() == s1.keys()
    n_checked = 0
    for k in s0:
        if k.split(".")[-1] in skip:
            continue
        assert torch.equal(s0[k], s1[k]), k
        n_checked += 1
    assert n_checked > 0


@pytest.mark.parametrize("kw", [POLON, TRACK], ids=["polon", "track"])
def test_eigh_basis_refresh_is_skipped_bitwise_under_one_sided(kw):
    new, old = _pair(kw, "_force_u_refresh")
    assert new[1]._u_basis_unread() and not old[1]._u_basis_unread()
    eye = torch.eye(new[1].pair_state[0]["U_A"].shape[0])
    assert torch.equal(new[1].pair_state[0]["U_A"], eye)                  # never refreshed: keeps its init
    assert "U_A" in new[1].pair_state[0] and "U_B" in new[1].pair_state[0]  # checkpoint keys kept
    _assert_bitwise(new, old, skip=("U_A", "U_B"))


def test_eigh_basis_refresh_still_runs_off_the_one_sided_branch():
    _, o = _opt(precond_method="eigh", precond="product")
    assert not o._u_basis_unread()


# ── host syncs of the oi tracker (deferred checks, host-side gates) and the sketch reads it does not use ──
TRACK_BF16 = dict(TRACK, lowrank_track_u_dtype="bf16")
VARIANTS = {"track": TRACK, "track_bf16": TRACK_BF16, "track_resid8": dict(TRACK_BF16, lowrank_ny_store="resid8", lowrank_state="compact"),
            "track_shadow": dict(TRACK, lowrank_track_shadow="cand"),
            "track_sketch_start": dict(TRACK, lowrank_track_start="sketch")}


def _pair2(kw):
    out = []
    for force in (False, True):
        m, o = _opt(**kw)
        o._force_oi_sync = o._force_sketch_reads = force
        _run(m, o, 1, STEPS)
        out.append((m, o))
    return out


@pytest.mark.parametrize("name", list(VARIANTS))
def test_oi_deferred_checks_and_skipped_sketch_reads_are_bitwise(name):
    new, old = _pair2(VARIANTS[name])
    _assert_bitwise(new, old)
    assert new[1]._oi_defer is None                         # flushed by the step
    if new[1]._oi_first:
        assert len(new[1]._oi_all_on) > 0                   # the gates went host-side


def _corrupt(o, key, val, side="A"):
    st = next(v for (g, sd), v in o._lr_store.items() if sd == side)
    st[key].fill_(val)


NAN = float("nan")
INJECT = {   # (state key, value, error, message): each raised by the first check that sees it, in program order
    "U_nan": ("oiU", NAN, torch.linalg.LinAlgError, r"Gram of the orthogonal-iteration step not PD"),
    "level_neg": ("oil", -1e6, FloatingPointError, r"nonfinite or nonpositive tracked state at step 6, side A"),
    "m_nan": ("oim", NAN, FloatingPointError, r"lowrank_track_diag: nonfinite or nonpositive diagonal at step 6, "
                                              r"side A"),
}


@pytest.mark.parametrize("force", [False, True], ids=["deferred", "sync"])
@pytest.mark.parametrize("name", list(INJECT))
def test_injected_bad_tracker_state_raises_within_the_step(name, force):
    key, val, exc, match = INJECT[name]
    m, o = _opt(**TRACK)
    o._force_oi_sync = force
    _run(m, o, 1, 5)
    _corrupt(o, key, val)
    with pytest.raises(exc, match=match):
        _run(m, o, 6, 6)
    assert o._oi_defer is None
