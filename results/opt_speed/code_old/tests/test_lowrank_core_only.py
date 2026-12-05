"""lowrank_core_only (LowRankCurvatureWhitenLoRA, polon configuration, CPU).

Checked:
  * off is bitwise the step without the option;
  * on equals the unmodified optimizer whose sketch U block is replaced, just before the refresh, by its projection
    onto span(U) on pairs with an estimated U: same U, K after that refresh and the same parameters one step later;
    the first refresh (no estimated U yet) is untouched, and the projection does change the refreshed U.
"""
import torch

from tests.test_fold_mfro_state import _opt
from tests.test_lowrank_sketch_stride import _grads, _state_tensors

KW = dict(lowrank_state="fp32", lowrank_refresh_every=3, curvature_beta=0.9)


def test_off_is_bitwise_default():
    m0, o0 = _opt(**KW)
    m1, o1 = _opt(**KW, lowrank_core_only=False)
    for t in range(1, 8):
        _grads(m0, t); o0.step()
        _grads(m1, t); o1.step()
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)
    s0, s1 = _state_tensors(o0), _state_tensors(o1)
    for k in s0:
        assert torch.equal(s0[k], s1[k]), k


def _project_u_block(o):
    for s in o._lr_store.values():
        U = o._U(s)
        k = U.shape[-1]
        Y = s["Ny"]
        proj = U @ torch.linalg.solve(U.transpose(-2, -1) @ U, U.transpose(-2, -1) @ Y[..., :k])
        est = (s["nref"] > 0).view(-1, 1, 1)
        Y[..., :k] = torch.where(est, proj, Y[..., :k])


def _u(o):
    return {key: o._U(s).clone() for key, s in o._lr_store.items()}


def test_on_equals_projected_sketch_at_refresh():
    mr, orf = _opt(**KW)
    mc, oc = _opt(**KW, lowrank_core_only=True)
    for t in range(1, 6):           # refresh at step 3 is the first estimate: no projection, identical runs
        _grads(mr, t); orf.step()
        _grads(mc, t); oc.step()
    for a, b in zip(mr.parameters(), mc.parameters()):
        assert torch.equal(a, b)
    assert all(bool((s["nref"] > 0).all()) for s in orf._lr_store.values())
    m0, o0 = _opt(**KW)              # third copy: the unprojected reference, to show the projection matters
    for t in range(1, 6):
        _grads(m0, t); o0.step()
    orig = orf._refresh_members

    def projected_refresh(*a, **k):     # the store's U block projected after step 6's sketch increment
        _project_u_block(orf)
        return orig(*a, **k)
    orf._refresh_members = projected_refresh
    for o, m in ((orf, mr), (oc, mc), (o0, m0)):
        _grads(m, 6); o.step()       # step 6 refreshes after its update
    ur, uc, u0 = _u(orf), _u(oc), _u(o0)
    for key in ur:
        assert torch.allclose(ur[key], uc[key], atol=1e-5, rtol=1e-4), key
    assert max(((ur[k] - u0[k]).norm() / u0[k].norm()).item() for k in ur) > 1e-3
    for key, s in orf._lr_store.items():
        assert torch.allclose(s["K"], oc._lr_store[key]["K"], atol=1e-5, rtol=1e-4), key
    for o, m in ((orf, mr), (oc, mc)):
        _grads(m, 7); o.step()
    for a, b in zip(mr.parameters(), mc.parameters()):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-5)
