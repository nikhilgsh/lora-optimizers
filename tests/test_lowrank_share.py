"""lowrank_share: one U per group of A sides reading the same input (LowRankCurvatureWhitenLoRA, CPU).

Checked: "off" is bitwise the default step; with "basis" the q/k/v A sides of a layer hold the same U after a refresh
(their K and diagonal stay their own) and other sides do not share it; the shared U is the top-k KL eigenbasis of the
members' mean metric and K_j = diag(Uᵀ R_j U) (checked against a direct dense computation from the same fits);
"basis_resid" trains finite and differs from "basis"; unsupported configurations raise.
"""
import pytest
import torch

from lora_playground.optim import build_optimizer
from lora_playground.utils import collect_lora_pairs_named
from tests.test_head_block_base import RECIPE, _model, _run


def _names(m):
    return [n for _, _, n in collect_lora_pairs_named(m)]


def test_off_is_bitwise_default():
    m0, _ = _run(9)
    m1, _ = _run(9, lowrank_share="off")
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)


def _U_of(o, i, side):
    for (gkey, sd), s in o._lr_store.items():
        idxs = next(ix for ix, g in o._lr_groups.items() if g == gkey)
        if sd == side and i in idxs:
            j = idxs.index(i)
            return o._U(s)[j].float(), s["K"][j].float(), s["Dw"][j].float()


@pytest.mark.parametrize("state", ["fp32", "compact"])
def test_basis_shares_U_within_layer(state):
    m, o = _run(10, lowrank_share="basis", lowrank_state=state)
    names = _names(m)
    assert len(o._share) == 2 and all(len(g) == 3 for g in o._share)        # q/k/v A of each of 2 layers
    for g in o._share:
        Us = [_U_of(o, i, "A") for i, _ in g]
        for U, K, D in Us[1:]:
            torch.testing.assert_close(U, Us[0][0], rtol=0, atol=0)
            assert not torch.equal(K, Us[0][1])
        assert all("q_proj" in names[i] or "k_proj" in names[i] or "v_proj" in names[i] for i, _ in g)
    # the two layers' groups have different bases, and o_proj's A side is not shared
    U0, U1 = _U_of(o, o._share[0][0][0], "A")[0], _U_of(o, o._share[1][0][0], "A")[0]
    assert not torch.equal(U0, U1)
    io = next(i for i, n in enumerate(names) if "o_proj" in n)
    assert not torch.equal(_U_of(o, io, "A")[0], _U_of(o, o._share[0][0][0], "A")[0])


def test_shared_selection_matches_dense():
    m, o = _run(7, lowrank_share="basis")           # refreshes at 4; capture the fits of the refresh at 8
    seen = {}
    orig = o._refresh_write

    def spy(idxs, js, side, s, step, jt, Qg, Kfull, raw, floor, d, k, ell, over=None):
        seen[(tuple(idxs), side)] = (js, Qg.clone(), Kfull.clone(), dict(over or {}), k)
        return orig(idxs, js, side, s, step, jt, Qg, Kfull, raw, floor, d, k, ell, over=over)

    o._refresh_write = spy
    _run(1, m=m, opt=o, t0=7)
    g = o._share[0]
    R, over = [], []
    for i, side in g:
        key = next(kk for kk in seen if i in kk[0] and kk[1] == side)
        js, Qg, Kf, ov, k = seen[key]
        t = js.index(key[0].index(i))
        I = torch.eye(Qg.shape[1], dtype=torch.float64)
        Q, K = Qg[t].double(), Kf[t].double()
        R.append(I + Q @ (K - torch.eye(K.shape[0], dtype=torch.float64)) @ Q.T)
        over.append(ov[t])
    lam, V = torch.linalg.eigh(sum(R) / len(R))
    lam = lam.clamp_min(1e-8)
    Ud = V[:, torch.argsort(lam - 1 - lam.log(), descending=True)[:k]]
    Us = over[0][0].double()
    # same subspace (rotation within it is free): projector difference
    assert (Ud @ Ud.T - Us @ Us.T).abs().max() < 1e-4
    for Rj, (_, Kj) in zip(R, over):
        torch.testing.assert_close(Kj.double(), (Us * (Rj @ Us)).sum(0).clamp_min(1e-8), rtol=1e-4, atol=1e-5)


def test_basis_resid_trains_and_differs():
    mb, _ = _run(12, lowrank_share="basis")
    mr, _ = _run(12, lowrank_share="basis_resid")
    assert all(torch.isfinite(p).all() for p in mr.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(mb.parameters(), mr.parameters()))


@pytest.mark.parametrize("bad", [dict(lowrank_share="all"), dict(lowrank_share="basis", lowrank_stagger=2),
                                 dict(lowrank_share="basis", lowrank_refresh_core="ns"),
                                 dict(lowrank_share="basis", head_block_base="on")])
def test_unsupported_raise(bad):
    with pytest.raises(ValueError, match="lowrank_share"):
        build_optimizer(_model(), **{**RECIPE, **bad})
