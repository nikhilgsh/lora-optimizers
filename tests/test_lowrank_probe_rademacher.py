"""lowrank_probe="rademacher" (LowRankCurvatureWhitenLoRA, polon configuration, CPU).

Checked:
  * default "gauss" is bitwise the step without the option;
  * the block is ±1/√d (unit columns), deterministic in the seed, and column c does not depend on p (a resume that
    shrinks the oversample slices);
  * the step's in-graph G equals the refresh's `_gen_columns` for every pair (the sketch and the Nyström refresh
    must see the same probe), compact and fp32 state agree, and nothing is held (`_G_eager` stays empty);
  * the compiled step (fullgraph, no G prefill) matches the eager step.
"""
import torch

from tests.test_fold_mfro_state import _opt
from tests.test_lowrank_sketch_stride import _grads

KW = dict(lowrank_refresh_every=3)


def _run(o, m, steps):
    for t in range(1, steps + 1):
        _grads(m, t); o.step()


def test_gauss_is_bitwise_default():
    m0, o0 = _opt(**KW)
    m1, o1 = _opt(**KW, lowrank_probe="gauss")
    _run(o0, m0, 7); _run(o1, m1, 7)
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)


def test_block_properties():
    m, o = _opt(**KW, lowrank_probe="rademacher")
    seed = torch.tensor([5, 123456789])
    G = o._rad_block(seed, 300, 16)
    assert torch.equal(G.abs(), torch.full_like(G, 300 ** -0.5))
    torch.testing.assert_close(G.norm(dim=1), torch.ones(2, 16))
    assert torch.equal(G, o._rad_block(seed, 300, 16))
    assert torch.equal(G[..., :8], o._rad_block(seed, 300, 8))
    assert not torch.equal(G[0], G[1])
    assert abs(G.sign().mean().item()) < 0.05             # balanced signs
    c = (G[0].T @ G[0] - torch.eye(16)).abs().max().item()
    assert c < 0.3                                         # near-orthogonal columns (|cos| ~ 1/√d)


def test_in_graph_matches_refresh_columns_and_nothing_held():
    m, o = _opt(**KW, lowrank_probe="rademacher")
    _run(o, m, 7)                                          # crosses refreshes at steps 3, 6
    assert not o.__dict__.get("_G_eager")
    for idxs, gkey in o._lr_groups.items():
        for side in ("A", "B"):
            s = o._lr_store[(gkey, side)]
            G = o._G(s, list(idxs), side)
            d, p = s["Ny"].shape[1], s["Ny"].shape[2] - s["K"].shape[1]
            for j, i in enumerate(idxs):
                assert torch.equal(G[j], o._gen_columns(i, side, int(s["gstep"][j]), d, p, G.device))


def test_compact_matches_fp32_state():
    mc, oc = _opt(**KW, lowrank_probe="rademacher", lowrank_state="compact")
    mf, of = _opt(**KW, lowrank_probe="rademacher", lowrank_state="fp32")
    for idxs, gkey in of._lr_groups.items():
        for side in ("A", "B"):
            sf, sc = of._lr_store[(gkey, side)], oc._lr_store[(gkey, side)]
            assert torch.equal(sf["G"], oc._G(sc, list(idxs), side))


def test_compiled_matches_eager():
    me, oe = _opt(**KW, lowrank_probe="rademacher")
    mc, oc = _opt(**KW, lowrank_probe="rademacher")
    oc.enable_step_compile(mode="default", fullgraph=True, static_step=True)
    _run(oe, me, 7); _run(oc, mc, 7)
    assert not getattr(oc, "_G_hold", {})
    for a, b in zip(me.parameters(), mc.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


# ── lowrank_u_bits = 4 (packed 4-bit linear-2 U + Björck) ─────────────────────────────────────────────────────────────

def test_q4_roundtrip_and_storage():
    from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
    U = torch.linalg.qr(torch.randn(3, 200, 16, dtype=torch.float32))[0]
    q, sc = LR._q4(U)
    assert q.dtype == torch.uint8 and q.shape == (3, 128, 16)          # 4 blocks of 64 rows, two rows per byte
    V = LR._dq4(q, sc, 200)
    assert V.shape == U.shape
    L = LR._l2_levels(U.device)
    raw = L[(((q.view(3, 128, 1, 16) >> torch.tensor([0, 4]).view(1, 1, 2, 1)) & 15).view(3, 256, 16)).long()]
    assert ((V - U).norm() / U.norm()).item() < 0.15
    ortho = (V.transpose(-2, -1) @ V - torch.eye(16)).abs().max().item()
    raw_ortho = ((raw.view(3, 4, 64, 16) * sc.unsqueeze(2)).view(3, 256, 16)[:, :200])
    raw_ortho = (raw_ortho.transpose(-2, -1) @ raw_ortho - torch.eye(16)).abs().max().item()
    assert ortho < 0.5 * raw_ortho                                    # the Björck step tightens orthonormality


def test_u_bits_8_is_bitwise_default_and_4_trains():
    m0, o0 = _opt(**KW)
    m1, o1 = _opt(**KW, lowrank_u_bits=8)
    m4, o4 = _opt(**KW, lowrank_u_bits=4)
    _run(o0, m0, 7); _run(o1, m1, 7); _run(o4, m4, 7)
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)
    assert all(torch.isfinite(p).all() for p in m4.parameters())
    for key, s in o4._lr_store.items():
        assert s["Uq"].dtype == torch.uint8 and s["Uq"].shape[1] * 2 == o0._lr_store[key]["Uq"].shape[1]
    rel = max(((a - b).norm() / b.norm()).item() for a, b in zip(m4.parameters(), m0.parameters()))
    assert 0 < rel < 0.05


def test_u_bits_4_compiled_matches_eager():
    me, oe = _opt(**KW, lowrank_u_bits=4, lowrank_probe="rademacher")
    mc, oc = _opt(**KW, lowrank_u_bits=4, lowrank_probe="rademacher")
    oc.enable_step_compile(mode="default", fullgraph=True, static_step=True)
    _run(oe, me, 7); _run(oc, mc, 7)
    for a, b in zip(me.parameters(), mc.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
