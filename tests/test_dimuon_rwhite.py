"""dimuon-rwhite-lora: DiMuon d side + a current-partner r-side whitener.

With the whitener = identity it must be dimuon-dside-lora exactly (bitwise), including when two pairs share an
A shape but not a B shape (the vendored step batches such A's together; DimuonRWhite groups by pair shape)."""
import torch

from lora_playground.dimuon_dside import DimuonDside
from lora_playground.dimuon_rwhite import DimuonRWhite, _inv_sqrt_batched

R = 4
# (d_in, d_out) per pair; pairs 0/1 share A shape and B shape, pair 2 shares only A's shape with them
PAIR_DIMS = [(12, 9), (12, 9), (12, 5), (7, 11)]


def _pairs(seed=0, zero_b=False):
    g = torch.Generator().manual_seed(seed)
    out = []
    for d_in, d_out in PAIR_DIMS:
        A = torch.nn.Parameter(torch.randn(R, d_in, generator=g))
        B = torch.nn.Parameter(torch.zeros(d_out, R) if zero_b else torch.randn(d_out, R, generator=g))
        out.append((A, B))
    return out


def _flat(pairs):
    return [p for A, B in pairs for p in (A, B)]


def _grads(ps, seed):
    g = torch.Generator().manual_seed(seed)
    for p in ps:
        p.grad = torch.randn(p.shape, generator=g)


def _run(opt, ps, steps=4):
    for t in range(steps):
        _grads(ps, 100 + t)
        opt.step()


def test_identity_rside_matches_dimuon_dside_bitwise():
    p1, p2 = _pairs(), _pairs()
    f1, f2 = _flat(p1), _flat(p2)
    _run(DimuonDside(f1, lr=1e-2, rank=R, identity_rside=True), f1)
    _run(DimuonRWhite(p2, lr=1e-2, rside="identity"), f2)
    for a, b in zip(f1, f2):
        assert torch.equal(a, b), (a - b).abs().max()


def test_kl_diag_whitener_is_partner_gram_inverse_sqrt():
    # Step 1 (p = q = 1): A's direction is W_B polar(W_B M_A R_A) R_A with W_B = (B^T B + damp)^{-1/2};
    # check the Gram-NS whitener against an independent float64 eigh construction.
    pairs = _pairs()
    B = pairs[0][1].detach().double()
    C = B.T @ B
    lam = 1e-4 * torch.linalg.eigvalsh(C)[-1]
    ev, V = torch.linalg.eigh(C + lam * torch.eye(R, dtype=C.dtype))
    ref = V @ torch.diag(ev.rsqrt()) @ V.T
    W, ok = _inv_sqrt_batched(B.float().T[None] @ B.float()[None], 1e-4)
    assert bool(ok.all())
    rel = (W[0].double() - ref).norm() / ref.norm()
    assert rel < 1e-3, rel


def test_kl_diag_differs_from_identity_and_keeps_frobenius_rule():
    p1, p2 = _pairs(), _pairs()
    pre = [p.detach().clone() for p in _flat(p2)]
    _run(DimuonRWhite(p1, lr=1e-2, rside="identity"), _flat(p1), steps=1)
    opt = DimuonRWhite(p2, lr=1e-2, rside="kl_diag")
    _run(opt, _flat(p2), steps=1)
    assert any(not torch.equal(a, b) for a, b in zip(_flat(p1), _flat(p2)))
    target = 1e-2 * R ** 0.5 * (R / 32) ** 0.175
    for p, p0 in zip(_flat(p2), pre):
        torch.testing.assert_close((p.detach() - p0).norm(), torch.tensor(target), rtol=1e-4, atol=0)
    st = opt.state[p2[0][0]]
    assert int(st["kl_n"]) == 1 and torch.isfinite(st["kl_p"]).all() and torch.isfinite(st["kl_q"]).all()


def test_zero_b_init_uses_identity_and_does_not_observe():
    p1, p2 = _pairs(zero_b=True), _pairs(zero_b=True)
    _run(DimuonRWhite(p1, lr=1e-2, rside="identity"), _flat(p1), steps=1)
    opt = DimuonRWhite(p2, lr=1e-2, rside="kl_diag")
    _run(opt, _flat(p2), steps=1)
    # A's whitener is identity (tr C_B = 0); B's uses C_A = A A^T, so B differs, A matches.
    for (A1, B1), (A2, B2) in zip(p1, p2):
        assert torch.equal(A1, A2)
    assert int(opt.state[p2[0][0]]["kl_n"]) == 0
