"""lora_playground.dominant_bulk on a tiny causal LM (CPU, float64): r_dom from one Lanczos pass with recorded
coefficients against a dense eigendecomposition of the same Gauss-Newton / Hessian, and the dominant / bulk
consecutive cosines against explicit projections."""
import numpy as np
import pytest
import torch

from lora_playground import dominant_bulk as db

transformers = pytest.importorskip("transformers")


def tiny_lm():
    cfg = transformers.LlamaConfig(vocab_size=24, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                                   num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32)
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    m = transformers.LlamaForCausalLM(cfg).double().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    names = ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.v_proj.weight"]
    g = torch.Generator().manual_seed(1)
    ctx = []
    for _ in range(3):
        ids = torch.randint(0, 24, (1, 10), generator=g)
        lab = ids.clone()
        lab[0, :3] = -100                          # prompt tokens: weight 0
        ctx.append({"input_ids": ids, "labels": lab})
    return m, names, ctx


def dense(op):
    M = torch.zeros(op.d, op.d, dtype=torch.float64)
    for i in range(op.d):
        e = torch.zeros(op.d, dtype=torch.float64)
        e[i] = 1.
        M[:, i] = op.matvec_into_grad(e).clone()
    return 0.5 * (M + M.T)


@pytest.mark.parametrize("kind", ["gn", "hessian"])
def test_rdom_matches_dense_eigendecomposition(kind):
    m, names, ctx = tiny_lm()
    op = db.context_operator(kind, m, ctx, names)
    H = dense(op)
    lam, U = torch.linalg.eigh(H)
    lam, U = lam.flip(0), U.flip(1)
    g = torch.Generator().manual_seed(2)
    V = torch.randn(5, op.d, dtype=torch.float64, generator=g)
    V[3] = U[:, 0]                                 # top eigenvector: r_dom = 1 for every k
    V[4] = U[:, 2] + 1e-3 * V[0]                   # mostly dominant
    lz = db.lanczos_with_coefficients(lambda q: op.matvec_into_grad(q).clone(), V, op.d)
    ks = (1, 3, 8)
    r = db.r_dom(lz, ks)
    for k in ks:
        exact = (U[:, :k].T @ V.T).norm(dim=0) / V.norm(dim=1)
        assert np.allclose(r[k], exact.numpy(), atol=1e-8), (kind, k, r[k], exact)
    assert abs(r[1][3] - 1.) < 1e-8
    th, res, _ = db.dominant_parts(lz, 8)
    assert np.allclose(th, lam[:8].numpy(), rtol=1e-6, atol=1e-10)
    assert np.all(res < 1e-6 * lam[0].item())


def test_consecutive_cosines_match_explicit_projections():
    m, names, ctx = tiny_lm()
    op = db.context_operator("gn", m, ctx, names)
    H = dense(op)
    _, U = torch.linalg.eigh(H)
    U = U.flip(1)
    k = 4
    g = torch.Generator().manual_seed(3)
    D = torch.randn(6, op.d, dtype=torch.float64, generator=g)
    D[1::2] -= 3 * (U[:, :k] @ (U[:, :k].T @ D[1::2].T)).T      # alternate the dominant sign
    lz = db.lanczos_with_coefficients(lambda q: op.matvec_into_grad(q).clone(), D, op.d)
    _, _, A = db.dominant_parts(lz, k)
    cc = db.consecutive_cosines(A, (D @ D.T).numpy())
    Pd = (U[:, :k] @ (U[:, :k].T @ D.T)).T
    Pb = D - Pd
    cos = lambda X: np.array([torch.nn.functional.cosine_similarity(X[t], X[t + 1], dim=0).item()
                              for t in range(X.shape[0] - 1)])
    assert np.allclose(cc["dom"], cos(Pd), atol=1e-8)
    assert np.allclose(cc["bulk"], cos(Pb), atol=1e-8)
    assert np.allclose(cc["full"], cos(D), atol=1e-10)


def test_flatten_follows_operator_order():
    m, names, ctx = tiny_lm()
    op = db.context_operator("gn", m, ctx, names)
    by_id = {id(p): torch.full_like(p, float(i)) for i, p in enumerate(op.plist)}
    v = db.flatten(op.plist, by_id, torch.float64)
    assert v.numel() == op.d
    views = op.views(v)
    for i, n in enumerate(op.names):
        assert torch.all(views[n] == i)


@pytest.mark.parametrize("kind", ["gn"])
def test_curvature_share_matches_dense_and_reaches_one(kind):
    m, names, ctx = tiny_lm()
    op = db.context_operator(kind, m, ctx, names)
    H = dense(op)
    lam, U = torch.linalg.eigh(H)
    lam, U = lam.flip(0), U.flip(1)
    g = torch.Generator().manual_seed(5)
    V = torch.randn(3, op.d, dtype=torch.float64, generator=g)
    quad = np.array([float(v @ (H @ v)) for v in V])
    lz = db.lanczos_with_coefficients(lambda q: op.matvec_into_grad(q).clone(), V, op.d)
    n_pos = int((lam > 1e-10 * lam[0]).sum())
    ks = (1, 3, 8, n_pos, lz["steps"])
    f = db.curvature_share(lz, ks, quad)
    for k in ks[:3]:
        exact = ((lam[:k, None] * (U[:, :k].T @ V.T) ** 2).sum(0) / torch.tensor(quad)).numpy()
        assert np.allclose(f[k], exact, atol=1e-8), (k, f[k], exact)
    assert np.all(f[ks[-1]] <= 1 + 1e-8) and np.allclose(f[ks[-1]], 1., atol=1e-8)
    assert np.allclose(f[n_pos], 1., atol=1e-6)
    for a, b in zip(ks[:-1], ks[1:]):
        assert np.all(f[a] <= f[b] + 1e-10)


def test_hutchinson_trace_on_tiny_gn():
    from nlalib import slq
    m, names, ctx = tiny_lm()
    op = db.context_operator("gn", m, ctx, names)
    H = dense(op)
    out = slq.hutchinson_slq(lambda q: op.matvec_into_grad(q).clone(), op.d, 200, 20, 4, dtype=torch.float64, seed=3)
    tr = float(torch.trace(H))
    assert abs(out["trace"] - tr) < 4 * out["trace_se"], (out["trace"], tr, out["trace_se"])
    nodes, counts = slq.slq_rule(out["rules"], op.d)
    assert np.isclose((nodes * counts).sum(), out["quad"][:4].mean(), rtol=1e-6)
