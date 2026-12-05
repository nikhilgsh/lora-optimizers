"""CPU checks of lora_playground/branch_curv_est.py on a tiny PEFT Llama: the sampled-label factor-gradient projections
<g^_A, dA>^2, <g^_B, dB>^2 average to the exact JVP Gauss-Newton form of branch_curvature (per pair, per branch), the
paired share w* agrees with the exact c_A/(c_A+c_B), the micro-batch (mean-CE) variant carries a common 1/n, and the
KL-diag state produces a share in (0, 1)."""
import numpy as np
import torch

from lora_playground.branch_curv_est import KLDiag, micro_pass, seq_pass
from lora_playground.branch_curvature import branch_energy, gn_quad, make_logits_fn
from nlalib.quadform import quad_forms, share


def _setup(seed=0):
    transformers = __import__("transformers")
    peft = __import__("peft")
    torch.manual_seed(seed)
    cfg = transformers.LlamaConfig(vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                   num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32)
    base = transformers.LlamaForCausalLM(cfg).float()
    model = peft.get_peft_model(base, peft.LoraConfig(r=4, lora_alpha=4, target_modules=["q_proj", "down_proj"]))
    for nme, p in model.named_parameters():
        if "lora_B" in nme:
            torch.nn.init.normal_(p, std=0.3)
    named = dict(model.named_parameters())
    an = sorted(n for n in named if "lora_A" in n)
    pairs = [(named[a], named[a.replace("lora_A", "lora_B")]) for a in an]
    names = [(a, a.replace("lora_A", "lora_B")) for a in an]
    g = torch.Generator().manual_seed(seed + 1)
    mA = [torch.randn(A.shape, generator=g) for A, _ in pairs]
    mB = [torch.randn(B.shape, generator=g) for _, B in pairs]
    ctx = []
    for _ in range(3):
        ids = torch.randint(0, 40, (1, 10), generator=g)
        lab = ids.clone()
        lab[:, :3] = -100
        ctx.append({"input_ids": ids, "labels": lab})
    return model, pairs, names, mA, mB, ctx


def _exact(model, pairs, names, mA, mB, ctx):
    q = np.zeros((len(pairs), 2))
    for i, ((A, B), (na, nb)) in enumerate(zip(pairs, names)):
        for c in ctx:
            q[i, 0] += gn_quad(make_logits_fn(model, [na], c), [A.detach()], [mA[i]]).item()
            q[i, 1] += gn_quad(make_logits_fn(model, [nb], c), [B.detach()], [mB[i]]).item()
    return q


def test_sampled_label_converges_to_jvp_gn():
    model, pairs, names, mA, mB, ctx = _setup()
    params = [p for A, B in pairs for p in (A, B)]
    exact = _exact(model, pairs, names, mA, mB, ctx) / len(ctx)        # E over a uniformly cycled context
    gen = torch.Generator().manual_seed(3)
    N = 3000
    P = np.stack([seq_pass(model, params, ctx[j % len(ctx)], mA, mB, gen)[0].numpy() for j in range(N)])
    m, se = quad_forms(P.reshape(N, -1))
    z = (m - exact.reshape(-1)) / se
    assert np.all(np.abs(z) < 5), z
    assert np.all(np.abs(m / exact.reshape(-1) - 1) < 0.15)
    E = np.array([branch_energy(A.detach(), B.detach(), mA[i], mB[i]) for i, (A, B) in enumerate(pairs)])
    w, wse = share(P[:, :, 0], P[:, :, 1], E[:, 0], E[:, 1])
    w_ex = (exact[:, 0] / E[:, 0]) / (exact[:, 0] / E[:, 0] + exact[:, 1] / E[:, 1])
    assert np.all(np.abs(w - w_ex) < 5 * wse + 1e-3)


def test_micro_pass_mean_ce_carries_one_over_n():
    model, pairs, names, mA, mB, ctx = _setup(1)
    params = [p for A, B in pairs for p in (A, B)]
    batch = {"input_ids": torch.cat([c["input_ids"] for c in ctx]), "labels": torch.cat([c["labels"] for c in ctx])}
    exact = _exact(model, pairs, names, mA, mB, ctx)                    # token sum over the micro-batch
    gen = torch.Generator().manual_seed(4)
    N = 3000
    out = [micro_pass(model, params, batch, mA, mB, gen, lambda: None) for _ in range(N)]
    n = out[0][1]
    P = np.stack([o[0].numpy() for o in out])
    m, se = quad_forms(P.reshape(N, -1), scale=np.full(N, float(n) ** 2))   # mean CE: <g^,u>^2 = (sum form) / n^2
    assert np.all(np.abs(m - exact.reshape(-1)) < 5 * se)
    assert set(out[0][3]) == {"fwd", "extra_sampled_bwd", "true_bwd"}


def test_kl_diag_share_in_unit_interval():
    model, pairs, names, mA, mB, ctx = _setup(2)
    params = [p for A, B in pairs for p in (A, B)]
    kl = KLDiag(pairs, 0.99)
    gen = torch.Generator().manual_seed(5)
    for c in ctx * 3:
        _, _, gs, gt = seq_pass(model, params, c, mA, mB, gen, want_grads=True)
        kl.observe(gt)
    w = kl.w(mA, mB)
    assert len(w) == len(pairs) and all(0 < x < 1 for x in w)
    assert kl.st[0]["kl_n"] == 9


# ---------------------------------------------------------------- dense K-FAC (kfac part)
def test_kfac_branch_quads_matches_kronecker_quadform():
    """tr(U^T H U S) in the r x r form equals vec(U)^T (S (x) H) vec(U) (column-major vec) for U_A = s B dA, s dB A."""
    from lora_playground.branch_curv_est import kfac_branch_quads
    g = torch.Generator().manual_seed(0)
    d_out, d_in, r, s = 5, 7, 3, 1.7
    A, B = torch.randn(r, d_in, generator=g), torch.randn(d_out, r, generator=g)
    dA, dB = torch.randn(r, d_in, generator=g), torch.randn(d_out, r, generator=g)
    X, D = torch.randn(11, d_in, generator=g), torch.randn(13, d_out, generator=g)
    S, H = X.T @ X, D.T @ D
    K = torch.kron(S.double(), H.double())
    qA, qB = kfac_branch_quads(A, B, dA, dB, S, H, s)
    A, B, dA, dB = (t.double() for t in (A, B, dA, dB))
    for q, U in ((qA, s * B @ dA), (qB, s * dB @ A)):
        v = U.T.reshape(-1)                              # column-major vec
        assert abs(q - (v @ K @ v).item()) < 1e-9 * abs(q)


class _EmbLinear(torch.nn.Module):
    """logits_s = lin(emb[id_s]) at every input position, plus one trailing zero row so that make_logits_fn's drop of
    the last position leaves every lin input position a target (K-FAC's position sums then match the GN's)."""

    def __init__(self, emb, V):
        super().__init__()
        self.emb = torch.nn.Embedding.from_pretrained(emb, freeze=True)
        self.lin = torch.nn.Linear(emb.shape[1], V, bias=False)

    def forward(self, input_ids, **kw):
        z = self.lin(self.emb(input_ids))
        return type("O", (), {"logits": torch.cat([z, torch.zeros_like(z[:, :1])], 1)})()


def test_kfac_exact_on_single_linear_layer():
    """Single LoRA linear layer whose merged weight W maps every input to the same logits (inputs x0 + null(W)), so the
    per-token GN factor Lambda = diag p - p p^T is position-independent and G = (mean x x^T) (x) Lambda exactly: the
    hook-accumulated K-FAC c(u) must equal the exact JVP form of branch_curvature (deterministic with E[Hdd] = N Lambda,
    and within sampling error with the sampled-label Hdd)."""
    from lora_playground.branch_curv_est import KFACFactors, kfac_branch_quads
    from lora_playground.utils import collect_lora_pairs_named
    peft = __import__("peft")
    g = torch.Generator().manual_seed(0)
    d_in, V, r, alpha, n_emb, T = 12, 5, 2, 4, 6, 8
    torch.manual_seed(0)
    model = _EmbLinear(torch.zeros(n_emb, d_in), V)
    model = peft.inject_adapter_in_model(peft.LoraConfig(r=r, lora_alpha=alpha, target_modules=["lin"]), model)
    trip = collect_lora_pairs_named(model)
    (A, B, name), = trip
    with torch.no_grad():
        B.copy_(0.5 * torch.randn(B.shape, generator=g))
        mod = model.get_submodule("lin")
        s = float(mod.scaling["default"])
        W = mod.base_layer.weight + s * B @ A
        null = torch.linalg.svd(W, full_matrices=True).Vh[V:]                     # (d_in - V, d_in), W null^T = 0
        x0 = torch.randn(d_in, generator=g)
        model.emb.weight.copy_(x0 + torch.randn(n_emb, d_in - V, generator=g) @ null)
        p = torch.softmax(W @ x0, -1).double()
        Lam = torch.diag(p) - torch.outer(p, p)
    assert s == alpha / r != 1.0
    dA, dB = torch.randn(A.shape, generator=g), torch.randn(B.shape, generator=g)
    ctx = []
    for _ in range(3):
        lab = torch.randint(0, V, (1, T + 1), generator=g)
        lab[:, 0] = -100
        ctx.append({"input_ids": torch.randint(0, n_emb, (1, T), generator=g), "labels": lab})
    names_p = {id(p_): n_ for n_, p_ in model.named_parameters()}
    ntok_ctx = len(ctx) * T
    E = branch_energy(A.detach(), B.detach(), dA, dB)
    exact = [sum(gn_quad(make_logits_fn(model, [names_p[id(P)]], c), [P.detach()], [D]).item() for c in ctx)
             / ntok_ctx / E[k] for k, (P, D) in enumerate(((A, dA), (B, dB)))]

    params = [A, B]
    kf = KFACFactors(model, [name])
    kf.attach()
    gen = torch.Generator().manual_seed(1)
    K = 3 * 1000
    ntok = sum(seq_pass(model, params, ctx[j % len(ctx)], [dA], [dB], gen)[1] for j in range(K))
    kf.detach()
    N = kf.nx[0]
    assert kf.nd[0] == N == ntok == K * T and abs(kf.scale(0) - s) < 1e-12
    # deterministic: E[Hdd] = N Lambda
    q = kfac_branch_quads(A.detach(), B.detach(), dA, dB, kf.Sxx[0], N * Lam, s)
    c_det = [q[k] / (N * ntok) / E[k] for k in range(2)]
    np.testing.assert_allclose(c_det, exact, rtol=1e-4)                      # fp32 model: W null^T ~ 1e-7, not 0
    # sampled-label Hdd from the backward hook
    np.testing.assert_allclose(kf.Hdd[0].double() / N, Lam, atol=0.03 * Lam.abs().max().item())
    q = kfac_branch_quads(A.detach(), B.detach(), dA, dB, kf.Sxx[0], kf.Hdd[0], s)
    c_smp = [q[k] / (N * ntok) / E[k] for k in range(2)]
    np.testing.assert_allclose(c_smp, exact, rtol=0.05)
    # hooks are gone: another pass leaves the sums unchanged
    seq_pass(model, params, ctx[0], [dA], [dB], gen)
    assert kf.nx[0] == N
