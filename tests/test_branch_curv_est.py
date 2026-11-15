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
