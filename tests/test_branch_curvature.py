"""CPU checks of lora_playground/branch_curvature.py: the JVP quadratic form equals u^T J^T H J u from an explicit
Jacobian; a factor tangent (dA, 0) gives the curvature of the weight direction B dA (and (0, dB) of dB A); and the
functional_call path through a tiny PEFT Llama matches a finite-difference second derivative of the GN model."""
import torch

from lora_playground.branch_curvature import branch_energy, gn_quad, make_logits_fn, softmax_gn_quad


def _toy(seed=0, n=12, d_in=7, d_out=9, r=3):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d_in, generator=g, dtype=torch.float64)
    W0 = torch.randn(d_out, d_in, generator=g, dtype=torch.float64)
    A = torch.randn(r, d_in, generator=g, dtype=torch.float64)
    B = torch.randn(d_out, r, generator=g, dtype=torch.float64)
    dA = torch.randn(r, d_in, generator=g, dtype=torch.float64)
    dB = torch.randn(d_out, r, generator=g, dtype=torch.float64)
    return X, W0, A, B, dA, dB


def _explicit(X, W, U):
    """u^T J^T H J u for logits = X W^T and weight direction U, via the full Jacobian."""
    f = lambda w: (X @ w.reshape(W.shape).T)
    J = torch.autograd.functional.jacobian(f, W.reshape(-1))            # (n, V, P)
    p = torch.softmax(f(W.reshape(-1)), -1)
    u = U.reshape(-1)
    tot = 0.0
    for t in range(X.shape[0]):
        H = torch.diag(p[t]) - torch.outer(p[t], p[t])
        Jt = J[t]
        tot += (u @ Jt.T @ H @ Jt @ u).item()
    return tot


def test_branch_tangent_equals_weight_direction():
    X, W0, A, B, dA, dB = _toy()
    logits = lambda a, b: X @ (W0 + b @ a).T
    qA = gn_quad(logits, [A, B], [dA, torch.zeros_like(B)]).item()
    qB = gn_quad(logits, [A, B], [torch.zeros_like(A), dB]).item()
    W = W0 + B @ A
    assert abs(qA - _explicit(X, W, B @ dA)) < 1e-5 * max(1.0, abs(qA))
    assert abs(qB - _explicit(X, W, dB @ A)) < 1e-5 * max(1.0, abs(qB))
    eA, eB = branch_energy(A, B, dA, dB)
    assert abs(eA - (B @ dA).square().sum().item()) < 1e-9 and abs(eB - (dB @ A).square().sum().item()) < 1e-9


def test_quadratic_form_nonnegative_and_scales():
    g = torch.Generator().manual_seed(1)
    lg, dz = torch.randn(5, 11, generator=g), torch.randn(5, 11, generator=g)
    q = softmax_gn_quad(lg, dz).item()
    assert q >= 0 and abs(softmax_gn_quad(lg, 3 * dz).item() - 9 * q) < 1e-4 * q
    assert abs(softmax_gn_quad(lg, dz + 2.0).item() - q) < 1e-4 * q    # shift-invariant (softmax)


def test_functional_call_tiny_peft_llama():
    transformers = __import__("transformers")
    peft = __import__("peft")
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                   num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32)
    base = transformers.LlamaForCausalLM(cfg).float()
    model = peft.get_peft_model(base, peft.LoraConfig(r=4, lora_alpha=4, target_modules=["q_proj", "down_proj"]))
    for nme, p in model.named_parameters():
        if "lora_B" in nme:
            torch.nn.init.normal_(p, std=0.1)
    ids = torch.randint(0, 50, (1, 10))
    labels = ids.clone()
    labels[:, :3] = -100                                        # prompt mask, as packed training data
    names = [n for n, _ in model.named_parameters() if "lora_A" in n][:1]
    A = dict(model.named_parameters())[names[0]]
    dA = torch.randn_like(A)
    f = make_logits_fn(model, names, {"input_ids": ids, "labels": labels})     # the module's own path
    q = gn_quad(f, [A.detach()], [dA]).item()
    # finite-difference check of the GN form: d/de of the logits, then the softmax Hessian
    eps = 1e-3
    with torch.no_grad():
        dz = (f(A + eps * dA) - f(A - eps * dA)) / (2 * eps)
        q_fd = softmax_gn_quad(f(A), dz).item()
    assert q > 0 and abs(q - q_fd) < 1e-3 * q
