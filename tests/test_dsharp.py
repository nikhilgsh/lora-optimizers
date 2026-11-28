"""--lowrank_track_dsharp (lora_playground/dsharp.py): directional sharpness of the applied update on the next step's
microbatches. CPU, tiny models; float64 only as reference."""
import types

import pytest
import torch

from lora_playground import dsharp
from lora_playground.training_kernel import run_one_train_step


class _Quad(torch.nn.Module):
    """f(x) = 1/2 xᵀ A x + bᵀ x scaled by the batch's "w" (a quadratic: the finite differences are exact)."""

    def __init__(self, d=12, dtype=torch.float32):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        Q = torch.randn(d, d, generator=g, dtype=torch.float64)
        self.register_buffer("A", (Q @ Q.T / d + torch.eye(d, dtype=torch.float64)).to(dtype))
        self.register_buffer("b", torch.randn(d, generator=g, dtype=torch.float64).to(dtype))
        self.x = torch.nn.Parameter(torch.randn(d, generator=g, dtype=torch.float64).to(dtype))

    def forward(self, w, labels):
        return types.SimpleNamespace(loss=w.sum() * (0.5 * self.x @ self.A @ self.x + self.b @ self.x))


def test_quadratic_matches_exact_curvature_fp32():
    m = _Quad()
    G = 2
    batches = [{"w": torch.tensor([1.0]), "labels": torch.zeros(1)}, {"w": torch.tensor([3.0]), "labels": torch.zeros(1)}]
    theta0 = [m.x.detach().clone()]
    with torch.no_grad():
        m.x.add_(0.3 * torch.randn(12, generator=torch.Generator().manual_seed(1)))
    x1 = m.x.detach().clone()
    rec = dsharp.directional_sharpness(m, [m.x], theta0, batches, G, torch.device("cpu"))
    assert torch.equal(m.x, x1)
    u = (x1 - theta0[0]).double()
    u = u / u.norm()
    lam = 2.0 * (u @ m.A.double() @ u).item()          # f's Hessian is (Σ w / G) A = 2 A
    assert rec["eta_eff"] == pytest.approx((x1 - theta0[0]).norm().item(), rel=1e-6)
    for k in ("lam_dir", "lam_dir_half", "lam_dir_central"):
        assert rec[k] == pytest.approx(lam, rel=2e-4), k
    assert rec["lin_rel"] < 1e-3
    assert rec["gdot_fd"] == pytest.approx(rec["gdot"], rel=1e-4, abs=1e-5)
    assert rec["eta_lam_dir"] == pytest.approx(rec["eta_eff"] * rec["lam_dir"])


def _tiny_peft(dropout=0.1, dtype=torch.float32, seed=0):
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    torch.manual_seed(seed)
    cfg = transformers.LlamaConfig(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                   num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
                                   attn_implementation="eager")      # double backward (HVP reference)
    base = transformers.LlamaForCausalLM(cfg).to(dtype)
    model = peft.get_peft_model(base, peft.LoraConfig(r=4, lora_alpha=4, lora_dropout=dropout,
                                                      target_modules=["q_proj", "down_proj"]))
    for n, p in model.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.1)
    model.train()
    return model


def _batches(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        ids = torch.randint(0, 50, (2, 10), generator=g)
        labels = ids.clone()
        labels[:, :3] = -100
        out.append({"input_ids": ids, "labels": labels})
    return out


class _TinyNet(torch.nn.Module):
    """Embedding -> fc1 -> tanh -> dropout -> fc2 -> token CE, all in the parameters' dtype (the tiny Llama's fp32
    softmax / loss upcasts put a ~1e-7 rounding floor under a small-ε second difference), LoRA on fc1 and fc2."""

    def __init__(self, dtype):
        super().__init__()
        self.emb = torch.nn.Embedding(50, 16)
        self.fc1 = torch.nn.Linear(16, 32)
        self.drop = torch.nn.Dropout(0.1)
        self.fc2 = torch.nn.Linear(32, 50)
        self.to(dtype)

    def forward(self, input_ids, labels):
        lg = self.fc2(self.drop(torch.tanh(self.fc1(self.emb(input_ids)))))
        loss = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, 50), labels[:, 1:].reshape(-1),
                                                 ignore_index=-100)
        return types.SimpleNamespace(loss=loss)


def _tiny_lora_net(dtype):
    peft = pytest.importorskip("peft")
    torch.manual_seed(0)
    m = peft.inject_adapter_in_model(peft.LoraConfig(r=4, lora_alpha=4, lora_dropout=0.1,
                                                     target_modules=["fc1", "fc2"]), _TinyNet(dtype))
    for n, p in m.named_parameters():
        p.requires_grad_("lora_" in n)
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.3)
    m.to(dtype).train()
    return m


def test_tiny_lora_net_matches_exact_hvp_float64():
    """λ_dir (small ε, float64) = Δ̂ᵀ H Δ̂ from a double backward at the same dropout masks."""
    m = _tiny_lora_net(torch.float64)
    params = [p for p in m.parameters() if p.requires_grad]
    G, mbs = 2, _batches(2, seed=3)
    g = torch.Generator().manual_seed(5)
    d = [torch.randn(p.shape, generator=g, dtype=p.dtype) for p in params]
    theta0 = [(p.detach() - 0.01 * x) for p, x in zip(params, d)]
    state = torch.get_rng_state()
    rec = dsharp.directional_sharpness(m, params, theta0, mbs, G, torch.device("cpu"), eps_scales=(1e-3, 5e-4))
    nrm = torch.sqrt(sum(x.square().sum() for x in d))
    u = [x / nrm for x in d]
    torch.set_rng_state(state)          # the probe's forwards all start from the RNG state at its entry
    hu = [torch.zeros_like(p) for p in params]
    for b in mbs:
        loss = m(**b).loss / G
        gr = torch.autograd.grad(loss, params, create_graph=True)
        gu = sum((a * b_).sum() for a, b_ in zip(gr, u))
        for a, x in zip(hu, torch.autograd.grad(gu, params)):
            a += x
    lam = sum((a * b_).sum() for a, b_ in zip(hu, u)).item()
    assert abs(lam) > 1e-5      # nonzero curvature along u (float64 resolves it)
    assert rec["lam_dir_central"] == pytest.approx(lam, rel=1e-5)     # central: O(ε²) truncation
    assert rec["lam_dir"] == pytest.approx(lam, rel=1e-3)      # one-sided: O(ε) third-order error
    assert rec["lin_rel"] < 1e-2
    assert rec["perturb_rel_err"] < 1e-10     # fp64 rounding of θ + εΔ̂ at |θ| ~ 1e4 ε
    assert abs(rec["lam_floor"]) < 1e-3 * abs(lam)


def _train(probe_every, steps=6, n_batches=7, G=2):
    """run_one_train_step on a finite loader (epoch boundary inside the run), with the train.py probe wiring."""
    m = _tiny_peft(dropout=0.1)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-2)
    loader = _batches(n_batches)
    it = iter(loader)
    losses, recs = [], []
    torch.manual_seed(123)
    for step in range(1, steps + 1):
        th0 = [p.detach().clone() for p in params] if probe_every and step % probe_every == 0 else None
        loss, tok, it, _ = run_one_train_step(m, opt, it, loader, grad_accum_steps=G, max_grad_norm=1.0,
                                              device=torch.device("cpu"))
        losses.append(loss)
        if th0 is not None:
            it, b = dsharp.peek_batches(it, G)
            recs.append(None if b is None else dsharp.directional_sharpness(m, params, th0, b, G,
                                                                            torch.device("cpu")))
    return [p.detach().clone() for p in params], losses, recs, torch.get_rng_state()


def test_trajectory_bitwise_unchanged():
    p0, l0, _, r0 = _train(0)
    p1, l1, recs, r1 = _train(1)
    assert all(torch.equal(a, b) for a, b in zip(p0, p1))
    assert l0 == l1
    assert torch.equal(r0, r1)
    assert None in recs                 # the epoch-boundary skip ran (7 batches, 2 per step)
    live = [r for r in recs if r is not None]
    assert len(live) >= 3
    for r in live:
        assert all(r[k] == r[k] for k in ("lam_dir", "lam_dir_central", "eta_lam_dir", "lin_rel"))
        assert r["eta_eff"] > 0 and r["n_microbatches"] == 2


def test_parser_flag():
    from lora_playground.train import make_parser
    P = make_parser()
    assert P.parse_args([]).lowrank_track_dsharp == 0
    assert P.parse_args(["--lowrank_track_dsharp", "20"]).lowrank_track_dsharp == 20
