"""scripts/analysis/tangent_noise_spectrum.py --curvature gn: tangent_gn against an explicit-Jacobian Gauss-Newton
matrix of the script's loss (mean over microbatches of the per-microbatch token-mean cross entropy), on a tiny
randomly initialised Qwen2 in fp64 on CPU. Microbatches are split across chunks and carry different supervised-token
counts, so the per-context weights are exercised; a unit-weight operator is the negative control."""
import importlib.util
from pathlib import Path

import pytest
import torch
from torch.func import functional_call

transformers = pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from nlalib.curvature import NetworkGN  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1]/"scripts"/"analysis"/"tangent_noise_spectrum.py"


def _rms(self, h):
    """Qwen2RMSNorm without its fp32 cast, so forward- and reverse-mode agree to fp64 rounding."""
    return self.weight*h*torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)


def test_tangent_gn_matches_explicit_gauss_newton(monkeypatch):
    import transformers.models.qwen2.modeling_qwen2 as q2
    monkeypatch.setattr(q2.Qwen2RMSNorm, "forward", _rms)
    spec = importlib.util.spec_from_file_location("tns", SCRIPT)
    tns = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tns)
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=23, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32)
    model = Qwen2ForCausalLM(cfg).double().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    body, dev = model.model, torch.device("cpu")
    name = "layers.0.self_attn.q_proj.weight"
    W0 = dict(body.named_parameters())[name].detach().clone()
    dim = 40
    M = torch.randn(W0.numel(), dim, dtype=torch.float64)*0.3

    def weights(theta):
        return {name: W0 + (M @ theta.to(M.dtype)).view_as(W0)}

    def mb(seed, B=3, T=7):
        g = torch.Generator().manual_seed(seed)
        ids = torch.randint(0, 23, (B, T), generator=g)
        lab = ids.clone()
        lab[torch.rand(B, T, generator=g) < .4] = -100
        return dict(input_ids=ids, attention_mask=torch.ones(B, T, dtype=torch.long), labels=lab)
    h_batches = [mb(1), mb(2, B=2)]
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        gn = tns.tangent_gn(model, body, weights, dim, h_batches, 2, dev)   # chunk 2 splits the 3-sequence microbatch
        G = torch.zeros(dim, dim)
        for b in h_batches:
            m = b["labels"][:, 1:] != -100
            kw = {k: v for k, v in b.items() if k != "labels"}

            def logits(th):
                h = functional_call(body, weights(th), args=(), kwargs=kw).last_hidden_state[:, :-1]
                return model.lm_head(h[m])
            th0 = torch.zeros(dim)
            J = torch.func.jacrev(logits)(th0)                 # (N, V, dim)
            p = torch.softmax(logits(th0), -1)[..., None]
            HJ = p*J - p*(p*J).sum(1, keepdim=True)
            G += torch.einsum("nvd,nve->de", J, HJ)/int(m.sum())/len(h_batches)
        lam = torch.linalg.eigvalsh(G).abs().max().item()
        for s in range(3):
            v = torch.randn(dim, generator=torch.Generator().manual_seed(s))
            assert ((gn.gn_into_grad(v).clone() - G @ v).norm()/(lam*v.norm())).item() < 1e-10
        v = torch.randn(dim, generator=torch.Generator().manual_seed(5))
        q, qr = 2*float(gn.quad_forms([v])[0]), float(v @ G @ v)
        assert abs(q - qr) < 1e-10*abs(qr)
        bad = NetworkGN(gn.model, gn.x, None, chunk=1, forward=gn.forward, mask=[torch.ones_like(w) for w in gn.mask])
        assert ((bad.gn_into_grad(v).clone() - G @ v).norm()/(lam*v.norm())).item() > 1e-3
    finally:
        torch.set_default_dtype(old)
