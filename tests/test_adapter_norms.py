"""adapter_norms (logged in the merged_step event) equals ||B A||_F, including LoRA rank above a factor width."""
import torch

from lora_playground.optim_diagnostics import adapter_norms


def test_adapter_norms_match_dense():
    g = torch.Generator().manual_seed(0)
    pairs = [(torch.randn(r, d_in, generator=g), torch.randn(d_out, r, generator=g))
             for d_in, d_out, r in ((64, 48, 8), (32, 16, 64), (128, 128, 128))]
    got = adapter_norms(pairs)
    for (A, B), v in zip(pairs, got):
        ref = torch.linalg.matrix_norm((B.double() @ A.double())).item()
        assert abs(v - ref) <= 1e-4 * ref


def test_adapter_norms_zero_B():
    assert adapter_norms([(torch.randn(4, 16), torch.zeros(8, 4))]) == [0.0]
