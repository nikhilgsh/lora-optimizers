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


def test_merged_step_parts_sum_and_split():
    import torch
    from lora_playground.optim_diagnostics import merged_step_parts, merged_step_norms
    g = torch.Generator().manual_seed(1)
    A0, B0 = torch.randn(4, 7, generator=g), torch.randn(5, 4, generator=g)
    dA, dB = 1e-2 * torch.randn(4, 7, generator=g), 1e-2 * torch.randn(5, 4, generator=g)
    pre, post = [(A0, B0)], [(A0 + dA, B0 + dB)]
    (dba, bda), = merged_step_parts(post, pre)
    assert abs(dba - (dB @ A0).norm() ** 2) < 1e-4 * dba
    assert abs(bda - (B0 @ dA).norm() ** 2) < 1e-4 * bda
    # frozen A: the whole merged step is dB A0
    (dba, bda), = merged_step_parts([(A0, B0 + dB)], pre)
    assert bda == 0.0 and abs(dba ** 0.5 - merged_step_norms([(A0, B0 + dB)], pre)[0]) < 1e-5
