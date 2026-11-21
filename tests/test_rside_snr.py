"""CPU checks for the LLM r-side SNR estimator (scripts/diag/rside_snr.py):

1. StreamSNR (streaming S1, S2) equals the toy's rsnr formula (snr_batch, copied from lora_teacher_ce_batched) on the
   same draws.
2. Unbiasedness on synthetic signal + noise: per-direction rows p_j^k = μ_j + σ_j ε^k (ε iid N(0, I_d)), K = 32 draws,
   over many trials the mean of the estimated μ_j² and s_j² match ||μ_j||² and d σ_j² within 4 standard errors, for
   directions whose SNR spans 1e-3 to 10 (the regime the LLM measures).
"""
import os
import sys

import torch

DIAG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "diag")
sys.path.insert(0, DIAG)
from rside_snr import StreamSNR, snr_batch  # noqa: E402


def test_stream_matches_toy_formula():
    g = torch.Generator().manual_seed(0)
    P = torch.randn(32, 8, 50, generator=g, dtype=torch.float64) + torch.linspace(0, 1, 8).view(1, 8, 1)
    acc = StreamSNR()
    for k in range(P.shape[0]):
        acc.add(P[k])
    for x, y in zip(acc.result(), snr_batch(P)):
        torch.testing.assert_close(x, y, rtol=1e-10, atol=1e-12)


def test_unbiased_on_synthetic_signal_plus_noise():
    g = torch.Generator().manual_seed(1)
    n, d, K, T = 6, 40, 32, 3000
    sig = torch.tensor([1.0, 1.0, 1.0, 0.5, 2.0, 1.0], dtype=torch.float64)
    snr_true = torch.tensor([1e-3, 1e-2, 0.1, 1.0, 3.0, 10.0], dtype=torch.float64)
    mu = torch.randn(n, d, generator=g, dtype=torch.float64)
    mu = mu / mu.norm(dim=1, keepdim=True) * (snr_true * d * sig ** 2).sqrt().unsqueeze(1)   # ||μ_j||² = SNR d σ²
    mu2_true, s2_true = (mu * mu).sum(1), d * sig ** 2
    est_mu2, est_s2 = [], []
    for _ in range(T):
        P = mu + sig.view(1, n, 1) * torch.randn(K, n, d, generator=g, dtype=torch.float64)
        acc = StreamSNR()
        for k in range(K):
            acc.add(P[k])
        _, m2, s2 = acc.result()
        est_mu2.append(m2)
        est_s2.append(s2)
    est_mu2, est_s2 = torch.stack(est_mu2), torch.stack(est_s2)
    se_mu2 = est_mu2.std(0) / T ** 0.5
    se_s2 = est_s2.std(0) / T ** 0.5
    z_mu2 = (est_mu2.mean(0) - mu2_true) / se_mu2
    z_s2 = (est_s2.mean(0) - s2_true) / se_s2
    assert z_mu2.abs().max() < 4, (z_mu2, est_mu2.mean(0), mu2_true)
    assert z_s2.abs().max() < 4, (z_s2, est_s2.mean(0), s2_true)
    # the naive plug-in ||p̄||² is biased up by s²/K: at SNR 1e-3 the bias is many SEs, so the test can fail
    naive = est_mu2 + est_s2 / K
    assert ((naive.mean(0)[0] - mu2_true[0]) / se_mu2[0]).abs() > 10
