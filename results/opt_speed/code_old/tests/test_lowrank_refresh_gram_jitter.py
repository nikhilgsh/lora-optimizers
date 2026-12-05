"""The refresh's sketch-Gram Cholesky (LowRankCurvatureWhitenLoRA._refresh_fit) survives an fp32 not-PD failure.

A batch element whose first factorization reports failure is refactored with a larger relative jitter instead of
raising; elements that succeeded are untouched, so the run stays close to one with no failure (CPU).
"""
import linecache
import sys

import torch

from tests.test_head_block_base import _run

_real = torch.linalg.cholesky_ex


def _fail_first(monkeypatch):
    calls = {"n": 0}

    def fake(A, *a, **kw):
        L, info = _real(A, *a, **kw)
        fr = sys._getframe(1)                                 # only the first try on the refresh sketch Gram
        if "Gg + 1e-7" in linecache.getline(fr.f_code.co_filename, fr.f_lineno) and calls["n"] == 0:
            calls["n"] += 1
            info = info.clone()
            info[0] = 1
        return L, info
    monkeypatch.setattr(torch.linalg, "cholesky_ex", fake)
    return calls


def test_failed_gram_cholesky_retries(monkeypatch):
    m0, _ = _run(10)
    calls = _fail_first(monkeypatch)
    m1, _ = _run(10)
    assert calls["n"] == 1
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.isfinite(b).all()
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-4)
