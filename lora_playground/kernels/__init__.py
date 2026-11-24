"""Hand-fused GPU kernels for the optimizer step (Triton). Each module exposes a torch-level function with an exact
eager reference in the same module, used by its CPU-free correctness test (tests/test_kernels_*.py, CUDA only) and as
the fallback where the kernel does not apply. Requires a Triton whose tl.dot compiles on the target GPU (sm_120:
Triton >= 3.5; the torch 2.7 / Triton 3.3 build fails every tl.dot there, results/timing/triton_dot_probe_blackwell.txt).
"""
import functools


@functools.lru_cache(maxsize=None)
def triton_dot_ok(device_index=0):
    """Whether a Triton tl.dot compiles and runs on this GPU (cached per device). False without CUDA or Triton, and on
    sm_120 with Triton 3.3 (every tl.dot fails there with 'PassManager::run failed')."""
    try:
        import torch
        import triton
        import triton.language as tl
    except ImportError:
        return False
    if not torch.cuda.is_available():
        return False

    @triton.jit
    def _probe(A, B, C):
        r = tl.arange(0, 16)
        a = tl.load(A + r[:, None] * 16 + r[None, :])
        b = tl.load(B + r[:, None] * 16 + r[None, :])
        tl.store(C + r[:, None] * 16 + r[None, :], tl.dot(a, b))
    try:
        dev = torch.device("cuda", device_index)
        A = torch.randn(16, 16, device=dev, dtype=torch.float16)
        C = torch.empty(16, 16, device=dev, dtype=torch.float32)
        _probe[(1,)](A, A, C)
        torch.cuda.synchronize(dev)
        return bool(torch.allclose(C, A.float() @ A.float(), rtol=1e-2, atol=1e-2))
    except Exception:
        return False
