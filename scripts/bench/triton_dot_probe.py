"""Which tl.dot input precisions compile and run on this GPU / Triton build (one 64x64x32 tile, fp32 / fp16 / bf16
operands; fp32 with input_precision tf32 / tf32x3 / ieee). Prints one line per case with the error head if any."""
import torch
import triton
import triton.language as tl


@triton.jit
def _k(A, B, C, BK: tl.constexpr, PREC: tl.constexpr):
    r = tl.arange(0, 64)
    k = tl.arange(0, BK)
    a = tl.load(A + r[:, None] * BK + k[None, :])
    b = tl.load(B + k[:, None] * 64 + r[None, :])
    tl.store(C + r[:, None] * 64 + r[None, :], tl.dot(a, b, input_precision=PREC))


print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), "triton", triton.__version__)
for dt, precs in ((torch.float32, ("tf32", "tf32x3", "ieee")), (torch.float16, ("ieee",)), (torch.bfloat16, ("ieee",))):
    for prec in precs:
        A = torch.randn(64, 32, device="cuda", dtype=dt)
        B = torch.randn(32, 64, device="cuda", dtype=dt)
        C = torch.empty(64, 64, device="cuda", dtype=torch.float32)
        try:
            _k[(1,)](A, B, C, BK=32, PREC=prec)
            torch.cuda.synchronize()
            ok = torch.allclose(C, (A.float() @ B.float()), rtol=2e-2, atol=2e-2)
            print(f"{dt} {prec}: OK close={ok}")
        except Exception as e:
            print(f"{dt} {prec}: FAIL {type(e).__name__}: {str(e).splitlines()[0][:120]}")
