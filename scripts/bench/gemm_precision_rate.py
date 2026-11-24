"""TF32 vs fp16 vs bf16 tensor-core rate on this GPU: a large square GEMM (peak) and polon's batched r x d x r Gram /
r x r x d output shapes (Llama-3.2-1B, r = 256). Prints TFLOP/s per (shape, precision); fp32 accumulation throughout.

    python scripts/bench/gemm_precision_rate.py
"""
import torch


def rate(fn, flop, iters=30):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    ms = e0.elapsed_time(e1) / iters
    return flop / (ms * 1e-3) / 1e12, ms


def main():
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dev = "cuda"
    print(torch.cuda.get_device_name(), torch.__version__)
    r = 256
    # (name, batch, m, k, n): Gram X Xᵀ (r x d)(d x r) and output Q X (r x r)(r x d); batches = stacked pairs per shape
    shapes = [("square 8192", 1, 8192, 8192, 8192),
              ("gram d=2048 b=64", 64, r, 2048, r), ("gram d=8192 b=48", 48, r, 8192, r),
              ("out d=2048 b=64", 64, r, r, 2048), ("out d=8192 b=48", 48, r, r, 8192)]
    for name, b, m, k, n in shapes:
        flop = 2.0 * b * m * k * n
        row = []
        for prec in ("tf32", "fp16", "bf16"):
            dt = torch.float32 if prec == "tf32" else (torch.float16 if prec == "fp16" else torch.bfloat16)
            torch.backends.cuda.matmul.allow_tf32 = prec == "tf32"
            x = torch.randn(b, m, k, device=dev, dtype=dt)
            y = torch.randn(b, k, n, device=dev, dtype=dt)
            out = torch.empty(b, m, n, device=dev, dtype=torch.float32 if prec == "tf32" else dt)
            tf, ms = rate(lambda: torch.bmm(x, y, out=out), flop)
            row.append(f"{prec} {tf:6.1f} TF/s {ms:7.3f} ms")
            del x, y, out
        print(f"{name:20s} | " + " | ".join(row), flush=True)


if __name__ == "__main__":
    main()
