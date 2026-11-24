"""TF32 vs fp16 vs bf16 (vs int8 / fp8 e4m3, per-matrix loop) tensor-core rate on this GPU: a large square GEMM (peak) and polon's batched r x d x r Gram /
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
        # 8-bit: int8 x int8 -> int32 (torch._int_mm, 2-D only: batch folded into rows when the right operand is
        # shared is not our case, so loop the batch) and fp8 e4m3 x e4m3 -> fp16 (torch._scaled_mm, unit scales)
        for prec in ("int8", "fp8"):
            try:
                if prec == "int8":
                    xs = [torch.randint(-127, 127, (m, k), device=dev, dtype=torch.int8) for _ in range(b)]
                    ys = [torch.randint(-127, 127, (n, k), device=dev, dtype=torch.int8).t() for _ in range(b)]
                    fn = lambda: [torch._int_mm(x_, y_) for x_, y_ in zip(xs, ys)]
                else:
                    one = torch.ones((), device=dev)
                    xs = [torch.randn(m, k, device=dev).to(torch.float8_e4m3fn) for _ in range(b)]
                    ys = [torch.randn(n, k, device=dev).to(torch.float8_e4m3fn).t() for _ in range(b)]
                    fn = lambda: [torch._scaled_mm(x_, y_, one, one, out_dtype=torch.float16) for x_, y_ in zip(xs, ys)]
                tf, ms = rate(fn, flop)
                row.append(f"{prec} {tf:6.1f} T/s {ms:7.3f} ms")
            except Exception as e:      # unsupported on this build / arch: say so instead of failing the table
                row.append(f"{prec} n/a ({type(e).__name__})")
        print(f"{name:20s} | " + " | ".join(row), flush=True)


if __name__ == "__main__":
    main()
