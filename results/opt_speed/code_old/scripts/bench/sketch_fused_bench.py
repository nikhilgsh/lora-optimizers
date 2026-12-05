"""lora_playground.kernels.sketch.sketch_update vs the current production sketch (sketch_fp16c: Z = Kᵀ g / sqrt(r),
Zw = Z dw, fp16 operands with a per-pair power-of-two scale, Zlᵀ (Zl Ω), fp32 EMA on Ny), compiled, at the
Llama-3.2-1B r256 shapes (both sides of the four groups), CUDA-graph replay; Ny bf16 (compact) and fp32 (fp32 state).
Correctness: fused vs the eager fp32 reference.   python scripts/bench/sketch_fused_bench.py --out <txt>"""
import argparse

import torch

from lora_playground.kernels.sketch import (sketch_flush, sketch_flush_ref, sketch_stage, sketch_stage_ref,
                                           sketch_update, sketch_update_ref)

M = 4      # batched sketch: steps staged per flush

R, K, ELL = 256, 256, 320
SIDES = [("q,o A", 32, 2048), ("q,o B", 32, 2048), ("k,v A", 32, 2048), ("k,v B", 32, 512), ("gate,up A", 32, 2048),
         ("gate,up B", 32, 8192), ("down A", 16, 8192), ("down B", 16, 2048)]


def graph_time(fn, reps=30):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


@torch.compile(dynamic=False)
def production(Ny, g, dw, Kc, U16, G16, sc, cb):
    r = g.shape[-2]
    Z = Kc.transpose(-2, -1) @ g / r ** 0.5
    Zw = Z * dw.unsqueeze(1)
    Zl = (Zw * sc).half()
    inc = Zl.transpose(-2, -1) @ torch.cat([Zl @ U16, Zl @ G16], -1)
    Ny.copy_((Ny.float() * cb + inc.float() / sc.square() * (1.0 - cb)).to(Ny.dtype))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    lines = [f"# {torch.cuda.get_device_name()} torch {torch.__version__} (ms per call, CUDA-graph replay)"]
    for nydt in (torch.bfloat16, torch.float32):
        tp = tf = tb = 0.0
        for name, n, d in SIDES:
            gen = torch.Generator(device="cuda").manual_seed(0)
            g = torch.randn(n, R, d, device="cuda", generator=gen) * 1e-3
            dw = torch.rand(n, d, device="cuda", generator=gen) + 0.5
            Kc = torch.linalg.cholesky(torch.eye(R, device="cuda") + 0.1 * (lambda x: x @ x.mT / R)(
                torch.randn(n, R, R, device="cuda", generator=gen)))
            U = torch.linalg.qr(torch.randn(n, d, K, device="cuda", generator=gen))[0].half()
            G = (torch.randn(n, d, ELL - K, device="cuda", generator=gen) / d ** 0.5).half()
            Ny0 = (torch.randn(n, d, ELL, device="cuda", generator=gen) * 1e-6).to(nydt)
            sc = torch.full((n, 1, 1), 2.0 ** 8, device="cuda")
            Nr = sketch_update_ref(Ny0.clone().float(), g, dw, Kc, U, G, 0.99)
            Nf = sketch_update(Ny0.clone(), g, dw, Kc, U, G, 0.99).float()
            err = ((Nf - Nr).norm() / Nr.norm()).item()
            Ny = Ny0.clone()
            t_p = graph_time(lambda: production(Ny, g, dw, Kc, U, G, sc, 0.99))
            t_f = graph_time(lambda: sketch_update(Ny, g, dw, Kc, U, G, 0.99, check=False))
            GD = torch.zeros(n, M * R, d, device="cuda", dtype=torch.bfloat16)
            Wst = torch.zeros(n, M * R, ELL, device="cuda")
            GDr, Wr = GD.clone(), Wst.clone()
            Nb, Nbr = Ny0.clone(), Ny0.clone().float()
            for i in range(M):
                sketch_stage(GD, Wst, i, g, dw, Kc, U, G, 0.99)
                sketch_stage_ref(GDr, Wr, i, g, dw, Kc, U, G, 0.99)
            sketch_flush(Nb, GD, Wst, M, R, 0.99)
            sketch_flush_ref(Nbr, GDr, Wr, M, R, 0.99)
            errb = ((Nb.float() - Nbr).norm() / Nbr.norm()).item()

            def batched():
                for i in range(M):
                    sketch_stage(GD, Wst, i, g, dw, Kc, U, G, 0.99, check=False)
                sketch_flush(Nb, GD, Wst, M, R, 0.99, check=False)
            t_b = graph_time(batched) / M
            tp += t_p
            tf += t_f
            tb += t_b
            lines.append(f"Ny {str(nydt)[6:]:8s} {name:10s} n={n} d={d}: production {t_p:.3f}  fused {t_f:.3f} "
                         f"(err {err:.1e})  batched/step {t_b:.3f} (err vs ref {errb:.1e})")
        lines.append(f"TOTAL Ny {str(nydt)[6:]}: production {tp:.3f} ms, fused {tf:.3f} ms, batched m={M} {tb:.3f} ms")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
