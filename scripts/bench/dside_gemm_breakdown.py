"""Per-GEMM GPU time of kl-lowrank-polar-lora's optimizer step, Llama-3.2-1B r256 (k 256, l 320), one-sided.

Each batched matmul the compiled step issues per (shape group, side) is timed alone at its real shape and
precision (fp32 operands, TF32 on, as train.py), captured in a CUDA graph and replayed (as the step runs under
--step_compile_mode reduce-overhead). Rows are grouped by the step part that issues them:
  apply_whiten / apply_unwhiten: R̂^-1/2 z = z + ((z U) diag(kmh)) Uᵀ (A) / z + U (kmh ⊙ (Uᵀ z)) (B)
      (optim.LowRankCurvatureWhitenLoRA._lowrank_isqrt, called at optim.py op_whiten / op_unwhiten);
  sketch: Ny <- cb Ny + (1-cb) Zwᵀ [Zw U | Zw G] (_lowrank_observe);
  msign: Gram-space PolarExpress (msign_gram_shared): Gram, nsteps x (r x r iteration), apply;
  merged_fro: the six r x r Grams of merged_fro_step.
The sum over all rows is checked against the profiled TF32 GEMM total of the step (results/timing/profile_b1).

  python scripts/bench/dside_gemm_breakdown.py --out results/timing/dside_gemm_breakdown.txt
"""
import argparse

import torch

R, K, ELL = 256, 256, 320
P = ELL - K
# (name, n pairs, d_in, d_out): Llama-3.2-1B, 16 layers; q/o, k/v, gate/up, down
GROUPS = [("q,o", 32, 2048, 2048), ("k,v", 32, 2048, 512), ("gate,up", 32, 2048, 8192), ("down", 16, 8192, 2048)]


def timed(fn, reps=50):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--msign_steps", type=int, default=8)
    ap.add_argument("--dtypes", default="fp32",
                    help="comma list of GEMM input dtypes to time (fp32 = TF32 as train.py; bf16/fp16 = low-precision "
                         "inputs as --cw_lowp_gemms, fp32 accumulation)")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    allrows = {}
    for dt in a.dtypes.split(","):
        allrows[dt] = bench(dev, a, {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dt])
    report(a, allrows)


def bench(dev, a, dtype):
    rows = []
    rn = lambda *s: torch.randn(*s, device=dev, dtype=dtype)
    for gname, n, din, dout in GROUPS:
        for side, d in (("A", din), ("B", dout)):
            U, G = rn(n, d, K), rn(n, d, P)
            ck, cr, cl = rn(n, R, K), rn(n, K, R), rn(n, R, ELL)
            if side == "A":
                z = rn(n, R, d)
                ap1 = lambda: z @ U                                   # r x d . d x k
                ap2 = lambda: ck @ U.transpose(-2, -1)                # r x k . k x d
            else:
                z = rn(n, d, R)
                ap1 = lambda: U.transpose(-2, -1) @ z                 # k x d . d x r
                ap2 = lambda: U @ cr                                  # d x k . k x r
            for part in ("apply_whiten", "apply_unwhiten"):
                rows.append((part, gname, side, "U-projection", timed(ap1)))
                rows.append((part, gname, side, "U-expansion", timed(ap2)))
            Zw = rn(n, R, d)
            rows.append(("sketch", gname, side, "Zw U", timed(lambda: Zw @ U)))
            rows.append(("sketch", gname, side, "Zw G", timed(lambda: Zw @ G)))
            rows.append(("sketch", gname, side, "Zwᵀ [.]", timed(lambda: Zw.transpose(-2, -1) @ cl)))
            # msign (Gram form) on z: Gram, nsteps iterations (2 r^3 matmuls each), apply
            rr = rn(n, R, R)
            zz = z if side == "A" else z.transpose(-2, -1)            # small side r first
            rows.append(("msign", gname, side, "Gram", timed(lambda: zz @ zz.transpose(-2, -1))))
            rows.append(("msign", gname, side, f"{a.msign_steps}x iter (2 r^3)",
                         a.msign_steps * 2 * timed(lambda: rr @ rr)))
            rows.append(("msign", gname, side, "apply", timed(lambda: rr @ zz)))
            # merged_fro_step: three r x r Grams of d x r operands per side
            rows.append(("merged_fro", gname, side, "3 Grams", 3 * timed(lambda: zz @ zz.transpose(-2, -1))))
    return rows


def report(a, allrows):
    lines = []
    for dt, rows in allrows.items():
        lines += [f"## dtype {dt}"] + table(rows)
    lines.insert(0, f"# {torch.cuda.get_device_name()}  torch {torch.__version__}")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


def table(rows):
    lines = [f"{'part':15s} {'group':8s} side {'gemm':22s} ms"]
    for p, g, s, nm, ms in rows:
        lines.append(f"{p:15s} {g:8s} {s:4s} {nm:22s} {ms:.3f}")
    lines.append("")
    tot = {}
    for p, g, s, nm, ms in rows:
        tot[p] = tot.get(p, 0.0) + ms
    for p, v in tot.items():
        lines.append(f"TOTAL {p:15s} {v:.2f} ms")
    lines.append(f"TOTAL all            {sum(tot.values()):.2f} ms")
    grp = {}
    for p, g, s, nm, ms in rows:
        if p in ("apply_whiten", "apply_unwhiten", "sketch"):
            grp[(g, s)] = grp.get((g, s), 0.0) + ms
    for (g, s), v in grp.items():
        lines.append(f"d-side by group {g:8s} {s} {v:.2f} ms")
    lines.append("")
    return lines


if __name__ == "__main__":
    main()
