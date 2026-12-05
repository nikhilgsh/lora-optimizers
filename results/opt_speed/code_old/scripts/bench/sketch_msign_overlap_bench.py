"""Can the recipe's sketch update hide behind msign's r x r iterations? Llama-3.2-1B r256 shapes (k 256, l 320), one
CUDA graph per arm, as the compiled step replays:

  msign   : the Gram-space PolarExpress iterations of all 4 shape groups x 2 sides batched (224 x 256 x 256, 8 steps,
            4 products per step), TF32;
  sketch  : per group and side the sketch_fp16c increment Zlᵀ [Zl U | Zl G] (fp16 operands, fp32 output) and the
            bf16 Ny EMA;
  serial  : msign then sketch on one stream;
  overlap : sketch on a second stream forked inside the capture, joined at the end.

Saving = serial - overlap (an upper bound for the real step, where the two also share the step with other work).

  python scripts/bench/sketch_msign_overlap_bench.py --out results/timing/sketch_msign_overlap.txt
"""
import argparse

import torch

R, K, ELL = 256, 256, 320
GROUPS = [("q,o", 32, 2048, 2048), ("k,v", 32, 2048, 512), ("gate,up", 32, 2048, 8192), ("down", 16, 8192, 2048)]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda")
    nb = 2 * sum(n for _, n, _, _ in GROUPS)
    X = torch.randn(nb, R, R, device=dev)
    Rm = X @ X.mT / R
    sk = []
    for _, n, din, dout in GROUPS:
        for d in (din, dout):
            sk.append(dict(Zl=torch.randn(n, R, d, device=dev).half(), U=torch.randn(n, d, K, device=dev).half(),
                           G=torch.randn(n, d, ELL - K, device=dev).half(),
                           Ny=torch.randn(n, d, ELL, device=dev).to(torch.bfloat16)))

    def msign():
        Rr, Q = Rm.clone(), torch.eye(R, device=dev).expand(nb, R, R).clone()
        for _ in range(8):
            R2 = Rr @ Rr
            M = 0.5 * Rr + 0.1 * R2
            M.diagonal(dim1=-2, dim2=-1).add_(1.0)
            Q = M @ Q
            Rr = (M @ Rr) @ M
        return Q

    def sketch():
        for t in sk:
            inc = (t["Zl"].mT @ torch.cat([t["Zl"] @ t["U"], t["Zl"] @ t["G"]], -1)).float()
            t["Ny"].copy_(t["Ny"].float().mul_(0.99).add_(inc, alpha=0.01))

    side = torch.cuda.Stream()

    def overlap():
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            sketch()
        msign()
        torch.cuda.current_stream().wait_stream(side)

    rows = {"msign": graph_time(msign), "sketch": graph_time(sketch),
            "serial": graph_time(lambda: (msign(), sketch())), "overlap": graph_time(overlap)}
    lines = [f"# {torch.cuda.get_device_name()}  torch {torch.__version__}"]
    lines += [f"{k:8s} {v:.3f} ms" for k, v in rows.items()]
    lines.append(f"saving (serial - overlap) {rows['serial'] - rows['overlap']:.3f} ms")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
