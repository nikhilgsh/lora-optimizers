"""msign_precision="fp16k" (lora_playground/kernels/gram_polar.py) against the fp32 path of optim.msign_gram_shared:
accuracy against an fp64 run of the same iteration, and GPU time per call by CUDA-graph replay.

Inputs: Llama-3.2-1B all-linear LoRA at r = 256, as the recipe calls the routine with --cw_stacked_state (one call per
shape group, (zA (n, r, d_in), zB (n, d_out, r)), 224 matrices in all), each matrix Frobenius-normalized random with
log-spaced singular values (tests/test_msign_shared._mats, kappa = Gram condition number), scaled by 1e-3.
Arms: fp32 with TF32 operands (LORA_MSIGN_TF32=1, the production behaviour of torch 2.7's compiled step), fp32 IEEE
(the TF32-off guard honoured), fp16 (the older half path), fp16k. Timing with and without Ys (the recipe's
cw_fold_apply passes Y = Z T; DiMuon does not).

  python scripts/bench/msign_fp16k_bench.py --out results/timing/msign_fp16k_blackwell.txt
"""
import argparse
import os

import torch

import lora_playground.optim as O
from tests.test_msign_shared import _mats

R = 256
GROUPS = [  # (n, d_in, d_out): q/o, k/v, gate/up, down
    (32, 2048, 2048), (32, 2048, 512), (32, 2048, 8192), (16, 8192, 2048)]


def mats(n, r, d, kappa, seed, dev):
    return (_mats(n=n, r=r, d=d, kappa=kappa, seed=seed) * 1e-3).to(dev)


def inputs(kappa, dev, n_scale=1.0, with_y=False):
    calls = []
    g = torch.Generator(device=dev).manual_seed(0)
    for i, (n, din, dout) in enumerate(GROUPS):
        n = max(1, int(n * n_scale))
        zA = mats(n, R, din, kappa, 10 * i, dev)
        zB = mats(n, R, dout, kappa, 10 * i + 1, dev).transpose(-2, -1).contiguous()
        Ys = None
        if with_y:
            T = torch.randn(R, R, device=dev, generator=g) / R ** 0.5
            Ys = (zA.transpose(-2, -1) @ T).transpose(-2, -1).contiguous(), (zB @ T).contiguous()
        calls.append(((zA, zB), Ys))
    return calls


def run_arm(arm, calls, nsteps):
    os.environ.pop("LORA_MSIGN_TF32", None)
    torch.backends.cuda.matmul.allow_tf32 = arm == "tf32"
    if arm == "tf32":
        os.environ["LORA_MSIGN_TF32"] = "1"
    prec = {"tf32": "fp32", "ieee": "fp32"}.get(arm, arm)
    kw = {"kernel": True} if arm == "fp16k" else {}
    return [O.msign_gram_shared(Zs, nsteps, prec, 1e-8, Ys=Ys, **kw) for Zs, Ys in calls]


def fp64_ref(calls, nsteps, eps=1e-8):
    outs = []
    for Zs, Ys in calls:
        nrm = [Z.double().flatten(1).norm(dim=1).view(-1, 1, 1) + eps for Z in Zs]
        Xs = [Z.double() / n for Z, n in zip(Zs, nrm)]
        Y = None if Ys is None else [y.double() / n for y, n in zip(Ys, nrm)]
        outs.append(O._polar_express_gram_multi(Xs, nsteps=nsteps, dtype=torch.float64, Ys=Y))
    return outs


def relerr(outs, refs):
    e = []
    for o_call, r_call in zip(outs, refs):
        for o, r in zip(o_call, r_call):
            e.append((o.double() - r).flatten(1).norm(dim=1) / r.flatten(1).norm(dim=1))
    return torch.cat(e)


def time_graph(fn, reps=20):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return sorted(ts)[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--nsteps", type=int, default=8)
    ap.add_argument("--arms", default="tf32,ieee,fp16,fp16k")
    args = ap.parse_args()
    dev = "cuda"
    arms = args.arms.split(",")
    lines = [f"# {torch.cuda.get_device_name()}  torch {torch.__version__}  nsteps={args.nsteps}  r={R}  "
             f"groups (n, d_in, d_out)={GROUPS}"]

    def emit(s):
        print(s, flush=True)
        lines.append(s)

    emit("## accuracy: per-matrix ‖out - out_fp64‖_F / ‖out_fp64‖_F, same iteration in fp64 (all 224 matrices)")
    for kappa in (1e2, 1e3, 1e6):
        for with_y in (False, True):
            calls = inputs(kappa, dev, with_y=with_y)
            ref = fp64_ref(calls, args.nsteps)
            for arm in arms:
                e = relerr(run_arm(arm, calls, args.nsteps), ref)
                q = torch.quantile(e, torch.tensor([0.5, 0.9], dtype=e.dtype, device=e.device))
                emit(f"kappa={kappa:.0e} Y={int(with_y)} {arm:6s} median {q[0]:.2e}  p90 {q[1]:.2e}  max {e.max():.2e}")
            del calls, ref
    emit("## time per step's msign (all 4 shape-group calls), CUDA-graph replay, median of 20 (ms)")
    for with_y in (False, True):
        calls = inputs(1e3, dev, with_y=with_y)
        for arm in arms:
            t = time_graph(lambda: run_arm(arm, calls, args.nsteps))
            emit(f"Y={int(with_y)} {arm:6s} {t:.3f} ms")
        del calls
    if args.out:
        with open(args.out, "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
