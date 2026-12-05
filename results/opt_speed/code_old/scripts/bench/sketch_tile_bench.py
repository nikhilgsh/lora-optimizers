"""Tile/config sweep of the two fused-sketch kernels (lora_playground.kernels.sketch) at the PRODUCTION layouts of
Llama-3.2-1B r256 polon (fp32 Ny, K = None as under precond one-sided, side B's g the transposed view of the stacked
(n, d_out, r) gradient, l = 256 + 64): projection Y0 = g dw [U|G] and accumulation Ny <- cb Ny + (1-cb) dw gᵀ W
timed separately (CUDA-graph replay, summed over the 8 pair-sides), every config checked against the current kernel.
Run in the warm worker: mu-worker run ... -- --micro scripts.bench.sketch_tile_bench [--quick] [--out <txt>]"""
import argparse
import itertools

import torch

from lora_playground.kernels import sketch as SK

R, KU, KG = 256, 256, 64
SIDES = [("qo A", 32, 2048, "A"), ("qo B", 32, 2048, "B"), ("kv A", 32, 2048, "A"), ("kv B", 32, 512, "B"),
         ("gu A", 32, 2048, "A"), ("gu B", 32, 8192, "B"), ("dn A", 16, 8192, "A"), ("dn B", 16, 2048, "B")]


def graph_time(fn, reps=20):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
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


def make_side(n, d, side, gen):
    if side == "A":
        g = torch.randn(n, R, d, device="cuda", generator=gen) * 1e-3
    else:
        g = (torch.randn(n, d, R, device="cuda", generator=gen) * 1e-3).transpose(-2, -1)
    dw = torch.rand(n, d, device="cuda", generator=gen) + 0.5
    U = torch.randn(n, d, KU, device="cuda", generator=gen) / d ** 0.5
    G = torch.randn(n, d, KG, device="cuda", generator=gen) / d ** 0.5
    Ny = torch.randn(n, d, KU + KG, device="cuda", generator=gen) * 1e-6
    return g, dw, U, G, Ny


def p1_orig(g, dw, U, G, BM, BN, BK, w, st):
    n, r, d = g.shape
    ell = U.shape[-1] + G.shape[-1]
    Y0 = torch.empty(n, r, ell, device=g.device)
    SK._sketch_project_kernel[(ell // BN, r // BM, n)](
        g, dw, U, G, Y0, r, d, U.shape[-1], ell, g.stride(0), g.stride(1), g.stride(2), dw.stride(0),
        U.stride(0), U.stride(1), U.stride(2), G.stride(0), G.stride(1), G.stride(2),
        Y0.stride(0), Y0.stride(1), Y0.stride(2), Y0, 0, 0, 0, 0, BM=BM, BN=BN, BK=BK, STAGE=False,
        num_warps=w, num_stages=st)
    return Y0


def p2_orig(Ny, g, dw, W, cb, BM, BN, BK, w, st):
    n, r, d = g.shape
    ell = Ny.shape[-1]
    SK._sketch_accumulate_kernel[(ell // BN, (d + BM - 1) // BM, n)](
        g, dw, W, Ny, r, d, ell, cb, 1.0 - cb, g.stride(0), g.stride(1), g.stride(2), dw.stride(0),
        W.stride(0), W.stride(1), W.stride(2), Ny.stride(0), Ny.stride(1), Ny.stride(2),
        BM=BM, BN=BN, BK=BK, HAS_DW=True, num_warps=w, num_stages=st)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--which", default="p1,p2")
    ap.add_argument("--arm", action="append", default=[], help="check: optimizer extra flags per arm (first = ref)")
    ap.add_argument("--gscale", type=float, default=1.0, help="check: grad_scale_buf (clip coefficient)")
    ap.add_argument("--check_steps", type=int, default=5)
    a = ap.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    gen = torch.Generator(device="cuda").manual_seed(0)
    data = [make_side(n, d, sd, gen) for _, n, d, sd in SIDES] if set(a.which.split(",")) - {"check"} else []
    cb = 0.99
    lines = [f"# {torch.cuda.get_device_name()} torch {torch.__version__}"]
    # references (fp32, no TF32)
    Y0ref = [g * dw.unsqueeze(1) @ torch.cat([U, G], -1) for g, dw, U, G, _ in data]
    Wl = [(y / R).contiguous() for y in Y0ref]
    recs = []

    def y_err(Ys):
        return max(((y - yr).norm() / yr.norm()).item() for y, yr in zip(Ys, Y0ref))

    if "check" in a.which:      # production step (compiled), same grads: each arm's Ny and factors vs the first arm's
        import os
        import torch._inductor.config as icfg
        from scripts.bench import optim_step_fast as OSF
        OSF.FULLGRAPH = True
        os.environ["LORA_MSIGN_TF32"] = "1"             # the timing requests' --env / --inductor settings
        icfg.coordinate_descent_tuning = True
        torch.backends.cuda.matmul.allow_tf32 = True
        res = []
        for extra in a.arm:
            torch._dynamo.reset()
            m, opt, _ = OSF.build("recipe_b16", extra + " --step_compile_mode default")   # no CUDA graphs: a
            #                                     correctness check, and capture in a long-lived worker is fragile
            opt.grad_scale_buf.fill_(a.gscale)
            gen = torch.Generator(device="cuda").manual_seed(0)
            for _ in range(a.check_steps):
                for p in m.parameters():
                    p.grad.copy_(torch.randn(p.shape, device="cuda", generator=gen) * 1e-3)
                opt.step()
            torch.cuda.synchronize()
            res.append(([s["Ny"].clone() for s in opt._lr_store.values()], [p.detach().clone() for p in m.parameters()],
                        [opt.pair_state[i][k].clone() for i in sorted(opt.pair_state) for k in ("Q", "P")]))
            del m, opt
            torch.cuda.empty_cache()
        for extra, (ny, ps, qp) in zip(a.arm[1:], res[1:]):
            eny = max(((x - y).norm() / y.norm()).item() for x, y in zip(ny, res[0][0]))
            bit = all(torch.equal(x, y) for x, y in zip(ny, res[0][0]))
            ep = max(((x - y).norm() / y.norm()).item() for x, y in zip(ps, res[0][1]))
            eq = max(((x - y).norm() / y.norm()).item() for x, y in zip(qp, res[0][2]))
            lines.append(f"CHECK gscale={a.gscale} steps={a.check_steps} [{extra}] vs [{a.arm[0]}]: Ny max rel err "
                         f"{eny:.2e} (bitwise {bit}), Q/P max rel err {eq:.2e}, factors max rel err {ep:.2e}")
            print(lines[-1], flush=True)
        torch.backends.cuda.matmul.allow_tf32 = False
    if "pytest" in a.which:     # the GPU kernel tests, on this GPU
        import pytest
        rc = pytest.main(["-q", "-x", "-p", "no:cacheprovider", "tests/test_kernels_sketch.py", "-k", "gpu"])
        lines.append(f"PYTEST tests/test_kernels_sketch.py -k gpu: exit {int(rc)}")
        print(lines[-1], flush=True)
    if "probe" in a.which:      # MMA rate ceiling: cuBLAS GEMM TF32 vs fp16 vs bf16
        x = torch.randn(8192, 8192, device="cuda")
        for name, dt, tf in (("fp32 tf32", torch.float32, True), ("fp16", torch.float16, False),
                             ("bf16", torch.bfloat16, False)):
            torch.backends.cuda.matmul.allow_tf32 = tf
            xx = x.to(dt)
            t = graph_time(lambda: xx @ xx, reps=10)
            lines.append(f"GEMM 8192^3 {name}: {t:.3f} ms = {2 * 8192 ** 3 / t / 1e9:.0f} TFLOPS")
            print(lines[-1], flush=True)
        torch.backends.cuda.matmul.allow_tf32 = False
    if "u16" in a.which:        # Ω operand bytes: fp16 U (cw_step_fuse u16's persistent copy) and fp16 G
        cfgs = [(64, 32, 1, 4, 3), (64, 32, 2, 4, 3), (64, 16, 2, 4, 3), (64, 32, 2, 4, 2), (64, 64, 2, 4, 2),
                (128, 32, 1, 8, 2), (128, 32, 2, 8, 2), (128, 16, 2, 8, 3), (128, 32, 1, 4, 2), (256, 16, 1, 8, 2)]
        for uh, gh in ((True, False), (True, True)):
            dd = [(g, dw, U.half() if uh else U, G.half() if gh else G) for g, dw, U, G, _ in data]
            for c in cfgs:
                f = [lambda g=g, dw=dw, U=U, G=G: SK._project_wide(g, dw, U, G, *c) for g, dw, U, G in dd]
                try:
                    err = y_err([fi() for fi in f])
                    t = graph_time(lambda: [fi() for fi in f])
                    lines.append(f"P1 wide U16={uh} G16={gh} {c}: {t:.3f} ms (err {err:.1e})")
                except Exception as e:
                    lines.append(f"P1 wide U16={uh} G16={gh} {c}: FAILED {type(e).__name__}")
                print(lines[-1], flush=True)
            for c in [(64, 64, 64, 4, 3), (128, 64, 32, 8, 3), (128, 64, 64, 8, 3), (128, 64, 32, 4, 3)]:
                f = [lambda g=g, dw=dw, U=U, G=G: p1_orig(g, dw, U, G, *c) for g, dw, U, G in dd]
                err = y_err([fi() for fi in f])
                t = graph_time(lambda: [fi() for fi in f])
                lines.append(f"P1 orig U16={uh} G16={gh} {c}: {t:.3f} ms (err {err:.1e})")
                print(lines[-1], flush=True)
    if "p1" in a.which:
        cfgs = [("orig", (64, 64, 64, 4, 3))]
        if not a.quick:
            cfgs += [("orig", c) for c in [(64, 64, 32, 4, 3), (64, 64, 32, 4, 4), (128, 64, 32, 8, 3),
                                           (128, 64, 64, 8, 3), (256, 64, 32, 8, 3), (64, 64, 64, 8, 3),
                                           (64, 64, 16, 4, 4)]]
            cfgs += [("wide", c) for c in itertools.product((64,), (16, 32), (1, 2, 4, 8), (4, 8), (2, 3))]
            cfgs += [("wide", c) for c in itertools.product((128,), (16,), (1, 2, 4), (8,), (2,))]
        for kind, c in cfgs:
            try:
                if kind == "orig":
                    f = [lambda g=g, dw=dw, U=U, G=G: p1_orig(g, dw, U, G, *c) for g, dw, U, G, _ in data]
                else:
                    BM, BK, S, w, st = c
                    f = [lambda g=g, dw=dw, U=U, G=G: SK._project_wide(g, dw, U, G, BM, BK, S, w, st)
                         for g, dw, U, G, _ in data]
                err = y_err([fi() for fi in f])
                t = graph_time(lambda: [fi() for fi in f])
                lines.append(f"P1 {kind} {c}: {t:.3f} ms  (Y0 rel err vs fp32 {err:.1e})")
                recs.append({"k": "p1", "kind": kind, "cfg": c, "ms": t, "err": err})
            except Exception as e:      # a config that does not compile (shared memory) is skipped
                lines.append(f"P1 {kind} {c}: FAILED {type(e).__name__}: {str(e)[:120]}")
            print(lines[-1], flush=True)
    if "p2" in a.which:
        Nref = [Ny * cb + (1 - cb) * (dw.unsqueeze(-1) * (g.transpose(-2, -1) @ W))
                for (g, dw, U, G, Ny), W in zip(data, Wl)]
        cfgs = [("orig", (128, 64, 32, 8, 3))]
        if not a.quick:
            cfgs += [("orig", c) for c in [(64, 64, 32, 4, 3), (128, 64, 64, 8, 3), (256, 64, 32, 8, 3),
                                           (128, 64, 16, 8, 4), (128, 64, 32, 4, 3), (64, 64, 32, 8, 3),
                                           (128, 64, 32, 8, 2)]]
            cfgs += [("wide", c) for c in itertools.product((32, 64), (16, 32), (4, 8), (2, 3))]
            cfgs += [("wide", c) for c in itertools.product((128,), (16,), (8,), (2,))]
        for kind, c in cfgs:
            try:
                Nys = [Ny.clone() for *_, Ny in data]
                if kind == "orig":
                    f = [lambda Ny=Ny, g=g, dw=dw, W=W: p2_orig(Ny, g, dw, W, cb, *c)
                         for Ny, (g, dw, *_), W in zip(Nys, data, Wl)]
                else:
                    BM, BK, w, st = c
                    f = [lambda Ny=Ny, g=g, dw=dw, W=W: SK._accumulate_wide(Ny, g, dw, W, cb, BM, BK, w, st, ku=KU)
                         for Ny, (g, dw, *_), W in zip(Nys, data, Wl)]
                for fi in f:
                    fi()
                err = max((((N - Nr) - (N0 * 0)).norm() / (Nr - N0 * cb).norm()).item()
                          for N, Nr, (*_, N0) in zip(Nys, Nref, data))
                t = graph_time(lambda: [fi() for fi in f])
                lines.append(f"P2 {kind} {c}: {t:.3f} ms  (Ny increment rel err vs fp32 {err:.1e})")
                recs.append({"k": "p2", "kind": kind, "cfg": c, "ms": t, "err": err})
            except Exception as e:
                lines.append(f"P2 {kind} {c}: FAILED {type(e).__name__}: {str(e)[:120]}")
            print(lines[-1], flush=True)
    for k in ("p1", "p2"):
        rs = sorted([r for r in recs if r["k"] == k], key=lambda r: r["ms"])[:5]
        lines.append(f"BEST {k}: " + "; ".join(f"{r['kind']} {r['cfg']} {r['ms']:.3f}" for r in rs))
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    return recs


if __name__ == "__main__":
    main()
