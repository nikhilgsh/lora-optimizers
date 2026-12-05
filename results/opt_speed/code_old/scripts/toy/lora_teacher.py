"""LoRA teacher-student toy driven by the REAL optimizers (lora_playground.train.build_optimizer_from_args).

Model: n_mod independent linear modules sharing the input x ~ N(0, Σ_x), Σ_x = V diag(i^-a) Vᵀ (capacity exponent a).
Each module trains ΔW = (α/r) B A (PEFT orientation: A (r, d_in), B (d_out, r); A Kaiming-uniform, B = 0) toward a
target Δ* = P Q (rank k*), Q = Gaussian · diag(i^((1-β)/2)) Vᵀ so the target's energy in the Σ_x eigenbasis follows the
source exponent β (Meterez et al. arXiv 2607.21716: ⟨u_i, g⟩²/λ_i ∝ i^-β). The frozen base cancels from the MSE, so
only ΔW - Δ* matters. Labels y = Δ* x + σ ε; minibatch loss ½·mean_b,out (ΔW x - y)²; population excess loss
½ tr(E Σ_x Eᵀ)/d_out with E = ΔW - Δ* (exact, no eval sampling).

Optimizers are built from the production argv (recorded run commands) via make_parser + build_optimizer_from_args,
with the production linear-decay scheduler (build_scheduler). Module attributes lora_A / lora_B are ModuleDicts with a
"default" nn.Linear, the layout collect_lora_pairs_named (lora_playground/utils.py) traverses.

Usage (one process runs a list of cells and appends JSON lines):
  python scripts/toy/lora_teacher.py --out results/lora_teacher/runs.jsonl --opts dimuon,polora --Bs 16,128 \
      --lrs 1e-2,3e-2 --seeds 0,1,2 --N 64000
"""
import argparse
import json
import math
import time

import torch
import torch.nn as nn

from lora_playground.train import build_optimizer_from_args, build_scheduler, make_parser

_POLORA = ["--beta1", "0.9", "--curvature_beta", "0.99", "--precond_refresh_every", "10", "--precond_delta", "1e-4",
           "--polar_method", "polar_express", "--muon_ns_steps", "8", "--cw_picard_iters", "1", "--cw_nesterov",
           "--cw_metric_init", "1e-12", "--cw_rebalance_every", "0", "--precond_method", "gram_ns",
           "--higham_iters", "8"]


def opt_argv(name, k, oversample, refresh):
    if name == "dimuon":
        return ["--optimizer", "dimuon-lora"]
    if name == "muon":
        return ["--optimizer", "muon-lora", "--polar_method", "polar_express", "--muon_ns_steps", "8"]
    if name == "polora":
        return ["--optimizer", "kl-diag-polar-lora"] + _POLORA
    if name == "nys":
        return (["--optimizer", "kl-lowrank-polar-lora"] + _POLORA +
                ["--lowrank_rank", str(k), "--lowrank_oversample", str(oversample), "--lowrank_refresh_every",
                 str(refresh), "--no-lowrank_live_spectrum", "--lowrank_stagger", "1", "--lowrank_innovation", "off",
                 "--lowrank_state", "compact"])
    if name == "nys_c":                                 # nys with centered curvature statistics
        return opt_argv("nys", k, oversample, refresh) + ["--cw_center_stats"]
    raise ValueError(name)


class LoRALin(nn.Module):
    def __init__(self, d_in, d_out, r, alpha, gen):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})
        bound = 1.0 / math.sqrt(d_in)                       # PEFT: kaiming_uniform_(a=√5) on A, B = 0
        with torch.no_grad():
            self.lora_A["default"].weight.uniform_(-bound, bound, generator=gen)
            self.lora_B["default"].weight.zero_()
        self.scale = alpha / r

    def dW(self):
        return self.scale * self.lora_B["default"].weight @ self.lora_A["default"].weight


class Toy(nn.Module):
    def __init__(self, n_mod, d_in, d_out, r, alpha, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.mods = nn.ModuleList([LoRALin(d_in, d_out, r, alpha, g) for _ in range(n_mod)])


def make_problem(n_mod, d_in, d_out, kstar, a, beta, seed, device):
    g = torch.Generator().manual_seed(10_000 + seed)
    V, _ = torch.linalg.qr(torch.randn(d_in, d_in, generator=g))
    lam = torch.arange(1, d_in + 1, dtype=torch.float32) ** (-a)
    lam = lam / lam.mean()
    shape = torch.arange(1, d_in + 1, dtype=torch.float32) ** ((1 - beta) / 2)
    targets = []
    for _ in range(n_mod):
        P = torch.randn(d_out, kstar, generator=g) / math.sqrt(kstar)
        Q = (torch.randn(kstar, d_in, generator=g) * shape[None, :]) @ V.T
        D = P @ Q
        Ecur = 0.5 * ((D @ V) ** 2 * lam[None, :]).sum() / d_out      # excess loss of ΔW = 0
        targets.append(D / Ecur.sqrt())                               # normalise: initial excess loss 1 per module
    sq = lam.sqrt()
    return dict(V=V.to(device), sq=sq.to(device), lam=lam.to(device), Dstar=[t.to(device) for t in targets])


def excess(model, pb):
    tot = 0.0
    for m, D in zip(model.mods, pb["Dstar"]):
        E = (m.dW() - D) @ pb["V"]
        tot += 0.5 * ((E ** 2) * pb["lam"][None, :]).sum().item() / D.shape[0]
    return tot / len(model.mods)


def run_cell(opt, B, lr, seed, a_):
    dev = "cuda"
    pb = make_problem(a_.n_mod, a_.d_in, a_.d_out, a_.kstar, a_.a, a_.beta, a_.problem_seed, dev)
    model = Toy(a_.n_mod, a_.d_in, a_.d_out, a_.r, a_.r, seed).to(dev)
    T = a_.N // B
    refresh = max(5, round(a_.refresh_frac * a_.T_ref))
    argv = opt_argv(opt, a_.k, a_.oversample, refresh) + [
        "--lr", repr(lr), "--max_steps", str(T), "--lr_scheduler_type", "linear", "--warmup_steps", "0",
        "--lora_r", str(a_.r), "--lora_alpha", str(a_.r), "--no-log_basic_diagnostics"]
    args = make_parser().parse_args(argv)
    optim, _ = build_optimizer_from_args(args, model, args.optimizer, None, None)
    sched = build_scheduler(args, optim)
    g = torch.Generator(device=dev).manual_seed(1_000_000 + seed)
    rec = [int(round(T * f)) for f in a_.rec_fracs]
    curve = []
    for t in range(T):
        z = torch.randn(B, a_.d_in, device=dev, generator=g)
        x = (z * pb["sq"][None, :]) @ pb["V"].T
        loss = 0.0
        for m, D in zip(model.mods, pb["Dstar"]):
            y = x @ D.T + a_.sigma * torch.randn(B, a_.d_out, device=dev, generator=g)
            pred = x @ m.dW().T
            loss = loss + 0.5 * ((pred - y) ** 2).mean()
        loss = loss / len(model.mods)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        sched.step()
        if t + 1 in rec:
            curve.append((t + 1, excess(model, pb)))
        if not math.isfinite(loss.item()) and t % 50 == 0:
            break
    final = excess(model, pb)
    return dict(opt=opt, B=B, T=T, lr=lr, seed=seed, final=final if math.isfinite(final) else None, curve=curve)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--opts", default="dimuon")
    ap.add_argument("--Bs", default="16")
    ap.add_argument("--lrs", default="1e-2")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--N", type=int, default=64000, help="example budget per run (steps = N / B)")
    ap.add_argument("--n_mod", type=int, default=4)
    ap.add_argument("--d_in", type=int, default=256)
    ap.add_argument("--d_out", type=int, default=128)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--kstar", type=int, default=48)
    ap.add_argument("--a", type=float, default=1.0, help="capacity exponent of Σ_x")
    ap.add_argument("--beta", type=float, default=0.15, help="source exponent")
    ap.add_argument("--sigma", type=float, default=1.0, help="label-noise std")
    ap.add_argument("--k", type=int, default=16, help="Nystrom rank (production k = r)")
    ap.add_argument("--oversample", type=int, default=16)
    ap.add_argument("--refresh_frac", type=float, default=200 / 9000, help="Nystrom refresh as a fraction of T_ref")
    ap.add_argument("--T_ref", type=int, default=4000, help="reference horizon for the refresh period (batch-16 T)")
    ap.add_argument("--problem_seed", type=int, default=0)
    ap.add_argument("--rec_fracs", default="0.125,0.25,0.375,0.5,0.625,0.75,0.875,1.0")
    a_ = ap.parse_args()
    a_.rec_fracs = [float(x) for x in a_.rec_fracs.split(",")]
    torch.backends.cuda.matmul.allow_tf32 = False
    for opt in a_.opts.split(","):
        for B in [int(x) for x in a_.Bs.split(",")]:
            for lr in [float(x) for x in a_.lrs.split(",")]:
                for seed in [int(x) for x in a_.seeds.split(",")]:
                    t0 = time.time()
                    res = run_cell(opt, B, lr, seed, a_)
                    res.update(sec=round(time.time() - t0, 1), knobs=dict(
                        N=a_.N, n_mod=a_.n_mod, d_in=a_.d_in, d_out=a_.d_out, r=a_.r, kstar=a_.kstar, a=a_.a,
                        beta=a_.beta, sigma=a_.sigma, k=a_.k, oversample=a_.oversample))
                    with open(a_.out, "a") as fh:
                        fh.write(json.dumps(res) + "\n")
                    print(json.dumps({k: res[k] for k in ("opt", "B", "T", "lr", "seed", "final", "sec")}), flush=True)


if __name__ == "__main__":
    main()
