"""CPU harness (scratch): the optimizer built from train_lora.py's own parser on a tiny LoRA module, synthetic grads."""
import contextlib, io, os, sys
import torch
from torch import nn

WT = os.environ.get("AUDIT_WT", "/mnt/home/nghosh/lora/.claude/worktrees/agent-af885378e1aad72ef")
sys.path.insert(0, WT)   # scratch probe only: the worktree is the import root
from lora_playground.train import make_parser, build_optimizer_from_args  # noqa: E402
from tests.test_lowrank_refresh_cholqr import Tiny  # noqa: E402

torch.set_num_threads(4)
R = 6
HEAD = ("--model_name x --lr 8e-2 --lr_scheduler_type hold_power --hold_frac 0.5 --decay_power 1 "
        f"--optimizer kl-lowrank-polar-lora --seed 0 --lora_r {R} --lora_alpha {R} ").split()
# the candidate arm as run (coh_clean: polon_clean/arm.sh + coh_short.sh extras), sizes scaled to the tiny module
CAND_RUN = HEAD + ("--precond one-sided --cw_merged_fro --precond_delta 1e-4 --polar_method polar_express "
                   "--muon_ns_steps 6 --lowrank_rank 6 --lowrank_oversample 16 --lowrank_refresh_every 4 "
                   "--lowrank_refresh_warmup --lowrank_sketch_stride 2 --lowrank_probe rademacher "
                   "--lowrank_ny_store resid8 --cw_momentum_dtype bf16 --log_basic_diagnostics "
                   "--optim_diagnostics_every 100 --lowrank_forward_est --lowrank_track oi "
                   "--lowrank_track_start first --lowrank_track_floor --lowrank_track_rebase "
                   "--lowrank_track_log_every 100").split()


def build(flags, seed=0):
    args = make_parser().parse_args(flags)
    torch.manual_seed(seed)
    m = Tiny()
    for n, p in m.named_parameters():
        nn.init.normal_(p, std=0.3)
        if "lora_B" in n:
            nn.init.zeros_(p)
    opt, _ = build_optimizer_from_args(args, m, "kl-lowrank-polar-lora", None, None)
    return args, m, opt


def grads(m, t):
    g = torch.Generator().manual_seed(1000 + t)
    for p in m.parameters():
        p.grad = torch.randn(p.shape, generator=g) * (1 + torch.arange(p.shape[-1]) % 5) * 1e-3


def run(flags, steps=24, hook=None, quiet=True):
    args, m, opt = build(flags)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf if quiet else sys.stdout):
        for t in range(1, steps + 1):
            grads(m, t)
            if hook is not None:
                hook(t, m, opt, "pre")
            opt.step()
            if hook is not None:
                hook(t, m, opt, "post")
    return torch.cat([p.detach().flatten() for p in m.parameters()]), opt, buf.getvalue()


def swap(flags, name, val):
    """flags with --name replaced by val (None = removed; True = bare flag; list = that many tokens)."""
    out, i = [], 0
    key = "--" + name
    while i < len(flags):
        if flags[i] in (key, "--no-" + name):
            i += 1
            while i < len(flags) and not flags[i].startswith("--"):
                i += 1
            continue
        out.append(flags[i]); i += 1
    if val is None:
        return out
    if val is True:
        return out + [key]
    if val is False:
        return out + ["--no-" + name]
    return out + [key] + ([str(v) for v in val] if isinstance(val, (list, tuple)) else [str(val)])
