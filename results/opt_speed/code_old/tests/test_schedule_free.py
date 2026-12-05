"""Schedule-Free + Polyak wrapper (lora_playground/schedule_free.py). CPU only, tiny tensors."""
import argparse
import math
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

from lora_playground import schedule_free as sfm
from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
from lora_playground.optim import build_optimizer


class _LoRAModule(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})
        nn.init.normal_(self.lora_A["default"].weight, std=0.3)
        nn.init.normal_(self.lora_B["default"].weight, std=0.3)

    def forward(self, x):
        return self.lora_B["default"](self.lora_A["default"](x))


class _ToyModel(nn.Module):
    def __init__(self, d=8, r=4):
        super().__init__()
        self.l1 = _LoRAModule(d, d, r)
        self.l2 = _LoRAModule(d, d, r)

    def forward(self, x):
        return self.l2(self.l1(x))


class _PeftLike(nn.Module):
    """save_pretrained / load_adapter over the LoRA params, as checkpoint.py expects."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def save_pretrained(self, path):
        from pathlib import Path
        Path(path).mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().clone() for k, v in self.inner.named_parameters()}, Path(path) / "a.pt")

    def load_adapter(self, path, adapter_name=None, is_trainable=False):
        from pathlib import Path
        st = torch.load(Path(path) / "a.pt", weights_only=False)
        with torch.no_grad():
            for k, v in self.inner.named_parameters():
                v.copy_(st[k])


def _make(opt_type, model):
    if opt_type == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
    if opt_type == "kl-lowrank-polar-lora":
        return build_optimizer(model, optimizer_type=opt_type, lr=1e-2, precond_method="gram_ns",
                               cw_picard_iters=1, lowrank_rank=2, lowrank_oversample=1, lowrank_refresh_every=2,
                               lowrank_state="fp32", cw_merged_fro=True)
    return build_optimizer(model, optimizer_type=opt_type, lr=1e-2)


ARMS = ["adamw", "dimuon-lora", "kl-lowrank-polar-lora"]
_X = torch.randn(4, 8, generator=torch.Generator().manual_seed(1))
_T = torch.randn(4, 8, generator=torch.Generator().manual_seed(2))


def _step(model, opt):
    opt.zero_grad(set_to_none=True)
    loss = (model(_X) - _T).pow(2).mean()
    loss.backward()
    if hasattr(opt, "set_step_loss"):
        opt.set_step_loss(loss.item())
    opt.step()
    return loss.item()


def _ns(**kw):
    p = argparse.ArgumentParser()
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--lr_scheduler_type", default="constant")
    p.add_argument("--warmup_steps", type=int, default=0)
    p.add_argument("--weight_decay", type=float, default=0.0)
    sfm.add_args(p)
    other = []
    for k in ("lr", "lr_scheduler_type", "warmup_steps", "weight_decay"):
        if k in kw:
            other += [f"--{k}", str(kw.pop(k))]
    return p.parse_args(sfm.render_argv(kw) + other)


# (1) off => the base object itself, so training is bitwise the base's
@pytest.mark.parametrize("opt_type", ARMS)
def test_off_is_bitwise_base(opt_type):
    torch.manual_seed(0)
    m1 = _ToyModel()
    torch.manual_seed(0)
    m2 = _ToyModel()
    o1 = _make(opt_type, m1)
    o2 = sfm.from_args(_ns(), _make(opt_type, m2))
    assert not isinstance(o2, sfm.ScheduleFreeWrapper) and not hasattr(o2, "set_step_loss")
    for _ in range(4):
        _step(m1, o1)
        _step(m2, o2)
    for a, b in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(a, b)


# (2) fixed step, beta = 0 => y = z, so the run is the base at lr gamma
@pytest.mark.parametrize("opt_type", ARMS)
def test_fixed_beta0_equals_base(opt_type):
    torch.manual_seed(0)
    m1 = _ToyModel()
    torch.manual_seed(0)
    m2 = _ToyModel()
    o1 = _make(opt_type, m1)
    o2 = sfm.from_args(_ns(schedule_free="on", sf_step="fixed", sf_beta=0.0), _make(opt_type, m2))
    assert isinstance(o2, sfm.ScheduleFreeWrapper)
    for _ in range(6):
        _step(m1, o1)
        _step(m2, o2)
    for a, b in zip(m1.parameters(), m2.parameters()):
        torch.testing.assert_close(b, a, rtol=1e-5, atol=1e-6)


def test_fixed_mode_averages_and_at_x_restores():
    torch.manual_seed(0)
    m = _ToyModel()
    o = sfm.from_args(_ns(schedule_free="on", sf_step="fixed", sf_beta=0.9), _make("adamw", m))
    for _ in range(5):
        _step(m, o)
    y = [p.detach().clone() for p in m.parameters()]
    for p, z, x in zip(m.parameters(), o.z, o.x):
        torch.testing.assert_close(p, 0.9 * x + 0.1 * z)
        # uniform average with c_t = 1/t (gmax constant after step 1)
    with o.at_x():
        for p, x in zip(m.parameters(), o.x):
            assert torch.equal(p, x)
    for p, y0 in zip(m.parameters(), y):
        assert torch.equal(p, y0)


def test_base_momentum_zero_reaches_the_base():
    for opt_type, read in (("dimuon-lora", lambda o: o.param_groups[0]["beta1"]),
                           ("kl-lowrank-polar-lora", lambda o: o.beta1),
                           ("adamw", lambda o: o.param_groups[0]["betas"][0])):
        m = _ToyModel()
        o = sfm.from_args(_ns(schedule_free="on", sf_base_momentum="zero"), _make(opt_type, m))
        assert read(o.base) == 0.0 and o.momentum_changed


def test_trainer_flags_set_on_the_wrapper_reach_the_base():
    m = _ToyModel()
    o = sfm.from_args(_ns(schedule_free="on"), _make("dimuon-lora", m))
    o.some_trainer_flag = True
    assert o.base.some_trainer_flag is True


def test_polyak_guard_counts_and_skips_on_nonpositive_denominator():
    class _Ascent(torch.optim.Optimizer):          # a direction with <g, d> < 0
        def __init__(self, params):
            super().__init__(params, {"lr": 1.0})

        def step(self):
            for g in self.param_groups:
                for p in g["params"]:
                    p.add_(p.grad, alpha=g["lr"])
    m = _ToyModel()
    o = sfm.from_args(_ns(schedule_free="on", sf_include_I="off"), _Ascent(m.parameters()))
    z0 = [z.clone() for z in o.z]
    _step(m, o)
    assert o.guard_hits == 1 and o.gd_nonpos == 1 and o.last["alpha"] == 0.0
    for z, a in zip(o.z, z0):
        assert torch.equal(z, a)


# (3) linear regression with label noise, SGD base, I-free Polyak at m = 2/(2 - beta):
# the note's noise-dominated temperature gap_y / L* = m(1-beta)/(4 - m(1-beta)) = 0.0476 at beta = 0.9
# (its runs with each run's own EMA step: +7% at B = 8). Loose tolerance.
def test_polyak_quadratic_temperature():
    torch.manual_seed(0)
    d, B, sigma, beta, T = 10, 8, 1.0, 0.9, 30000
    lam = torch.linspace(0.5, 2.0, d)
    w_star = torch.randn(d)
    w = nn.Parameter(torch.zeros(d))
    m_mult = 2.0 / (2.0 - beta)
    sgd = torch.optim.SGD([w], lr=1.0)
    o = sfm.ScheduleFreeWrapper(sgd, lr=1.0, beta=beta, step_mode="polyak", m=m_mult, include_I=False,
                                polyak_beta=0.9, log_every=0)
    L_star = sigma ** 2 / 2
    gaps = []
    for t in range(T):
        X = torch.randn(B, d) * lam.sqrt()
        yv = X @ w_star + sigma * torch.randn(B)
        w.grad = None
        loss = 0.5 * (X @ w - yv).pow(2).mean()
        loss.backward()
        o.set_step_loss(loss.item())
        o.step()
        if t > T // 3:
            with torch.no_grad():
                gaps.append(0.5 * (lam * (w - w_star).pow(2)).sum().item())      # L(y) - L*
    rho_pred = m_mult * (1 - beta) / (4 - m_mult * (1 - beta))
    rho = sum(gaps) / len(gaps) / L_star
    assert 0.8 * rho_pred < rho < 1.6 * rho_pred, (rho, rho_pred)
    with o.at_x(), torch.no_grad():
        gap_x = 0.5 * (lam * (w - w_star).pow(2)).sum().item() / L_star
    assert gap_x < 0.2 * rho, (gap_x, rho)                                         # x ships far below y


# (4) checkpoint resume: K steps, save, fresh model + optimizer, load, J steps == K + J uninterrupted
@pytest.mark.parametrize("opt_type", ARMS)
@pytest.mark.parametrize("cfg", [dict(sf_step="polyak"),
                                 dict(sf_step="fixed", sf_beta_schedule="amuse", sf_beta_rho=0.6, sf_beta=0.6,
                                      sf_warmup_steps=2)])
def test_checkpoint_resume_equality(tmp_path, opt_type, cfg):
    K, J = 3, 4
    args = _ns(schedule_free="on", **cfg)

    def fresh():
        torch.manual_seed(0)
        m = _PeftLike(_ToyModel())
        return m, sfm.from_args(args, _make(opt_type, m.inner))

    ref_m, ref_o = fresh()
    for _ in range(K + J):
        _step(ref_m.inner, ref_o)
    m, o = fresh()
    for _ in range(K):
        _step(m.inner, o)
    ck = ckpt_dir_for_step(tmp_path, K)
    save_checkpoint(ck, bare_model=m, optimizer=o, scheduler=None, step=K, total_tokens=0, resume_segment=0,
                    cfg_snapshot={})
    saved = torch.load(ck / "adapter" / "a.pt", weights_only=False) if (ck / "adapter" / "a.pt").exists() else None
    if saved is not None:                                       # the adapter on disk is x, the shipped point
        for (k, v), x in zip(m.inner.named_parameters(), o.x):
            assert torch.equal(saved[k].float(), x)
    del m, o
    m2, o2 = fresh()
    load_checkpoint(tmp_path, bare_model=m2, optimizer=o2)
    assert o2.k == K
    for _ in range(J):
        _step(m2.inner, o2)
    for a, b in zip(ref_m.inner.parameters(), m2.inner.parameters()):
        torch.testing.assert_close(b, a, rtol=1e-5, atol=1e-6)
    for a, b in zip(ref_o.x, o2.x):
        torch.testing.assert_close(b, a, rtol=1e-5, atol=1e-6)


def test_resume_mismatch_raises(tmp_path):
    torch.manual_seed(0)
    m = _PeftLike(_ToyModel())
    o = _make("adamw", m.inner)
    _step(m.inner, o)
    save_checkpoint(ckpt_dir_for_step(tmp_path, 1), bare_model=m, optimizer=o, scheduler=None, step=1,
                    total_tokens=0, resume_segment=0, cfg_snapshot={})
    m2 = _PeftLike(_ToyModel())
    o2 = sfm.from_args(_ns(schedule_free="on"), _make("adamw", m2.inner))
    with pytest.raises(ValueError, match="Schedule-Free"):
        load_checkpoint(tmp_path, bare_model=m2, optimizer=o2)


# (5) argv round trip: spec -> values -> explicit argv -> the TRAINER's parser -> same values
@pytest.mark.parametrize("spec", ["off", "step=polyak,m=1,beta=0.9,include_I=on",
                                  "step=polyak,m=1.82,include_I=off,warmup_steps=50,c_warmup=100,alpha_max=0.5",
                                  "step=fixed,beta=0.6,beta_schedule=amuse,beta_rho=0.8,base_momentum=zero",
                                  "step=polyak,m=1,include_I=on,polyak_lag=on"])
def test_argv_round_trip(spec):
    from lora_playground.train import make_parser
    vals = sfm.spec_to_values(spec)
    argv = sfm.render_argv(vals)
    assert argv[:2] == ["--schedule_free", vals["schedule_free"]]       # rendered in both directions
    ns = make_parser().parse_args(argv)
    for k, v in vals.items():
        assert getattr(ns, k) == v, k
    # the CLI the sweep wrappers call prints the same argv
    out = subprocess.run([sys.executable, "-m", "lora_playground.schedule_free", "argv", spec],
                         capture_output=True, text=True, check=True).stdout.split()
    assert out == argv


def test_validate_rejects_a_decaying_base_schedule():
    with pytest.raises(ValueError, match="constant"):
        sfm.validate_args(_ns(schedule_free="on", lr_scheduler_type="linear"))
    with pytest.raises(ValueError, match="sf_beta_rho"):
        sfm.validate_args(_ns(schedule_free="on", sf_beta_rho=0.5))
    sfm.validate_args(_ns(schedule_free="off", lr_scheduler_type="linear"))


def test_amuse_beta_schedule():
    m = _ToyModel()
    o = sfm.ScheduleFreeWrapper(_make("adamw", m), lr=1e-2, beta=0.6, beta_schedule="amuse", beta_rho=0.8,
                                warmup_steps=10, step_mode="fixed")
    assert o._beta_at(5) == 0.6 and o._beta_at(10) == 0.6
    assert math.isclose(o._beta_at(40), 1 - (10 / 40) ** 0.8 * 0.4)


def test_merged_probe_is_zero_while_x_tracks_z_and_positive_after():
    torch.manual_seed(0)
    m = _ToyModel()
    o = sfm.from_args(_ns(schedule_free="on", sf_step="fixed", sf_c_warmup=2), _make("adamw", m))
    pairs = [(m.l1.lora_A["default"].weight, m.l1.lora_B["default"].weight)]
    probe = sfm.MergedAverageProbe(o, pairs)
    for _ in range(2):                                  # c = 1: x = z, M = B_z A_z
        _step(m, o)
        probe.update()
    assert probe.gaps()["merged_gap_x"] < 1e-6
    for _ in range(4):
        _step(m, o)
        probe.update()
    g = probe.gaps()
    assert 0 < g["merged_gap_x"] < 1


@pytest.mark.parametrize("opt_type", ["dimuon-lora", "kl-lowrank-polar-lora"])
def test_polyak_alpha_and_trajectory_do_not_depend_on_lr(opt_type):
    """Under Polyak, --lr only sets where the base's direction is evaluated; for a base whose step is linear in lr
    the outer step alpha_t and the trajectory are the same at any lr."""
    runs = []
    for lr in (1e-2, 3e-2):
        torch.manual_seed(0)
        m = _ToyModel()
        base = _make(opt_type, m)
        for g in base.param_groups:
            g["lr"] = lr
        o = sfm.from_args(_ns(schedule_free="on", lr=lr, sf_warmup_steps=2, sf_c_warmup=2), base)
        alphas = []
        for _ in range(6):
            _step(m, o)
            alphas.append(o.last["alpha"])
        runs.append((alphas, [p.detach().clone() for p in m.parameters()]))
    a0, a1 = torch.tensor(runs[0][0]), torch.tensor(runs[1][0])
    # Step 1 from one state: alpha is the same to float precision.
    torch.testing.assert_close(a1[:2], a0[:2], rtol=1e-4, atol=0)
    # Later steps differ only by the recovery rounding d = (p_before - p_after)/lr, relative error
    # ~ eps32 |p| / (lr |O|) ~ 1e-5..1e-4 at these lrs; this toy's alpha ~ 1 steps through DiMuon's fp16 polar
    # map amplify it to < 1e-2 by step 6. The Nystrom base stays at float precision throughout.
    tol = 1e-4 if opt_type == "kl-lowrank-polar-lora" else 2e-2
    torch.testing.assert_close(a1, a0, rtol=tol, atol=0)
    for a, b in zip(runs[0][1], runs[1][1]):
        assert ((b - a).norm() / a.norm()).item() < 5 * tol


def _quad_temperature(B, *, include_I, m_mult, lag, T=30000, beta=0.9, seed=0):
    """gap_y / L* on linear regression with label noise (sigma = 1), SGD base, Polyak step (the note's setup)."""
    torch.manual_seed(seed)
    d = 10
    lam = torch.linspace(0.5, 2.0, d)
    w_star = torch.randn(d)
    w = nn.Parameter(torch.zeros(d))
    o = sfm.ScheduleFreeWrapper(torch.optim.SGD([w], lr=1.0), lr=1.0, beta=beta, step_mode="polyak", m=m_mult,
                                include_I=include_I, polyak_beta=0.9, log_every=0, polyak_lag=lag)
    gaps = []
    for t in range(T):
        X = torch.randn(B, d) * lam.sqrt()
        yv = X @ w_star + torch.randn(B)
        w.grad = None
        loss = 0.5 * (X @ w - yv).pow(2).mean()
        loss.backward()
        o.set_step_loss(loss.item())
        o.step()
        if t > T // 3:
            with torch.no_grad():
                gaps.append(0.5 * (lam * (w - w_star).pow(2)).sum().item())
    return sum(gaps) / len(gaps) / 0.5


@pytest.mark.parametrize("B", [1, 8])
def test_lagged_sfplus_reaches_the_predicted_temperature(B):
    """SF+ (I on, m = 1) runs cold at small B because alpha_t and the step share a minibatch (lag off, seed 0:
    0.40x / 0.86x of the prediction at B = 1 / 8). With the lag the cold bias is gone: B = 8 sits at 1.12x of
    gap_y / L* = (1 - beta)/(3 - beta) = 0.0476, and B = 1 overshoots to 1.67x, the per-run noisy-step inflation
    the note reports (+81% at B = 1 with I_t)."""
    rho = _quad_temperature(B, include_I=True, m_mult=1.0, lag=True)
    hi = 2.0 if B == 1 else 1.3
    assert 0.9 * 0.0476 < rho < hi * 0.0476, rho


def test_lag_first_step_takes_no_step():
    m = _ToyModel()
    o = sfm.from_args(_ns(schedule_free="on", sf_polyak_lag="on"), _make("adamw", m))
    z0 = [z.clone() for z in o.z]
    _step(m, o)
    assert o.last["alpha"] == 0.0 and o.guard_hits == 0
    assert all(torch.equal(a, b) for a, b in zip(o.z, z0))
    _step(m, o)
    assert o.last["alpha"] > 0


def test_dimuon_wrapper_renders_sf_and_warmup_explicitly(tmp_path):
    """scripts/sweep/sweep_dimuon_generic.sh positionals 16 (sf) and 17 (warmup_steps) reach train.py's parser
    with the intended values, both off and on (a PATH shim prints the train_lora.py argv instead of training)."""
    import json
    import os
    import shlex
    from pathlib import Path
    from lora_playground.train import make_parser
    repo = Path(__file__).resolve().parents[1]
    shim = tmp_path / "python"
    shim.write_text(f'#!/bin/bash\nif [ "$1" = "train_lora.py" ]; then shift; printf "%s\\n" "$@"; exit 0; fi\n'
                    f'exec {shlex.quote(sys.executable)} "$@"\n')
    shim.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "COMPILE": "0"}

    def argv(*pos):
        out = subprocess.run(["bash", "scripts/sweep/sweep_dimuon_generic.sh", *pos], cwd=repo, env=env,
                             capture_output=True, text=True, check=True).stdout.split("\n")
        return make_parser().parse_args([a for a in out if a != ""])

    common = ["1e-2", "dimuon-lora", "0", "m", "d", "256"]
    off = argv(*common, "hold_power", "4", "60", "20", "0", "0.9", "0", "0.25", "1")
    assert off.schedule_free == "off" and off.warmup_steps == 0
    wsd = argv(*common, "hold_power", "4", "60", "20", "0", "0.9", "0", "0.25", "1", "off", "56")
    assert wsd.schedule_free == "off" and wsd.warmup_steps == 56 and wsd.hold_frac == 0.25
    sf = argv(*common, "constant", "4", "60", "20", "0", "0.9", "0", "none", "none",
              "step=polyak,m=1.818,include_I=off,warmup_steps=56,c_warmup=112,polyak_lag=on")
    assert (sf.schedule_free, sf.sf_m, sf.sf_include_I, sf.sf_warmup_steps, sf.sf_c_warmup, sf.sf_polyak_lag) == \
        ("on", 1.818, "off", 56, 112, "on")
    assert sf.warmup_steps == 0 and sf.lr_scheduler_type == "constant"
    bad = subprocess.run(["bash", "scripts/sweep/sweep_dimuon_generic.sh", *common, "constant", "4", "60", "20",
                          "0", "0.9", "0", "none", "none", "off", "56"], cwd=repo, env=env, capture_output=True)
    assert bad.returncode == 2


def test_recipe_wrapper_renders_sf_and_warmup_explicitly(tmp_path):
    """scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh: positional 45 (sf) and 22 (warmup_steps, with
    hold_power) reach train.py's parser; bound by name exactly as generate_task_file does."""
    import os
    import shlex
    sys.path.insert(0, os.path.expanduser("~/hp_scaling"))
    from generate_task_file import parse_bash_script
    from pathlib import Path
    from lora_playground.train import make_parser
    repo = Path(__file__).resolve().parents[1]
    wrapper = "scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh"
    shim = tmp_path / "python"
    shim.write_text(f'#!/bin/bash\nif [ "$1" = "train_lora.py" ]; then shift; printf "%s\\n" "$@"; exit 0; fi\n'
                    f'exec {shlex.quote(sys.executable)} "$@"\n')
    shim.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "COMPILE": "0"}
    names = parse_bash_script(str(repo / wrapper))

    def argv(cell):
        pos = [str(cell.get(n, d)) for n, d in names]
        out = subprocess.run(["bash", wrapper, *pos], cwd=repo, env=env, capture_output=True, text=True,
                             check=True).stdout.split("\n")
        return make_parser().parse_args([a for a in out if a != ""])

    base = {"lr": "2e-1", "optimizer": "kl-lowrank-polar-lora", "max_steps": "1125", "keep_checkpoints": "0",
            "lora_r": "256", "lowrank_rank": "256"}
    ctl = argv({**base, "lr_scheduler": "hold_power", "hold_frac": "0.5", "decay_power": "1", "warmup_steps": "56"})
    assert (ctl.lr_scheduler_type, ctl.hold_frac, ctl.warmup_steps, ctl.schedule_free) == ("hold_power", 0.5, 56, "off")
    sf = argv({**base, "lr_scheduler": "constant",
               "sf": "step=fixed,beta_schedule=amuse,beta=0.6,beta_rho=0.8,warmup_steps=56,c_warmup=0"})
    assert (sf.schedule_free, sf.sf_step, sf.sf_beta_schedule, sf.sf_beta, sf.sf_beta_rho, sf.sf_warmup_steps) == \
        ("on", "fixed", "amuse", 0.6, 0.8, 56)
    assert sf.warmup_steps == 0 and sf.lr_scheduler_type == "constant"
