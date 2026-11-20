"""CPU checks for the batched CE LoRA toy runner (scripts/toy/lora_teacher_ce_batched.py).

1. PerCellLR reproduces, per cell, the exact float32 operation each optimizer applies to a python-float lr.
2. Equivalence: a cell run alone through the single-cell loop of scripts/toy/lora_teacher_ce.run_cell (re-stated
   below on CPU, because run_cell hard-codes device "cuda") matches the same cell inside a batch of 8 different
   cells (other lrs, B, m, seeds and a diverging lr), for dimuon, polora and nys.
3. No coupling: the target cell's curve is identical in two batches with different companions.
"""
import argparse
import math
import os
import sys

import pytest
import torch
import torch.nn as nn

TOY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "toy")


@pytest.fixture(scope="module")
def mods():
    # scripts/toy is a directory of scripts importing each other as siblings (`import lora_teacher as lt`), not
    # an installable package, so the test puts it on the path the way running a script there does.
    sys.path.insert(0, TOY)
    import lora_teacher as lt
    import lora_teacher_ce as ce
    import lora_teacher_ce_batched as tb
    yield lt, ce, tb
    sys.path.remove(TOY)


def tiny_ns(ce, **over):
    ap = argparse.ArgumentParser()
    ce.add_args(ap)
    a_ = ap.parse_args([])
    a_.__dict__.update(dict(N=400, d_in=16, d_h=16, V=32, r=4, kstar=4, k=4, oversample=4, n_eval=256,
                            base_scale=1.0, delta_scale=0.3, T_ref=0))
    a_.__dict__.update(over)
    return a_


def reference(lt, ce, tb, c, rec_fracs):
    """lora_teacher_ce.run_cell's linear-schedule loop, on CPU, with abmap_cell's m (B·m examples per step)."""
    from lora_playground.train import build_optimizer_from_args, build_scheduler, make_parser
    dev = "cpu"
    pb = ce.make_problem(c, dev)
    net = ce.Net(c.d_in, c.d_h, c.V, c.r, c.seed).to(dev)
    T = c.N // c.B
    args = make_parser().parse_args(tb.cell_argv(c, c.lr, T))
    optim, _ = build_optimizer_from_args(args, net, args.optimizer, None, None)
    sched = build_scheduler(args, optim)
    g = torch.Generator(device=dev).manual_seed(1_000_000 + c.seed)
    rec = {int(round(T * f)) for f in rec_fracs}
    curve = [(0, ce.evaluate(net, pb)[0])]
    for t in range(T):
        x, p = ce.sample(pb, c, c.B * c.m, g, dev)
        y = torch.multinomial(p, 1, generator=g).squeeze(1)
        loss = nn.functional.cross_entropy(net.logits(x, pb), y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        sched.step()
        if t + 1 in rec:
            curve.append((t + 1, ce.evaluate(net, pb)[0]))
    return curve


def test_per_cell_lr_matches_scalar_ops(mods):
    _, _, tb = mods
    torch.manual_seed(0)
    lrs = [0.3, 1e-3, 2.7]
    x = torch.rand(3) + 0.1                                      # CurvatureWhitenLoRA: rho = lr / (c_A s_B + c_B s_A)
    got = tb.PerCellLR(lrs, "cpu") / x
    want = torch.stack([lr / x[j:j + 1] for j, lr in enumerate(lrs)]).flatten()
    assert torch.equal(got, want)
    d = torch.randn(3, 4, 5)                                     # Dimuon: -(lr·√r·(r/32)^0.175) · d
    r = 4
    got = -(tb.PerCellLR(lrs, "cpu") * math.sqrt(r) * (r / 32) ** 0.175) * d
    want = torch.stack([-(lr * math.sqrt(r) * (r / 32) ** 0.175) * d[j] for j, lr in enumerate(lrs)])
    assert torch.equal(got, want)
    with pytest.raises(TypeError):
        float(tb.PerCellLR(lrs, "cpu"))
    with pytest.raises(RuntimeError):
        tb.PerCellLR(lrs, "cpu") / torch.ones(2)


LR = {"dimuon": 0.03, "polora": 0.3, "nys": 0.3}


@pytest.mark.parametrize("opt", ["dimuon", "polora", "nys"])
def test_batched_matches_single_cell_and_is_uncoupled(mods, opt):
    lt, ce, tb = mods
    torch.backends.cuda.matmul.allow_tf32 = False
    rec_fracs = [i / 10 for i in range(1, 11)]
    lr = LR[opt]
    target = tiny_ns(ce, opt=opt, B=4, m=1, lr=lr, seed=0, beta1=None)
    ref = reference(lt, ce, tb, target, rec_fracs)
    comp_a = [dict(B=4, m=1, lr=lr / 3, seed=1), dict(B=4, m=1, lr=lr * 3, seed=2), dict(B=8, m=1, lr=lr, seed=0),
              dict(B=4, m=4, lr=lr, seed=3), dict(B=8, m=2, lr=lr * 3, seed=1), dict(B=4, m=1, lr=lr, seed=4),
              dict(B=4, m=1, lr=1e30, seed=5)]                               # last one must diverge
    # batch b: the same shapes (batch size, B, m per position) with different companions' lr and seed, so every
    # kernel sees the same batch layout and the target's curve must be BITWISE equal if no quantity couples cells
    comp_b = [dict(k, lr=k["lr"] * 1.7 if k["lr"] < 1e3 else lr / 7, seed=k["seed"] + 11) for k in comp_a]
    batch_a = [target] + [tiny_ns(ce, opt=opt, beta1=None, **k) for k in comp_a]
    batch_b = [target] + [tiny_ns(ce, opt=opt, beta1=None, **k) for k in comp_b]
    ra = tb.run_batch_robust(batch_a, "cpu", rec_fracs)
    rb = tb.run_batch_robust(batch_b, "cpu", rec_fracs)
    ca, cb = ra[0]["curve"], rb[0]["curve"]
    assert [t for t, _ in ref] == [t for t, _, _ in ca] == [t for t, _, _ in cb]
    diff_ref = max(abs(k1 - k2) for (_, k1), (_, k2, _) in zip(ref, ca))
    assert all(math.isfinite(k) for _, k in ref)
    # single-cell path vs inside a batch: fp32 reduction order of bmm vs mm in the forward (and, for Dimuon, of
    # its fp16 Polar Express at a different batch count), carried through 100 steps; KL ~ 0.3 here
    assert diff_ref < 1e-4, diff_ref
    assert ca == cb                                   # different companions, same layout: bitwise, no coupling
    assert ra[-1]["final"] is None and ra[-1]["diverged_at"] is not None   # lr 1e30 companion: quarantined
    lrs = [lr_t for _, _, lr_t in ca]
    assert lrs[0] == lr and lrs[-1] == pytest.approx(lr / (target.N // target.B))


def test_variant_beta1_configs_probes(mods):
    """dimuon_p2 (ce_momentum.DimuonPow at power 1/2) and polora at beta1 0.5, mixed (a, beta, tau_max) teachers and
    per-cell probes in one batch: the dimuon_p2 cell matches ce_momentum.build's single-cell optimizer, is bitwise
    independent of its companions, and the probes are recorded."""
    lt, ce, tb = mods
    import ce_momentum as cm
    from lora_playground.train import build_optimizer_from_args, make_parser  # noqa: F401
    rec_fracs = [i / 10 for i in range(1, 11)]
    target = tiny_ns(ce, opt="dimuon_p2", B=4, m=1, lr=0.03, seed=0, beta1=0.5, a=2.0, beta=0.5)
    # reference: lora_teacher_ce.run_cell's loop with ce_momentum.build's optimizer
    pb = ce.make_problem(target, "cpu")
    net = ce.Net(target.d_in, target.d_h, target.V, target.r, target.seed)
    T = target.N // target.B
    refresh = max(5, round(target.refresh_frac * tb.t_ref(target)))
    optim, sched = cm.build("dimuon_p2", 0.5, 0.03, T, refresh, net, target)
    g = torch.Generator().manual_seed(1_000_000 + target.seed)
    rec = {int(round(T * f)) for f in rec_fracs}
    ref = [(0, ce.evaluate(net, pb)[0])]
    for t in range(T):
        x, p = ce.sample(pb, target, target.B, g, "cpu")
        y = torch.multinomial(p, 1, generator=g).squeeze(1)
        loss = nn.functional.cross_entropy(net.logits(x, pb), y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        sched.step()
        if t + 1 in rec:
            ref.append((t + 1, ce.evaluate(net, pb)[0]))
    probe = dict(bn_fracs=[0.5], d1_fracs=[0.5], probe_window=2, n_gbar=512, K=16, b=4, groups=4)
    comp = lambda s: [dict(opt="dimuon_p2", B=4, m=1, lr=0.01 * s, seed=s, beta1=0.5, a=1.0, beta=0.15),
                      dict(opt="dimuon", B=4, m=2, lr=0.03, seed=s, beta1=0.9, tau_max=3.0),
                      dict(opt="polora", B=4, m=1, lr=0.3, seed=s, beta1=0.5),
                      dict(opt="nys", B=4, m=1, lr=0.3, seed=s, beta1=None, a=2.0)]
    ra = tb.run_batch([target] + [tiny_ns(ce, **k, **probe) for k in comp(1)], "cpu", rec_fracs)
    rb = tb.run_batch([target] + [tiny_ns(ce, **k, **probe) for k in comp(2)], "cpu", rec_fracs)
    assert ra[0]["curve"] == rb[0]["curve"]
    assert max(abs(k1 - k2) for (_, k1), (_, k2, _) in zip(ref, ra[0]["curve"])) < 1e-4
    for r in ra[1:]:
        kinds = [p_["kind"] for p_ in r["probes"]]
        assert kinds.count("d1") == 2 and kinds.count("bnoise") == 1
        assert all(math.isfinite(p_["d1"]) for p_ in r["probes"] if p_["kind"] == "d1")
        assert math.isfinite(next(p_["B_over_Bnoise"] for p_ in r["probes"] if p_["kind"] == "bnoise"))


def test_polora_nonest_matches_ce_momentum(mods):
    """polora_nonest (kl-diag-polar-lora + --no-cw_nesterov) builds with cw_nesterov False and, inside a batch with
    companions (incl. Nesterov polora at the same beta1), matches ce_momentum.build's single-cell optimizer."""
    lt, ce, tb = mods
    import ce_momentum as cm
    rec_fracs = [i / 10 for i in range(1, 11)]
    target = tiny_ns(ce, opt="polora_nonest", B=4, m=1, lr=0.3, seed=0, beta1=0.5)
    argv = tb.cell_argv(target, 0.3, 100)
    assert argv.index("--no-cw_nesterov") > argv.index("--cw_nesterov")
    pb = ce.make_problem(target, "cpu")
    net = ce.Net(target.d_in, target.d_h, target.V, target.r, target.seed)
    T = target.N // target.B
    refresh = max(5, round(target.refresh_frac * tb.t_ref(target)))
    optim, sched = cm.build("polora_nonest", 0.5, 0.3, T, refresh, net, target)
    assert optim.cw_nesterov is False
    g = torch.Generator().manual_seed(1_000_000 + target.seed)
    rec = {int(round(T * f)) for f in rec_fracs}
    ref = [(0, ce.evaluate(net, pb)[0])]
    for t in range(T):
        x, p = ce.sample(pb, target, target.B, g, "cpu")
        y = torch.multinomial(p, 1, generator=g).squeeze(1)
        loss = nn.functional.cross_entropy(net.logits(x, pb), y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        sched.step()
        if t + 1 in rec:
            ref.append((t + 1, ce.evaluate(net, pb)[0]))
    built = tb.build_instance(_prepared(ce, tb, target), 0)
    assert built.cw_nesterov is False
    comp = [dict(opt="polora_nonest", B=4, m=1, lr=0.1, seed=1, beta1=0.5),
            dict(opt="polora", B=4, m=1, lr=0.3, seed=0, beta1=0.5)]
    ra = tb.run_batch([target] + [tiny_ns(ce, **k) for k in comp], "cpu", rec_fracs)
    assert max(abs(k1 - k2) for (_, k1), (_, k2, _) in zip(ref, ra[0]["curve"])) < 1e-4
    # the Nesterov companion at the same (lr, seed, beta1) is a different trajectory: the flag reached the optimizer
    assert ra[2]["curve"] != ra[0]["curve"]


def _prepared(ce, tb, c):
    """One cell with the attributes build_instance reads (net, lr, T)."""
    import copy
    c = copy.copy(c)
    c.net = ce.Net(c.d_in, c.d_h, c.V, c.r, c.seed)
    c.T = c.N // c.B
    return [c]


A2_VARIANTS = {"polora_onesided": dict(precond="one-sided", cw_nesterov=True),
               "polora_onesided_nonest": dict(precond="one-sided", cw_nesterov=False),
               "polora_unpinned": dict(cw_unpinned=True, cw_no_radius=False, precond="product"),
               "polora_noradius": dict(cw_no_radius=True, cw_unpinned=False, precond="product")}


@pytest.mark.parametrize("opt", sorted(A2_VARIANTS))
def test_a2_variant_builds(mods, opt):
    """Each sweep-A2 PoLoRA variant builds (through the runner's build_instance) with the attributes its flag sets."""
    lt, ce, tb = mods
    c = _prepared(ce, tb, tiny_ns(ce, opt=opt, B=4, m=1, lr=0.3, seed=0, beta1=0.5))
    built = tb.build_instance(c, 0)
    for k, v in A2_VARIANTS[opt].items():
        assert getattr(built, k) == v, (k, getattr(built, k), v)
    assert built.beta1 == 0.5
    assert (opt in tb.SCALAR_LR) == (opt in ("polora_unpinned", "polora_noradius"))


@pytest.mark.parametrize("opt", ["polora_noradius", "polora_onesided_nonest"])
def test_a2_variant_matches_single_cell(mods, opt):
    """A scalar-lr variant (one instance per base lr) and a PerCellLR variant, each inside a batch with companions at
    other lrs / seeds and a diverging companion, match the single-cell loop and are bitwise companion-independent."""
    lt, ce, tb = mods
    rec_fracs = [i / 10 for i in range(1, 11)]
    target = tiny_ns(ce, opt=opt, B=4, m=1, lr=0.03, seed=0, beta1=0.5)
    ref = reference(lt, ce, tb, target, rec_fracs)
    comp = lambda k: [dict(lr=0.03, seed=1 + k), dict(lr=0.01 * (k + 1), seed=2), dict(lr=0.1, seed=3 + k),
                      dict(lr=1e30, seed=5)]
    ra = tb.run_batch_robust([target] + [tiny_ns(ce, opt=opt, B=4, m=1, beta1=0.5, **d) for d in comp(0)], "cpu",
                             rec_fracs)
    rb = tb.run_batch_robust([target] + [tiny_ns(ce, opt=opt, B=4, m=1, beta1=0.5, **d) for d in comp(1)], "cpu",
                             rec_fracs)
    assert max(abs(k1 - k2) for (_, k1), (_, k2, _) in zip(ref, ra[0]["curve"])) < 1e-4
    if opt not in tb.SCALAR_LR:                       # PerCellLR: same layout -> bitwise
        assert ra[0]["curve"] == rb[0]["curve"]
    assert ra[-1]["final"] is None


def test_nys_noradius_builds_and_matches_single_cell(mods):
    """nys_noradius: kl-lowrank-polar-lora with --cw_no_radius builds as LowRankCurvatureWhitenLoRA with
    cw_no_radius True, matches the single-cell loop inside a batch, and differs from nys at the same lr / seed."""
    lt, ce, tb = mods
    c = _prepared(ce, tb, tiny_ns(ce, opt="nys_noradius", B=4, m=1, lr=0.03, seed=0, beta1=0.9))
    built = tb.build_instance(c, 0)
    assert type(built).__name__ == "LowRankCurvatureWhitenLoRA" and built.cw_no_radius is True
    assert "nys_noradius" in tb.SCALAR_LR
    rec_fracs = [i / 10 for i in range(1, 11)]
    target = tiny_ns(ce, opt="nys_noradius", B=4, m=1, lr=0.03, seed=0, beta1=0.9)
    ref = reference(lt, ce, tb, target, rec_fracs)
    comp = [dict(opt="nys_noradius", lr=0.1, seed=1), dict(opt="nys", lr=0.03, seed=0)]
    ra = tb.run_batch([target] + [tiny_ns(ce, B=4, m=1, beta1=0.9, **d) for d in comp], "cpu", rec_fracs)
    assert max(abs(k1 - k2) for (_, k1), (_, k2, _) in zip(ref, ra[0]["curve"])) < 1e-4
    assert ra[2]["curve"] != ra[0]["curve"]


@pytest.mark.parametrize("opt,cls", [("polora_fro", "CurvatureWhitenLoRA"), ("nys_fro", "LowRankCurvatureWhitenLoRA")])
def test_fro_variants_build_and_match_single_cell(mods, opt, cls):
    """polora_fro / nys_fro (--cw_fro_magnitude) build with cw_fro_magnitude True, match the single-cell loop inside a
    batch, and change the trajectory against the radius-rule arm at the same lr / seed (the flag is honoured)."""
    lt, ce, tb = mods
    built = tb.build_instance(_prepared(ce, tb, tiny_ns(ce, opt=opt, B=4, m=1, lr=0.03, seed=0, beta1=0.9)), 0)
    assert type(built).__name__ == cls and built.cw_fro_magnitude is True and opt in tb.SCALAR_LR
    rec_fracs = [i / 10 for i in range(1, 11)]
    target = tiny_ns(ce, opt=opt, B=4, m=1, lr=0.03, seed=0, beta1=0.9)
    ref = reference(lt, ce, tb, target, rec_fracs)
    std = opt.replace("_fro", "")
    comp = [dict(opt=opt, lr=0.1, seed=1), dict(opt=std, lr=0.03, seed=0)]
    ra = tb.run_batch([target] + [tiny_ns(ce, B=4, m=1, beta1=0.9, **d) for d in comp], "cpu", rec_fracs)
    assert max(abs(k1 - k2) for (_, k1), (_, k2, _) in zip(ref, ra[0]["curve"])) < 1e-4
    assert ra[2]["curve"] != ra[0]["curve"]


@pytest.mark.parametrize("opt", ["polora_mfro", "polora_onesided_mfro", "nys_mfro", "nys_mspec", "dimuon_mfro",
                                 "polora_fw_mfro"])
def test_mfro_variants_set_merged_norm_per_cell(mods, opt):
    """One step of a 3-cell instance with per-cell lrs: every cell's merged first-order update
    ||scale (B dA + dB A)||_F equals its own lr (B != 0 after a few steps, and at the B = 0 start)."""
    lt, ce, tb = mods
    torch.manual_seed(0)
    lrs = [0.01, 0.03, 0.002]
    cells = []
    for j, lr in enumerate(lrs):
        c = tiny_ns(ce, opt=opt, B=4, m=1, lr=lr, seed=j, beta1=0.9)
        c.net = ce.Net(c.d_in, c.d_h, c.V, c.r, c.seed)
        c.T = 100
        cells.append(c)
    optim = tb.build_instance(cells, 1)
    if opt != "dimuon_mfro":
        assert optim.cw_merged_fro is True and optim.cw_merged_lora_scale == cells[0].net.m2.scale
        assert optim.cw_merged_keep_split is (opt == "nys_mspec")
        assert (optim.precond == "one-sided") is (opt == "polora_onesided_mfro")
    scale = cells[0].net.m2.scale
    mods_ = [c.net.m2 for c in cells]
    g = torch.Generator().manual_seed(3)
    for step in range(4):
        A0 = [m.lora_A["default"].weight.detach().clone() for m in mods_]
        B0 = [m.lora_B["default"].weight.detach().clone() for m in mods_]
        for m in mods_:
            for w in (m.lora_A["default"].weight, m.lora_B["default"].weight):
                w.grad = torch.randn(w.shape, generator=g)
        optim.param_groups[0]["lr"] = tb.PerCellLR(lrs, "cpu")
        optim.step()
        for j, m in enumerate(mods_):
            dA = m.lora_A["default"].weight.detach() - A0[j]
            dB = m.lora_B["default"].weight.detach() - B0[j]
            merged = scale * (B0[j] @ dA + dB @ A0[j])
            torch.testing.assert_close(merged.norm(), torch.tensor(lrs[j]), rtol=1e-4, atol=0)
        if step == 0:
            assert all(float(b.abs().max()) == 0 for b in B0)          # the B = 0 start
    assert float(optim.merged_fro_floor_hits.sum()) == 0 and float(optim.merged_fro_steps.min()) == 4


def test_polora_mfro_matches_single_cell(mods):
    lt, ce, tb = mods
    rec_fracs = [i / 10 for i in range(1, 11)]
    target = tiny_ns(ce, opt="polora_mfro", B=4, m=1, lr=0.03, seed=0, beta1=0.9)
    ref = reference(lt, ce, tb, target, rec_fracs)
    comp = [dict(opt="polora_mfro", lr=0.1, seed=1), dict(opt="polora", lr=0.03, seed=0)]
    ra = tb.run_batch([target] + [tiny_ns(ce, B=4, m=1, beta1=0.9, **d) for d in comp], "cpu", rec_fracs)
    assert max(abs(k1 - k2) for (_, k1), (_, k2, _) in zip(ref, ra[0]["curve"])) < 1e-4
    assert ra[2]["curve"] != ra[0]["curve"]
    assert ra[0]["mfro_steps"] == 2 * (target.N // target.B)          # both slots, every step


def test_polora_fw_builds_and_matches_single_cell(mods):
    lt, ce, tb = mods
    built = tb.build_instance(_prepared(ce, tb, tiny_ns(ce, opt="polora_fw", B=4, m=1, lr=0.03, seed=0, beta1=0.9)), 0)
    assert built.precond == "factorwise" and built.cw_merged_fro is False
    rec_fracs = [i / 10 for i in range(1, 11)]
    target = tiny_ns(ce, opt="polora_fw", B=4, m=1, lr=0.3, seed=0, beta1=0.9)
    ref = reference(lt, ce, tb, target, rec_fracs)
    comp = [dict(opt="polora_fw", lr=0.1, seed=1), dict(opt="polora", lr=0.3, seed=0)]
    ra = tb.run_batch([target] + [tiny_ns(ce, B=4, m=1, beta1=0.9, **d) for d in comp], "cpu", rec_fracs)
    assert max(abs(k1 - k2) for (_, k1), (_, k2, _) in zip(ref, ra[0]["curve"])) < 1e-4
    assert ra[2]["curve"] != ra[0]["curve"]


def test_h1_probe_matches_each_magnitude_rule(mods):
    """H1 probe from realized steps: polora's radius rho_A = sigma_max(dA) equals lr / (sigma_max(A) + sigma_max(B))
    on the pre-step factors (to the power-iteration tolerance); noradius's equals lr_t; mfro's effective step
    ||B dA + dB A||_F / lr_t is 1."""
    lt, ce, tb = mods
    rec_fracs = [i / 10 for i in range(1, 11)]
    cells = [tiny_ns(ce, opt=o, B=4, m=1, lr=lr, seed=0, beta1=0.9, h1_diag=True)
             for o, lr in (("polora", 0.1), ("polora_noradius", 0.03), ("polora_mfro", 0.03))]
    res = tb.run_batch(cells, "cpu", rec_fracs)
    for r in res:
        pr = [p_ for p_ in r["probes"] if p_["kind"] == "h1"]
        assert len(pr) == len(rec_fracs)
        for p_ in pr[1:]:                             # step 1 starts at B = 0 (sigma_max(B) = 0 is fine too)
            for s_ in ("m1", "m2"):
                q = p_[s_]
                if r["opt"] == "polora":
                    assert q["rho_A"] == pytest.approx(q["rho_hat"], rel=2e-2)
                elif r["opt"] == "polora_noradius":
                    assert q["rho_A"] == pytest.approx(p_["lr_t"], rel=2e-2)
                else:
                    assert q["eff"] == pytest.approx(1.0, rel=1e-4)
                assert 1.0 <= q["sr_A"] <= 4.0 + 1e-6 and 1.0 <= q["sr_B"] <= 4.0 + 1e-6   # r = 4
                assert 1.0 - 1e-6 <= q["sr_U"] <= 8.0 + 1e-6                                # rank(U) <= 2r


def test_wsd_and_constant_schedules(mods):
    lt, ce, tb = mods
    c = tiny_ns(ce, opt="polora_mfro", B=4, m=1, lr=0.2, seed=0, beta1=0.9, schedule="wsd", wsd_frac=0.1)
    lrs = tb.lr_schedule(c, 100)
    assert lrs[:90] == [0.2] * 90 and lrs[90] == pytest.approx(0.2) and lrs[95] == pytest.approx(0.1)
    assert lrs[99] == pytest.approx(0.02)
    c2 = tiny_ns(ce, opt="polora_mfro", B=4, m=1, lr=0.2, seed=0, beta1=0.9, schedule="constant")
    assert tb.lr_schedule(c2, 50) == [0.2] * 50


@pytest.mark.parametrize("T", [1, 7, 1125, 9000])
def test_ramp_w0_equals_linear_bit_for_bit(mods, T):
    """schedule 'ramp' with ramp_w = 0 is the HF linear decay ('linear', build_scheduler's lambda) exactly, for any r0."""
    lt, ce, tb = mods
    lin = tiny_ns(ce, opt="nys_mfro", B=4, m=1, lr=0.3 * 1.41, seed=0, beta1=0.9, schedule="linear")
    for r0 in (0.3, 1.0):
        ramp = tiny_ns(ce, opt="nys_mfro", B=4, m=1, lr=0.3 * 1.41, seed=0, beta1=0.9, schedule="ramp", ramp_w=0.0,
                       ramp_r0=r0)
        assert tb.lr_schedule(ramp, T) == tb.lr_schedule(lin, T)


def test_ramp_trace(mods):
    """ramp_w = 0.25, r0 = 0.3 at T = 100: 0.3 eta_p at t = 0, linear to eta_p at t = 25, then linear to 0 at T."""
    lt, ce, tb = mods
    c = tiny_ns(ce, opt="dimuon_mfro", B=4, m=1, lr=2.0, seed=0, beta1=0.9, schedule="ramp", ramp_w=0.25,
                ramp_r0=0.3)
    lrs = tb.lr_schedule(c, 100)
    assert len(lrs) == 100 and lrs[0] == pytest.approx(0.6) and lrs[25] == pytest.approx(2.0)
    assert lrs[10] == pytest.approx(2.0 * (0.3 + 0.7 * 10 / 25)) and lrs[24] < lrs[25]
    assert lrs[50] == pytest.approx(2.0 * 50 / 75) and lrs[99] == pytest.approx(2.0 / 75)
    hold = tiny_ns(ce, opt="dimuon_mfro", B=4, m=1, lr=2.0, seed=0, beta1=0.9, schedule="ramp", ramp_w=0.25,
                   ramp_r0=1.0)
    assert tb.lr_schedule(hold, 100)[:26] == [2.0] * 26


def test_cos_and_poly_schedules(mods):
    """'cos' = lr (1 + cos(pi t/T))/2 and 'poly' = lr (1 - t/T)^p; poly with p = 1 equals 'linear' to float rounding."""
    _, ce, tb = mods
    T = 100
    c = tiny_ns(ce, opt="nys_mfro", B=4, m=1, lr=0.5, seed=0, beta1=0.9, schedule="cos")
    lrs = tb.lr_schedule(c, T)
    assert lrs[0] == 0.5 and abs(lrs[50] - 0.25) < 1e-12 and 0 < lrs[-1] < 1e-3
    q = tiny_ns(ce, opt="nys_mfro", B=4, m=1, lr=0.5, seed=0, beta1=0.9, schedule="poly", poly_p=2.0)
    lq = tb.lr_schedule(q, T)
    assert lq[0] == 0.5 and abs(lq[50] - 0.125) < 1e-12 and abs(lq[-1] - 0.5e-4) < 1e-15
    p1 = tiny_ns(ce, opt="nys_mfro", B=4, m=1, lr=0.5, seed=0, beta1=0.9, schedule="poly", poly_p=1.0)
    lin = tiny_ns(ce, opt="nys_mfro", B=4, m=1, lr=0.5, seed=0, beta1=0.9, schedule="linear")
    assert max(abs(u - v) for u, v in zip(tb.lr_schedule(p1, T), tb.lr_schedule(lin, T))) < 1e-15


def test_wsd_cell_matches_hand_scheduled_single_cell(mods):
    """A WSD cell inside a batch (with a linear and a constant companion) equals the single-cell loop that sets the
    group lr to lr_schedule[t] by hand before every step."""
    lt, ce, tb = mods
    from lora_playground.train import build_optimizer_from_args, make_parser
    rec_fracs = [i / 10 for i in range(1, 11)]
    target = tiny_ns(ce, opt="polora_mfro", B=4, m=1, lr=0.05, seed=0, beta1=0.9, schedule="wsd", wsd_frac=0.2)
    pb = ce.make_problem(target, "cpu")
    net = ce.Net(target.d_in, target.d_h, target.V, target.r, target.seed)
    T = target.N // target.B
    args = make_parser().parse_args(tb.cell_argv(target, target.lr, T))
    optim, _ = build_optimizer_from_args(args, net, args.optimizer, None, None)
    lrs = tb.lr_schedule(target, T)
    g = torch.Generator().manual_seed(1_000_000 + target.seed)
    rec = {int(round(T * f)) for f in rec_fracs}
    ref = [(0, ce.evaluate(net, pb)[0])]
    for t in range(T):
        x, p = ce.sample(pb, target, target.B, g, "cpu")
        y = torch.multinomial(p, 1, generator=g).squeeze(1)
        loss = nn.functional.cross_entropy(net.logits(x, pb), y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.param_groups[0]["lr"] = lrs[t]
        optim.step()
        if t + 1 in rec:
            ref.append((t + 1, ce.evaluate(net, pb)[0]))
    comp = [dict(lr=0.05, seed=1, schedule="linear"), dict(lr=0.03, seed=2, schedule="constant")]
    ra = tb.run_batch([target] + [tiny_ns(ce, opt="polora_mfro", B=4, m=1, beta1=0.9, **d) for d in comp], "cpu",
                      rec_fracs)
    assert max(abs(k1 - k2) for (_, k1), (_, k2, _) in zip(ref, ra[0]["curve"])) < 1e-4
    assert ra[0]["knobs"]["schedule"] == "wsd" and ra[0]["knobs"]["wsd_frac"] == 0.2


@pytest.mark.parametrize("opt", ["nys_mfro", "dimuon_mfro"])
def test_sharp_probe_leaves_training_unchanged(mods, opt):
    lt, ce, tb = mods
    rec_fracs = [i / 10 for i in range(1, 11)]
    plain = tiny_ns(ce, opt=opt, B=4, m=1, lr=0.05, seed=0, beta1=0.9)
    probed = tiny_ns(ce, opt=opt, B=4, m=1, lr=0.05, seed=0, beta1=0.9, sharp_fracs=[0.25, 0.5, 1.0])
    ra = tb.run_batch([plain], "cpu", rec_fracs)
    rb = tb.run_batch([probed], "cpu", rec_fracs)
    assert ra[0]["curve"] == rb[0]["curve"]
    sh = [p_ for p_ in rb[0]["probes"] if p_["kind"] == "sharp"]
    assert [p_["frac"] for p_ in sh] == [0.25, 0.5, 1.0]
    for p_ in sh:
        assert 0 < p_["c_crit"] < float("inf") and p_["dnorm2"] > 0 and math.isfinite(p_["h"])


def test_drain_checkpoint_matches_constant_run(mods):
    """A drain cell (constant lr to drain_t0, then lr / drain_div; N = B (t0 + extra), T_ref pinned) has the constant-lr
    run's KL at the checkpoint step, its lr list switches at t0, and it records the checkpoint eval."""
    lt, ce, tb = mods
    T0 = 100
    const = tiny_ns(ce, opt="nys_mfro", B=4, m=1, lr=0.05, seed=0, beta1=0.9, schedule="constant", N=4 * T0, T_ref=25)
    t0, extra = 50, 30
    drain = tiny_ns(ce, opt="nys_mfro", B=4, m=1, lr=0.05, seed=0, beta1=0.9, schedule="drain", N=4 * (t0 + extra),
                    T_ref=25, drain_t0=t0, drain_div=10)
    lrs = tb.lr_schedule(drain, t0 + extra)
    assert lrs[t0 - 1] == 0.05 and lrs[t0] == pytest.approx(0.005) and len(lrs) == t0 + extra
    ra = tb.run_batch([const], "cpu", [i / 10 for i in range(1, 11)])
    rb = tb.run_batch([drain], "cpu", [i / 10 for i in range(1, 11)])
    ka = {t: k for t, k, _ in ra[0]["curve"]}
    kb = {t: k for t, k, _ in rb[0]["curve"]}
    assert t0 in kb and kb[t0] == ka[t0]
    assert rb[0]["knobs"]["drain_t0"] == t0 and rb[0]["final"] is not None


def test_quad_loss_path(mods):
    """Sweep K quadratic: quad_eval equals the Monte-Carlo noise-free loss, and a quad cell inside a batch (with a CE
    companion) matches a hand-written single-cell loop with the same draw order (z, eps1, eps2)."""
    lt, ce, tb = mods
    from lora_playground.train import build_optimizer_from_args, make_parser
    torch.manual_seed(0)
    rec_fracs = [i / 10 for i in range(1, 11)]
    target = tiny_ns(ce, opt="nys_mfro", B=4, m=1, lr=0.05, seed=0, beta1=0.9, loss_kind="quad", quad_sigma=0.3)
    pb = ce.make_problem(target, "cpu")
    pb["Dq1"], pb["Dq2"] = pb["T1"] - pb["W1"], pb["T2"] - pb["W2"]
    net = ce.Net(target.d_in, target.d_h, target.V, target.r, target.seed)
    with torch.no_grad():                              # Monte-Carlo check of quad_eval at a random adapter
        for mm in (net.m1, net.m2):
            mm.lora_B["default"].weight.normal_()
        c0 = tb.cell_namespace(target)
        c0.net, c0.pb = net, pb
        z = torch.randn(200000, target.d_in)
        x = (z * pb["sq"][None, :]) @ pb["Vx"].T
        E1 = net.m1.dW() - pb["Dq1"]
        E2 = net.m2.dW() - pb["Dq2"]
        mc = 0.5 * (x @ E1.T).pow(2).sum(1).mean() + 0.5 * ((x @ pb["W1"].T) @ E2.T).pow(2).sum(1).mean()
        assert tb.quad_eval(c0) == pytest.approx(float(mc), rel=2e-2)
    net = ce.Net(target.d_in, target.d_h, target.V, target.r, target.seed)
    T = target.N // target.B
    args = make_parser().parse_args(tb.cell_argv(target, target.lr, T))
    optim, _ = build_optimizer_from_args(args, net, args.optimizer, None, None)
    lrs = tb.lr_schedule(target, T)
    g = torch.Generator().manual_seed(1_000_000 + target.seed)
    rec = {int(round(T * f)) for f in rec_fracs}
    c0 = tb.cell_namespace(target)
    c0.net, c0.pb = net, pb
    ref = [(0, tb.quad_eval(c0))]
    for t in range(T):
        z = torch.randn(target.B, target.d_in, generator=g)
        x = (z * pb["sq"][None, :]) @ pb["Vx"].T
        e1 = torch.randn(target.B, target.d_h, generator=g)
        e2 = torch.randn(target.B, target.V, generator=g)
        y1 = x @ pb["Dq1"].T + 0.3 * e1
        h0 = x @ pb["W1"].T
        y2 = h0 @ pb["Dq2"].T + 0.3 * e2
        loss = 0.5 * (x @ net.m1.dW().T - y1).pow(2).sum(1).mean() + 0.5 * (h0 @ net.m2.dW().T - y2).pow(2).sum(1).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.param_groups[0]["lr"] = lrs[t]
        optim.step()
        if t + 1 in rec:
            ref.append((t + 1, tb.quad_eval(c0)))
    comp = [dict(opt="nys_mfro", lr=0.03, seed=1, loss_kind="quad", quad_sigma=0.3), dict(opt="nys_mfro", lr=0.05, seed=0)]
    ra = tb.run_batch([target] + [tiny_ns(ce, B=4, m=1, beta1=0.9, **d) for d in comp], "cpu", rec_fracs)
    assert max(abs(k1 - k2) for (_, k1), (_, k2, _) in zip(ref, ra[0]["curve"])) < 1e-4 * max(1.0, ref[0][1])
    assert ra[0]["knobs"]["loss_kind"] == "quad" and ra[0]["final"] < ref[0][1]


def test_nys_mspec_matches_single_cell(mods):
    lt, ce, tb = mods
    rec_fracs = [i / 10 for i in range(1, 11)]
    target = tiny_ns(ce, opt="nys_mspec", B=4, m=1, lr=0.03, seed=0, beta1=0.9)
    ref = reference(lt, ce, tb, target, rec_fracs)
    comp = [dict(opt="nys_mspec", lr=0.1, seed=1), dict(opt="nys_mfro", lr=0.03, seed=0)]
    ra = tb.run_batch([target] + [tiny_ns(ce, B=4, m=1, beta1=0.9, **d) for d in comp], "cpu", rec_fracs)
    assert max(abs(k1 - k2) for (_, k1), (_, k2, _) in zip(ref, ra[0]["curve"])) < 1e-4
    assert ra[2]["curve"] != ra[0]["curve"]                           # the A/B split changes the trajectory
    assert ra[0]["mfro_steps"] == 2 * (target.N // target.B)


def test_gn_probe_leaves_training_unchanged_and_matches_autograd(mods):
    """gn_diag: same curve as without it; one window per eval step; at T = 1 the logged value is the Frobenius norm
    of the minibatch-loss gradient w.r.t. the merged weight W_k + scale B_k A_k (= the base-weight gradient)."""
    lt, ce, tb = mods
    rec_fracs = [i / 10 for i in range(1, 11)]
    plain = tiny_ns(ce, opt="nys_mspec", B=4, m=1, lr=0.05, seed=0, beta1=0.9)
    probed = tiny_ns(ce, opt="nys_mspec", B=4, m=1, lr=0.05, seed=0, beta1=0.9, gn_diag=True)
    other = tiny_ns(ce, opt="nys_mspec", B=4, m=1, lr=0.03, seed=1, beta1=0.9)
    ra = tb.run_batch([plain], "cpu", rec_fracs)
    rb = tb.run_batch([probed, other], "cpu", rec_fracs)
    assert ra[0]["curve"] == rb[0]["curve"] and "probes" not in rb[1]
    gp = [p_ for p_ in rb[0]["probes"] if p_["kind"] == "gn"]
    assert len(gp) == 1 and len(gp[0]["windows"]) == len(rec_fracs) and gp[0]["T"] == plain.N // plain.B
    assert all(w["gn_m1"] > 0 and w["gn_m2"] > 0 for w in gp[0]["windows"])
    one = tiny_ns(ce, opt="nys_mspec", B=4, m=1, lr=0.05, seed=0, beta1=0.9, gn_diag=True, N=4)
    r1 = tb.run_batch([one], "cpu", [1.0])[0]
    w = [p_ for p_ in r1["probes"] if p_["kind"] == "gn"][0]["windows"][0]
    pb = dict(ce.make_problem(one, "cpu"))
    pb["W1"] = pb["W1"].clone().requires_grad_(True)
    pb["W2"] = pb["W2"].clone().requires_grad_(True)
    net = ce.Net(one.d_in, one.d_h, one.V, one.r, one.seed)
    g = torch.Generator().manual_seed(1_000_000 + one.seed)
    x, p = ce.sample(pb, one, 4, g, "cpu")
    y = torch.multinomial(p, 1, generator=g).squeeze(1)
    nn.functional.cross_entropy(net.logits(x, pb), y).backward()
    assert w["gn_m1"] == pytest.approx(float(pb["W1"].grad.norm()), rel=1e-5)
    assert w["gn_m2"] == pytest.approx(float(pb["W2"].grad.norm()), rel=1e-5)
