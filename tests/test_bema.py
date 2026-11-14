"""BEMA (lora_playground/bema.py): recursion vs Block & Zhang Alg. 1, and eval-only (training bit-identical)."""
import json
import math
import os
import subprocess
import sys

import pytest
import torch

from lora_playground.bema import BEMA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _traj(n=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(5, generator=g) for _ in range(n)]


def test_bema_alpha_zero_equals_plain_ema():
    p = torch.nn.Parameter(torch.zeros(5))
    vals = _traj()
    with torch.no_grad():
        p.copy_(vals[0])
    b = BEMA([p], kappa=0.5, eta=math.inf, rho=10.0, gamma=1.0)
    ema = vals[0].clone()
    for t, v in enumerate(vals[1:], start=1):
        with torch.no_grad():
            p.copy_(v)
        b.update(t)
        beta = (10.0 + t) ** -0.5
        ema = (1 - beta) * ema + beta * v
        assert b.last_alpha == 0.0
        assert torch.allclose(b.averaged()[id(p)], ema, atol=1e-6)


def test_bema_matches_algorithm_1_with_burnin_and_frequency():
    p = torch.nn.Parameter(torch.zeros(5))
    vals = _traj(12, seed=1)
    kappa, eta, gamma, rho, tau, phi = 0.5, 0.2, 1.0, 10.0, 2, 3
    with torch.no_grad():
        p.copy_(vals[0])
    b = BEMA([p], kappa=kappa, eta=eta, gamma=gamma, rho=rho, burnin=tau, every=phi)
    th0, ema, hat = vals[0].clone(), vals[0].clone(), vals[0].clone()
    for t, v in enumerate(vals[1:], start=1):
        with torch.no_grad():
            p.copy_(v)
        b.update(t)
        if t <= tau:
            th0, ema, hat = v.clone(), v.clone(), v.clone()
        elif (t - tau) % phi == 0:
            a, be = (rho + gamma * t) ** -eta, (rho + gamma * t) ** -kappa
            ema = (1 - be) * ema + be * v
            hat = a * (v - th0) + ema
        assert torch.allclose(b.averaged()[id(p)], hat, atol=1e-6), t


def test_bema_evaluate_restores_params_exactly():
    p = torch.nn.Parameter(torch.randn(4, dtype=torch.bfloat16))
    b = BEMA([p])
    with torch.no_grad():
        p.add_(1.0)
    b.update(1)
    before = p.detach().clone()
    seen = b.evaluate(lambda: p.detach().clone())
    assert torch.equal(p.detach(), before)
    assert not torch.equal(seen, before)


def _run_tiny(tmp, extra):
    out = tmp / ("run_" + str(len(list(tmp.iterdir()))))
    out.mkdir()
    cmd = [sys.executable, os.path.join(ROOT, "train_lora.py"), "--model_name", "meta-llama/Llama-3.2-1B",
           "--random_init_base", "--random_init_overrides",
           "num_hidden_layers=2,hidden_size=64,intermediate_size=128,num_attention_heads=4,"
           "num_key_value_heads=2,head_dim=16",
           "--train_file", os.path.join(ROOT, "tests/fixtures/tiny_code_train.jsonl"),
           "--eval_file", os.path.join(ROOT, "tests/fixtures/tiny_code_eval.jsonl"),
           "--device", "cpu", "--max_steps", "4", "--allow_multi_epoch", "--eval_every", "2",
           "--batch_size", "1", "--grad_accum_steps", "1", "--max_seq_length", "64", "--lora_r", "4",
           "--lora_alpha", "4", "--optimizer", "kl-diag-polar-lora", "--lr", "5.5e-2", "--beta1", "0.9",
           "--curvature_beta", "0.99", "--precond_delta", "1e-4", "--polar_method", "polar_express",
           "--muon_ns_steps", "8", "--cw_picard_iters", "1", "--cw_nesterov", "--cw_metric_init", "1e-12",
           "--precond_method", "gram_ns", "--higham_iters", "8", "--lr_scheduler_type", "linear",
           "--merged_step_every", "1", "--save_final_adapter", str(out / "final.safetensors")] + extra
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", WANDB_MODE="offline", HF_HUB_OFFLINE="1")
    r = subprocess.run(cmd, cwd=str(out), env=env, capture_output=True, text=True, timeout=600)
    if r.returncode != 0 and ("OSError" in r.stderr or "LocalEntryNotFoundError" in r.stderr):
        pytest.skip("Llama-3.2-1B tokenizer/config not in the local HF cache")
    assert r.returncode == 0, r.stderr[-3000:]
    ev = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
    from safetensors.torch import load_file
    return ev, load_file(str(out / "final.safetensors"))


def test_bema_flag_leaves_training_bit_identical(tmp_path):
    ev0, ad0 = _run_tiny(tmp_path, [])
    ev1, ad1 = _run_tiny(tmp_path, ["--bema", "--bema_every", "1", "--weight_ema_betas", "0.9",
                                    "--save_adapter_steps", "2,4", "--save_adapter_dir", str(tmp_path / "ad")])
    assert ad0.keys() == ad1.keys()
    for k in ad0:
        assert torch.equal(ad0[k], ad1[k]), k

    def pick(ev, name, keys):
        return [tuple(e.get(k) for k in keys) for e in ev if e.get("event") == name]
    assert pick(ev0, "eval", ("step", "eval_loss")) == pick(ev1, "eval", ("step", "eval_loss"))
    ms = ("step", "merged_tangent_over_lr")
    assert pick(ev0, "merged_step", ms) == pick(ev1, "merged_step", ms) and pick(ev0, "merged_step", ms)
    bema_ev = [e for e in ev1 if e.get("event") == "ema_eval" and e.get("averager") == "bema"]
    assert [e["step"] for e in bema_ev] == [2, 4] and all(math.isfinite(e["eval_loss_ema"]) for e in bema_ev)
    assert sorted(os.listdir(tmp_path / "ad")) == ["adapter_step2.safetensors", "adapter_step4.safetensors"]
    from safetensors.torch import load_file
    last = load_file(str(tmp_path / "ad" / "adapter_step4.safetensors"))
    assert all(torch.equal(last[k], ad1[k]) for k in ad1)
