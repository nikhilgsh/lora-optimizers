"""--checkpoint_keep_fracs retention and the --persist_probe_modules step-Gram probe (CPU)."""
import json
import os
import subprocess
import sys

import pytest
import torch

from lora_playground.checkpoint import prune_checkpoints, retain_only_checkpoints
from lora_playground.persist_probe import PROBE_FILE, StepGramProbe, keep_frac_steps
from lora_playground.train import hold_power_lambda

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_keep_frac_steps():
    assert keep_frac_steps("", 1125) == []
    assert keep_frac_steps("0.1,0.25,0.5,0.75,1.0", 40) == [4, 10, 20, 30, 40]
    assert keep_frac_steps("0.1,0.25,0.5,0.75,1.0", 1125) == [112, 281, 562, 844, 1125]
    with pytest.raises(ValueError):
        keep_frac_steps("0", 10)


def test_hold_power_p1_is_linear_to_zero_after_the_hold():
    T, H = 1125, 0.5 * 1125
    for s in range(T + 1):
        lam = hold_power_lambda(s, max_steps=T, hold_frac=0.5, decay_power=1)
        want = 1.0 if s < H else (T - s) / (T - H)
        assert lam == pytest.approx(want, abs=1e-12), s


def _pairs(seed=0):
    g = torch.Generator().manual_seed(seed)
    mk = lambda *s: torch.nn.Parameter(torch.randn(*s, generator=g))
    # (A: (r, d_in), B: (d_out, r), name) as collect_lora_pairs_named returns
    return [(mk(3, 7), mk(5, 3), "base.model.layers.1.self_attn.q_proj[default]"),
            (mk(3, 7), mk(5, 3), "base.model.layers.11.self_attn.q_proj[default]"),
            (mk(3, 5), mk(7, 3), "base.model.layers.1.self_attn.o_proj[default]")]


def test_pattern_matches_on_dotted_boundary():
    p = StepGramProbe(_pairs(), ["layers.1.self_attn.q_proj", "layers.1.self_attn.o_proj"])
    assert [n for n, _, _ in p.pairs] == ["base.model.layers.1.self_attn.q_proj[default]",
                                          "base.model.layers.1.self_attn.o_proj[default]"]
    with pytest.raises(ValueError):
        StepGramProbe(_pairs(), ["self_attn.q_proj"])  # 2 hits


def test_window_gram_equals_sum_of_per_step_outer_products(tmp_path):
    pairs = _pairs()
    p = StepGramProbe(pairs, ["layers.1.self_attn.q_proj", "layers.1.self_attn.o_proj"])
    g = torch.Generator().manual_seed(1)
    want_A = {n: torch.zeros(A.shape[1], A.shape[1], dtype=torch.float64) for A, _, n in pairs}
    want_B = {n: torch.zeros(B.shape[0], B.shape[0], dtype=torch.float64) for _, B, n in pairs}
    for _ in range(6):
        p.pre()
        with torch.no_grad():
            for A, B, n in pairs:
                dA, dB = torch.randn(A.shape, generator=g), torch.randn(B.shape, generator=g)
                A.add_(dA)
                B.add_(dB)
                want_A[n] += dA.double().T @ dA.double()
                want_B[n] += dB.double() @ dB.double().T
        p.post()
    assert p.n == 6
    for n, _, _ in p.pairs:
        torch.testing.assert_close(p.G_A[n].double(), want_A[n], rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(p.G_B[n].double(), want_B[n], rtol=1e-5, atol=1e-4)
    # an open window continues across a save/restore; a closed one restarts
    p.save(tmp_path, 6, closed=False)
    q = StepGramProbe(pairs, ["layers.1.self_attn.q_proj", "layers.1.self_attn.o_proj"])
    assert q.restore(tmp_path, 6) == "continued" and q.n == 6
    assert all(torch.equal(q.G_A[n], p.G_A[n]) for n in q.G_A)
    p.save(tmp_path, 6, closed=True)
    assert q.restore(tmp_path, 6) == "closed" and q.n == 0 and q.window_start == 6


def _mk_ckpts(root, steps):
    for s in steps:
        d = root / f"ckpt_step{s}"
        d.mkdir(parents=True)
        (d / "meta.json").write_text("{}")


def _on_disk(root):
    return sorted(int(d.name[len("ckpt_step"):]) for d in root.iterdir() if d.name.startswith("ckpt_step"))


def test_prune_protects_kept_steps_and_retain_only(tmp_path):
    _mk_ckpts(tmp_path, [2, 3, 4, 6, 8, 9])
    prune_checkpoints(tmp_path, keep_last=1, protect={2, 4, 8})
    assert _on_disk(tmp_path) == [2, 4, 8, 9]
    assert retain_only_checkpoints(tmp_path, {2, 4, 8}) == [2, 4, 8]
    assert _on_disk(tmp_path) == [2, 4, 8]


def _run_tiny(out, extra):
    out.mkdir()
    cmd = [sys.executable, os.path.join(ROOT, "train_lora.py"), "--model_name", "meta-llama/Llama-3.2-1B",
           "--random_init_base", "--random_init_overrides",
           "num_hidden_layers=2,hidden_size=64,intermediate_size=128,num_attention_heads=4,"
           "num_key_value_heads=2,head_dim=16",
           "--train_file", os.path.join(ROOT, "tests/fixtures/tiny_code_train.jsonl"),
           "--eval_file", os.path.join(ROOT, "tests/fixtures/tiny_code_eval.jsonl"),
           "--device", "cpu", "--max_steps", "8", "--allow_multi_epoch", "--eval_every", "4",
           "--batch_size", "1", "--grad_accum_steps", "1", "--max_seq_length", "64", "--lora_r", "4",
           "--lora_alpha", "4", "--optimizer", "kl-diag-polar-lora", "--lr", "5.5e-2", "--beta1", "0.9",
           "--curvature_beta", "0.99", "--precond_delta", "1e-4", "--polar_method", "polar_express",
           "--muon_ns_steps", "8", "--cw_picard_iters", "1", "--cw_nesterov", "--cw_metric_init", "1e-12",
           "--precond_method", "gram_ns", "--higham_iters", "8",
           "--lr_scheduler_type", "hold_power", "--hold_frac", "0.5", "--decay_power", "1",
           "--save_adapter_steps", ",".join(str(s) for s in range(1, 9)),
           "--save_adapter_dir", str(out / "ad")] + extra
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", WANDB_MODE="offline", HF_HUB_OFFLINE="1")
    r = subprocess.run(cmd, cwd=str(out), env=env, capture_output=True, text=True, timeout=600)
    if r.returncode != 0 and ("OSError" in r.stderr or "LocalEntryNotFoundError" in r.stderr):
        pytest.skip("Llama-3.2-1B tokenizer/config not in the local HF cache")
    assert r.returncode == 0, r.stderr[-3000:]
    return [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]


def test_trainer_keeps_fraction_checkpoints_and_probe_is_exact_and_inert(tmp_path):
    from safetensors.torch import load_file
    ev0 = _run_tiny(tmp_path / "off", [])
    ck = tmp_path / "ck"
    mods = ["layers.0.self_attn.q_proj", "layers.1.self_attn.o_proj"]
    ev1 = _run_tiny(tmp_path / "on", ["--checkpoint_dir", str(ck), "--checkpoint_every", "3",
                                      "--checkpoint_keep_last", "1", "--checkpoint_keep_fracs", "0.25,0.5,1.0",
                                      "--persist_probe_modules", ",".join(mods)])
    # training unchanged (bit-identical adapters and eval losses)
    for s in range(1, 9):
        a0 = load_file(str(tmp_path / "off" / "ad" / f"adapter_step{s}.safetensors"))
        a1 = load_file(str(tmp_path / "on" / "ad" / f"adapter_step{s}.safetensors"))
        assert a0.keys() == a1.keys() and all(torch.equal(a0[k], a1[k]) for k in a0), s
    pick = lambda ev: [(e["step"], e["eval_loss"]) for e in ev if e.get("event") == "eval"]
    assert pick(ev0) == pick(ev1) and pick(ev0)
    # kept checkpoints survive pruning (cadence 3, keep_last 1) and the clean finish
    assert _on_disk(ck) == [2, 4, 8]
    assert [e for e in ev1 if e.get("event") == "checkpoints_cleaned"][0]["kept_steps"] == [2, 4, 8]
    # each window's Gram equals the sum of per-step outer products of the saved adapters
    ad = {s: load_file(str(tmp_path / "on" / "ad" / f"adapter_step{s}.safetensors")) for s in range(1, 9)}
    prev_end = 0
    for end in (2, 4, 8):
        st = torch.load(ck / f"ckpt_step{end}" / PROBE_FILE)
        assert (st["window_start"], st["window_end"], st["n_steps"], st["closed"]) == (prev_end, end, end - prev_end, True)
        for name in st["names"]:
            key = [k[:-2] for k in ad[1] if k.endswith(".A") and name.split("[")[0] in k]
            assert len(key) == 1, (name, key)
            gA = gB = 0
            for s in range(max(prev_end, 1) + 1, end + 1):
                dA = ad[s][key[0] + ".A"].double() - ad[s - 1][key[0] + ".A"].double()
                dB = ad[s][key[0] + ".B"].double() - ad[s - 1][key[0] + ".B"].double()
                gA, gB = gA + dA.T @ dA, gB + dB @ dB.T
            if prev_end == 0:
                # step 1's pre-step factors are the init, not a saved adapter: only check steps 2..end
                continue
            torch.testing.assert_close(st["G_A"][name].double(), gA, rtol=1e-4, atol=1e-7)
            torch.testing.assert_close(st["G_B"][name].double(), gB, rtol=1e-4, atol=1e-7)
        prev_end = end
