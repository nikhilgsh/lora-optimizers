"""Equivalence gate for lora_playground.branch_driver.

Branches run in ONE driver process must reproduce separate
`train_lora.py --resume_from <trunk> --resume_override_lr` processes of the same
branch: per-step train loss and every eval loss, for adamw and dimuon-lora,
including the second branch of the process (so no optimizer/RNG/data/model
state leaks from one branch into the next). Tiny random-init Llama on CPU.
"""
import json
import os
import subprocess
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TINY = ["--model_name", "meta-llama/Llama-3.2-1B", "--random_init_base", "--random_init_overrides",
        "num_hidden_layers=2,hidden_size=64,intermediate_size=128,num_attention_heads=4,"
        "num_key_value_heads=2,head_dim=16",
        "--eval_file", os.path.join(ROOT, "tests/fixtures/tiny_code_eval.jsonl"),
        "--device", "cpu", "--allow_multi_epoch", "--batch_size", "2", "--max_seq_length", "64",
        "--lora_r", "4", "--lora_alpha", "4", "--seed", "0", "--train_loss_every", "1",
        "--no-log_basic_diagnostics"]
TRUNK_STEPS = 3
# (name, k, lr multiplier of the trunk lr, branch steps); eval_every 2 puts an eval mid-branch too
BRANCHES = [("b_k2", 2, 1.5, 3), ("b_k1", 1, 0.5, 3)]
TRUNK_LR = {"adamw": 1e-3, "dimuon-lora": 2e-3}


def _train_file(tmp_path):
    """48 distinct examples (the fixture's 5 packs into 2 slots, where every sampler order gives the same
    batches and a wrong post-resume reseed would go unnoticed)."""
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "tests/fixtures/tiny_code_train.jsonl")) if l.strip()]
    p = tmp_path / "train.jsonl"
    p.write_text("".join(json.dumps({"prompt": f"{r['prompt']} Variant {i}.",
                                     "completion": f"# variant {i}\n{r['completion']}"}) + "\n"
                         for i in range(48) for r in [rows[i % len(rows)]]))
    return ["--train_file", str(p)]


def _env():
    return dict(os.environ, CUDA_VISIBLE_DEVICES="", WANDB_MODE="offline", HF_HUB_OFFLINE="1",
                PYTHONUNBUFFERED="1")


def _run(cmd, cwd):
    r = subprocess.run(cmd, cwd=str(cwd), env=_env(), capture_output=True, text=True, timeout=900)
    if r.returncode != 0 and ("OSError" in r.stderr or "LocalEntryNotFoundError" in r.stderr):
        pytest.skip("Llama-3.2-1B tokenizer/config not in the local HF cache")
    assert r.returncode == 0, r.stderr[-4000:]
    return r


def _events(text):
    return [json.loads(l) for l in text.splitlines() if l.startswith("{")]


def _curves(ev):
    train = [(e["step"], e["train_loss"]) for e in ev if e.get("event") == "train_step"]
    evals = [(e["step"], e["eval_loss"]) for e in ev if e.get("event") == "eval"]
    return train, evals


def _close(a, b):
    assert [s for s, _ in a] == [s for s, _ in b] and a
    for (s, x), (_, y) in zip(a, b):
        assert abs(x - y) <= 1e-5 * max(1.0, abs(y)), (s, x, y)


@pytest.mark.parametrize("optimizer", ["adamw", "dimuon-lora"])
def test_driver_branches_match_separate_resume_processes(tmp_path, optimizer):
    lr0 = TRUNK_LR[optimizer]
    common = [sys.executable]
    tiny = TINY + _train_file(tmp_path)
    trunk_dir = tmp_path / "trunk"
    r = _run(common + [os.path.join(ROOT, "train_lora.py")] + tiny + [
        "--optimizer", optimizer, "--lr", str(lr0), "--grad_accum_steps", "1", "--max_steps", str(TRUNK_STEPS),
        "--eval_every", str(TRUNK_STEPS), "--checkpoint_dir", str(trunk_dir), "--checkpoint_every",
        str(TRUNK_STEPS), "--checkpoint_keep_last", "0", "--keep_checkpoints"], tmp_path)
    ckpt = trunk_dir / f"ckpt_step{TRUNK_STEPS}"
    assert ckpt.is_dir()
    cfg = next(e for e in _events(r.stdout) if e.get("event") == "config")
    assert cfg["train_samples"] >= 16          # enough packed slots for the sampler order to matter

    ref = {}
    for name, k, mult, steps in BRANCHES:
        r = _run(common + [os.path.join(ROOT, "train_lora.py")] + tiny + [
            "--optimizer", optimizer, "--lr", repr(lr0 * mult), "--grad_accum_steps", str(k),
            "--max_steps", str(TRUNK_STEPS + steps), "--eval_every", "2", "--resume_from", str(ckpt),
            "--resume_override_lr"], tmp_path)
        ref[name] = _curves(_events(r.stdout))

    tasks = tmp_path / "tasks.txt"
    tasks.write_text("".join(json.dumps({"name": n, "k": k, "lr": lr0 * m, "steps": s}) + "\n"
                             for n, k, m, s in BRANCHES))
    out = tmp_path / "drv"
    _run(common + ["-m", "lora_playground.branch_driver"] + tiny + [
        "--optimizer", optimizer, "--lr", str(lr0), "--grad_accum_steps", "1", "--eval_every", "2",
        "--resume_override_lr", "--trunk", str(ckpt), "--tasks", str(tasks), "--out_dir", str(out)], ROOT)

    results = [json.loads(l) for l in (out / "branch_results.jsonl").read_text().splitlines()]
    assert [r["name"] for r in results] == [b[0] for b in BRANCHES]
    assert [r["branch_index_in_process"] for r in results] == [0, 1]
    assert {r["pid"] for r in results} == {results[0]["pid"]}          # one process ran both
    for (name, k, mult, steps), res in zip(BRANCHES, results):
        ev = _events((out / f"{name}.log").read_text())
        train, evals = _curves(ev)
        _close(train, ref[name][0])
        _close(evals, ref[name][1])
        assert res["final_eval_loss"] == evals[-1][1]
        assert res["grad_accum_steps"] == k and res["max_steps"] == TRUNK_STEPS + steps
        over = [e for e in ev if e.get("event") == "resume_lr_override"]
        assert over and over[0]["lr"] == pytest.approx(lr0 * mult)
        assert (out / "claims" / name / "done").exists()

    # a second driver over the same out_dir finds every branch done and does nothing
    r = _run(common + ["-m", "lora_playground.branch_driver"] + tiny + [
        "--optimizer", optimizer, "--lr", str(lr0), "--grad_accum_steps", "1", "--eval_every", "2",
        "--resume_override_lr", "--trunk", str(ckpt), "--tasks", str(tasks), "--out_dir", str(out)], ROOT)
    assert len((out / "branch_results.jsonl").read_text().splitlines()) == len(BRANCHES)
    assert "branch_driver_setup" not in r.stderr


def test_checkpoint_mismatches_flags_a_changed_state_tensor():
    from copy import deepcopy

    from lora_playground.checkpoint import checkpoint_mismatches, tensor_fingerprint
    lin = torch.nn.Linear(3, 2)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2)
    lin(torch.randn(4, 3)).sum().backward()
    opt.step()
    ck = {"payload": {"pytorch_state": deepcopy(opt.state_dict())}, "adapter": None}
    assert checkpoint_mismatches(ck, bare_model=None, optimizer=opt) == []
    fp = tensor_fingerprint(ck["payload"])
    with torch.no_grad():
        opt.state[lin.weight]["exp_avg"][0, 0] += 1.0
    assert checkpoint_mismatches(ck, bare_model=None, optimizer=opt) == ["optimizer.state[0].exp_avg"]
    assert tensor_fingerprint(ck["payload"]) == fp


def test_parse_tasks_cbs_format(tmp_path):
    from lora_playground.branch_driver import make_driver_parser, parse_tasks
    t = tmp_path / "t.txt"
    t.write_text("1 1\n2 0.5\n# comment\n8 2\n")
    args = make_driver_parser().parse_args(["--trunk", "x", "--tasks", str(t), "--out_dir", "o", "--lora_r", "256",
                                            "--base_lr", "1e-4", "--cbs_steps", "400"])
    tasks = parse_tasks(t, args)
    assert [x["name"] for x in tasks] == ["br_r256_lr1e-4_k1_m1", "br_r256_lr1e-4_k2_m0.5", "br_r256_lr1e-4_k8_m2"]
    assert [x["steps"] for x in tasks] == [400, 200, 50]
    # the cbs2 worker's lr: python -c "print($BASE_LR*$k**0.5*$mult)"
    assert [x["lr"] for x in tasks] == [float(repr(1e-4 * 1 ** 0.5 * 1)), float(repr(1e-4 * 2 ** 0.5 * 0.5)),
                                        float(repr(1e-4 * 8 ** 0.5 * 2))]
