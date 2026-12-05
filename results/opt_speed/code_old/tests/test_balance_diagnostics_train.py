"""--balance_diagnostics_every through the production entry point (train_lora.py) on a random-init 2-layer Llama on CPU:
for each optimizer family the `balance` event is logged at the requested steps with the expected conditioner source,
the conditioners reproduce the applied direction (recon_cos), and the flag leaves training bit-identical."""
import json
import os
import subprocess
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CW = ["--beta1", "0.9", "--curvature_beta", "0.99", "--precond_delta", "1e-4", "--polar_method", "polar_express",
       "--muon_ns_steps", "8", "--cw_picard_iters", "1", "--cw_nesterov", "--cw_metric_init", "1e-12",
       "--precond_method", "gram_ns", "--higham_iters", "8"]
FAMILIES = {
    "dimuon": (["--optimizer", "dimuon-lora", "--lr", "1e-2"], "dimuon"),
    "dimuon_split_mfro": (["--optimizer", "dimuon-split-lora", "--lr", "1e-2", "--cw_merged_fro"], "dimuon"),
    "polora": (["--optimizer", "kl-diag-polar-lora", "--lr", "5.5e-2"] + _CW, "cw"),
    "nys": (["--optimizer", "kl-lowrank-polar-lora", "--lr", "5.5e-2"] + _CW +
            ["--lowrank_rank", "4", "--lowrank_oversample", "4", "--lowrank_refresh_every", "2",
             "--no-lowrank_live_spectrum", "--lowrank_innovation", "off"], "cw"),
    "adamw": (["--optimizer", "adamw", "--lr", "1e-3"], "none"),
}


def _run(tmp, extra):
    out = tmp / ("run_" + str(len(list(tmp.iterdir()))))
    out.mkdir()
    cmd = [sys.executable, os.path.join(ROOT, "train_lora.py"), "--model_name", "meta-llama/Llama-3.2-1B",
           "--random_init_base", "--random_init_overrides",
           "num_hidden_layers=2,hidden_size=64,intermediate_size=128,num_attention_heads=4,"
           "num_key_value_heads=2,head_dim=16",
           "--train_file", os.path.join(ROOT, "tests/fixtures/tiny_code_train.jsonl"),
           "--eval_file", os.path.join(ROOT, "tests/fixtures/tiny_code_eval.jsonl"),
           "--device", "cpu", "--max_steps", "4", "--allow_multi_epoch", "--eval_every", "4",
           "--batch_size", "1", "--grad_accum_steps", "1", "--max_seq_length", "64", "--lora_r", "4",
           "--lora_alpha", "4", "--lr_scheduler_type", "linear", "--merged_step_every", "0",
           "--save_final_adapter", str(out / "final.safetensors")] + extra
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", WANDB_MODE="offline", HF_HUB_OFFLINE="1")
    r = subprocess.run(cmd, cwd=str(out), env=env, capture_output=True, text=True, timeout=600)
    if r.returncode != 0 and ("OSError" in r.stderr or "LocalEntryNotFoundError" in r.stderr):
        pytest.skip("Llama-3.2-1B tokenizer/config not in the local HF cache")
    assert r.returncode == 0, r.stderr[-3000:]
    ev = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
    from safetensors.torch import load_file
    return ev, load_file(str(out / "final.safetensors"))


@pytest.mark.parametrize("fam", list(FAMILIES))
def test_balance_event_per_family(tmp_path, fam):
    argv, source = FAMILIES[fam]
    ev, ad = _run(tmp_path, argv + ["--balance_diagnostics_every", "2"])
    bal = [e for e in ev if e.get("event") == "balance"]
    assert [e["step"] for e in bal] == [2, 4]
    for e in bal:
        assert e["family"] == source
        assert e["n_pairs"] > 0
        allq = e["all"]
        assert allq["rel_delta1"][1] is not None and allq["merged_step"][1] > 0
        if source == "none":
            assert e["n_pairs_with_conditioners"] == 0 and "recon_cos_A" not in allq
        else:
            assert e["n_pairs_with_conditioners"] == e["n_pairs"]
            # 10th percentile over pairs: the captured / recomputed conditioners reproduce the applied direction
            assert allq["recon_cos_A"][0] > 0.95 and allq["recon_cos_B"][0] > 0.95, (allq["recon_cos_A"],
                                                                                    allq["recon_cos_B"])
        assert e["by_type"] and e["named"]
    if fam in ("dimuon", "polora"):
        _, ad0 = _run(tmp_path, argv)
        assert ad0.keys() == ad.keys()
        for k in ad:
            assert torch.equal(ad0[k], ad[k]), k
