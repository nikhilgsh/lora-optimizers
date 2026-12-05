"""CPU checks of scripts/diag/stability_regime.py on a tiny Llama with LoRA adapters:
the nlalib Hessian operator over the LoRA factors reproduces HF's packed, prompt-masked loss; Lanczos recovers the
top eigenvalue of the dense Hessian and of the Adam-preconditioned Hessian; the Adam denominator read from a
LoRAPlusAdamW state_dict matches the live optimizer's per-parameter state."""
import importlib.util
import math
import os

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("stability_regime", os.path.join(ROOT, "scripts/diag/stability_regime.py"))
sr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sr)

pytest.importorskip("peft")


def tiny_model():
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=48, hidden_size=16, intermediate_size=24, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=1, max_position_embeddings=64, attn_implementation="sdpa")
    base = LlamaForCausalLM(cfg).float()
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=2, target_modules="all-linear", lora_dropout=0.0))
    for n, p in model.named_parameters():
        if "lora_B" in n:
            p.data.normal_(0, 0.3)               # non-zero product so A and B are coupled
    return model


def rows(n, seq=24, seed=1):
    from lora_playground.data import pack_documents
    g = torch.Generator().manual_seed(seed)
    docs = []
    for _ in range(4*n):
        L = int(torch.randint(5, 12, (1,), generator=g))
        docs.append({"input_ids": torch.randint(1, 48, (L,), generator=g).tolist(), "prompt_len": 2})
    out = pack_documents(docs, seq, pad_token_id=0)
    assert len(out) >= n
    return out[:n]


def dense(op):
    d = op.d
    M = torch.stack([op.matvec_into_grad(e).clone() for e in torch.eye(d)])
    return 0.5*(M + M.T).double()


def test_loss_matches_hf_and_lanczos_matches_dense():
    sr.GPU_ROWS = 5                              # exercise the host-stored part of the Lanczos basis
    model = tiny_model()
    names = sr.lora_param_names(model)
    R = rows(6)
    ops = sr.build_ops(model, names, R[:3], R[3:], torch.device("cpu"), 2, torch.float32)
    # the operator's loss is the token mean over supervised targets, i.e. HF's packed loss on the same rows
    from lora_playground.data import PackingCollator
    b = PackingCollator(seq_length=24)(R[:3])
    with torch.no_grad():
        hf = model(**b).loss.item()
    assert abs(sr.mean_loss(ops["A"]) - hf) < 1e-5*max(1, abs(hf))

    HA = dense(ops["A"])
    sym = (HA - HA.T).abs().max()
    assert sym < 1e-8
    lam = torch.linalg.eigvalsh(HA)[-1].item()
    th, y, res, _ = sr.top_ritz(lambda q: ops["A"].matvec_into_grad(q).clone(), ops["A"].d, torch.device("cpu"),
                                min(ops["A"].d, 60), 0)
    assert abs(th[0] - lam) < 1e-4*abs(lam)

    # preconditioned: lambda_1(D^-1/2 H D^-1/2) = lambda_1(P^-1 H)
    D = torch.rand(ops["A"].d, generator=torch.Generator().manual_seed(3)) + 0.1
    s = D.rsqrt()
    lamP = np.max(np.linalg.eigvals(np.diag(1/D.double().numpy()) @ HA.numpy()).real)
    thP, _, _, _ = sr.top_ritz(lambda q: s*ops["A"].matvec_into_grad(s*q).clone(), ops["A"].d, torch.device("cpu"),
                               min(ops["A"].d, 60), 1)
    assert abs(thP[0] - lamP) < 1e-4*abs(lamP)

    # full measure() path: held-out read on S_B and the edge ratios
    res = sr.measure(model, names, ops, min(ops["A"].d, 60), 0, D)
    HB = dense(ops["B"])
    assert res["H"]["rq_B"] <= torch.linalg.eigvalsh(HB)[-1].item() + 1e-6
    e = sr.edges(res, 1e-3, 0.9)
    assert math.isclose(e["adam_threshold_eta"], 38.0)
    assert math.isclose(e["adam_ratio"], 1e-3*res["PH"]["lam_A"]/38.0)


def test_adam_denominator_matches_live_state():
    from lora_playground.optim import LoRAPlusAdamW
    model = tiny_model()
    names = sr.lora_param_names(model)
    opt = LoRAPlusAdamW(model, lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
    R = rows(2)
    from lora_playground.data import PackingCollator
    b = PackingCollator(seq_length=24)(R)
    for _ in range(3):
        opt.zero_grad()
        model(**b).loss.backward()
        opt.step()
    D, info = sr.adam_denominator(model, opt.state_dict(), names)
    pd = dict(model.named_parameters())
    ref = []
    for n in names:
        st = opt.state[pd[n]]
        t = int(st["step"])
        ref.append(((1 - 0.9**t)*(st["exp_avg_sq"].sqrt()/math.sqrt(1 - 0.999**t) + 1e-8)).reshape(-1))
    assert torch.allclose(D, torch.cat(ref))
    assert info["adam_step"] == [3]
    # D reproduces the AdamW update: theta_new - theta_old = -lr m / D
    before = {n: pd[n].detach().clone() for n in names}
    opt.zero_grad()
    model(**b).loss.backward()
    opt.step()
    D4, _ = sr.adam_denominator(model, opt.state_dict(), names)
    m = torch.cat([opt.state[pd[n]]["exp_avg"].reshape(-1) for n in names])
    step = torch.cat([(pd[n].detach() - before[n]).reshape(-1) for n in names])
    assert torch.allclose(step, -1e-3*m/D4, atol=1e-7, rtol=1e-4)   # fp32 rounding of theta (|theta| ~ 1)
