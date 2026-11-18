"""LLM side of the toy-vs-LLM alignment scorecard: gradient noise scale B_noise = tr Σ / ‖ḡ‖² of the LoRA factor
gradients of the selected layers at a checkpoint (or at the base model with the zero-B PEFT init, --ckpt base).

Loading as scripts/diag/conditioner_swap.py (Llama-3.2-1B, packed OpenMathInstruct, bf16 model, fp32 factors, rows
from the train split's tail at --data_offset (--split train), or the held-out eval split (--split eval, 1022 per-DOCUMENT rows
collated as train.py's eval loader, so B_noise is then per document, not per packed sequence; never trained on; use it for late checkpoints: a 9000-step B16 run has seen ~28% of the train rows). K draws g_j, each the
gradient of the token-mean CE of b = --b packed sequences (one forward/backward; b = the training micro-batch 4).
With S1 = Σ g_j, S2 = Σ ‖g_j‖² (fp64):
  ‖ḡ‖² ≈ (‖S1‖² − S2)/(K(K−1)),  tr Σ_b ≈ (S2 − ‖S1‖²/K)/(K−1),  tr Σ = b · tr Σ_b  (per-SEQUENCE Σ),
  B_noise = tr Σ / ‖ḡ‖², in sequences. Same estimator as scripts/toy/lora_teacher_ce_scorecard.py `bnoise`.
Jackknife over --groups groups of draws. Reported per layer, per factor side and pooled; mean draw loss included.

    python scripts/diag/bnoise_llm.py --ckpt <dir>|base --out results/alignment/bnoise_llm.jsonl --tag <name>
"""
import argparse
import json
import math
import os
import re
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

from lora_playground.data import PackingCollator, PadToMaxCollator
from lora_playground.training_kernel import build_peft_model
from lora_playground.utils import collect_lora_pairs_named

BASE_CMD = ("--model_name meta-llama/Llama-3.2-1B --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32 "
            "--max_seq_length 2048 --batch_size 4 --lora_r 256 --lora_alpha 256")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="4,11")
    ap.add_argument("--data_offset", type=int, default=5_000_000)
    ap.add_argument("--split", default="train", help="train (tail rows) | eval (never trained on; 1022 rows)")
    ap.add_argument("--K", type=int, default=256)
    ap.add_argument("--b", type=int, default=4)
    ap.add_argument("--groups", type=int, default=16)
    a = ap.parse_args()
    t0 = time.time()
    cmd = BASE_CMD if a.ckpt == "base" else json.load(open(os.path.join(a.ckpt, "meta.json")))["cfg_snapshot"]["command"]
    get = lambda k: re.search(rf"--{k} (\S+)", cmd).group(1)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    peft = build_peft_model(
        model_name=get("model_name"), training_mode="lora", target_modules="all-linear", lora_r=int(get("lora_r")),
        lora_alpha=int(get("lora_alpha")), lora_dropout=0.0, dtype=torch.bfloat16, attn_implementation="sdpa",
        use_liger=False, liger_flce=False, gradient_checkpointing=False, compile_mode=None, device=dev,
        world_size=1, local_rank=0)
    bare, model = peft.bare_model, peft.train_model
    if a.ckpt != "base":
        bare.load_adapter(os.path.join(a.ckpt, "adapter"), adapter_name="default", is_trainable=False)
        bare.set_adapter("default")
    for p in bare.parameters():
        p.requires_grad_(False)
    named = collect_lora_pairs_named(bare, "default")
    for _, _, nm in named:
        m = bare.get_submodule(nm.split("[")[0])
        m.lora_A["default"].float()
        m.lora_B["default"].float()
    named = collect_lora_pairs_named(bare, "default")
    layers = {int(x) for x in a.layers.split(",")}
    sel = [(A, B, nm) for A, B, nm in named if int(re.search(r"layers\.(\d+)\.", nm).group(1)) in layers]
    for A, B, _ in named:
        A.requires_grad_(True)
        B.requires_grad_(True)
    if a.ckpt == "base":
        assert all(float(B.abs().max()) == 0.0 for _, B, _ in sel), "base: expected B = 0"
    keys = [(int(re.search(r"layers\.(\d+)\.", nm).group(1)), side) for _, _, nm in sel for side in ("A", "B")]
    ukeys = sorted(set(keys))
    model.train()

    ds = load_from_disk(os.path.join(get("data_dir"), a.split))
    if a.split == "eval":   # per-document rows, collated as train.py's eval loader (one example = one document)
        from transformers import AutoTokenizer
        tokz = AutoTokenizer.from_pretrained(get("model_name"))
        pad = tokz.pad_token_id if tokz.pad_token_id is not None else tokz.eos_token_id
        coll = PadToMaxCollator(seq_length=int(get("max_seq_length")), pad_token_id=pad)
    else:
        coll = PackingCollator(seq_length=int(get("max_seq_length")), mask_dtype=torch.bfloat16)
    lo = min(a.data_offset, len(ds) - a.K * a.b)
    rows = ds.select(range(lo, lo + a.K * a.b))
    per = a.K // a.groups
    S1 = [{k: None for k in ukeys} for _ in range(a.groups)]
    S2 = [{k: 0.0 for k in ukeys} for _ in range(a.groups)]
    losses = []
    for j, mbt in enumerate(DataLoader(rows, batch_size=a.b, shuffle=False, num_workers=0, collate_fn=coll)):
        loss = model(**{k: v.to(dev) for k, v in mbt.items()}).loss
        loss.backward()
        losses.append(loss.item())
        gi = j // per
        acc = {k: [] for k in ukeys}
        for (A, B, _), (lk, _) in zip(sel, keys[::2]):
            acc[(lk, "A")].append(A.grad.double().reshape(-1))
            acc[(lk, "B")].append(B.grad.double().reshape(-1))
        for k in ukeys:
            v = torch.cat(acc[k])
            S1[gi][k] = v if S1[gi][k] is None else S1[gi][k] + v
            S2[gi][k] += float(v @ v)
        for A, B, _ in named:
            A.grad = B.grad = None
        if j in (0, 9):
            print(json.dumps(dict(event="first_draw", sec=round(time.time() - t0, 1), loss=losses[0])), flush=True)

    def est(idx, ks):
        k = len(idx) * per
        n1 = 0.0
        s2 = 0.0
        for kk in ks:
            s1 = sum(S1[i][kk] for i in idx)
            n1 += float(s1 @ s1)
            s2 += sum(S2[i][kk] for i in idx)
        return (n1 - s2) / (k * (k - 1)), a.b * (s2 - n1 / k) / (k - 1)

    out = dict(tag=a.tag, ckpt=a.ckpt, split=a.split, layers=sorted(layers), K=a.K, b=a.b, groups=a.groups, data_offset=lo,
               mean_draw_loss=sum(losses) / len(losses), command=cmd)
    parts = {"all": ukeys}
    parts.update({f"L{l}": [k for k in ukeys if k[0] == l] for l in sorted(layers)})
    parts.update({f"side{s}": [k for k in ukeys if k[1] == s] for s in ("A", "B")})
    res = {}
    for name, ks in parts.items():
        g2, trS = est(range(a.groups), ks)
        jk = []
        for i in range(a.groups):
            g, t = est([j for j in range(a.groups) if j != i], ks)
            jk.append(t / g if g != 0 else math.nan)
        m = sum(jk) / len(jk)
        se = math.sqrt((a.groups - 1) / a.groups * sum((v - m) ** 2 for v in jk))
        res[name] = dict(gbar2=g2, trSigma=trS, B_noise=trS / g2 if g2 != 0 else math.nan, B_noise_se=se)
    out["parts"] = res
    out["sec"] = round(time.time() - t0, 1)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(out) + "\n")
    print(json.dumps(dict(tag=a.tag, **{k: (round(v["B_noise"], 1), round(v["B_noise_se"], 1))
                                        for k, v in res.items()}, loss=out["mean_draw_loss"], sec=out["sec"])))


if __name__ == "__main__":
    main()
