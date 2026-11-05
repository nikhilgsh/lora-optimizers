"""Singular-value spectrum of the expected full-weight gradient G_l = E[dL/dW_l] for every
LoRA-target linear layer of the base model, on held-out openmath docs.

Tests the one-step PoLoRA prediction S*_r ~ (sum_{i<=r} d_i)/sqrt(r): a rank-invariant optimal
merged step needs sum_{i<=r} sigma_i(G) to grow like sqrt(r), i.e. R = sum_{i<=256}/sum_{i<=16} ~ 4.
Gradient noise flattens the spectrum, so the average is also reported from the first quarter of
the batches; convergence of R between N/4 and N batches bounds that bias.

Usage: python scripts/diag/grad_spectrum.py --n_batches 256 --out results/grad_spectrum/base.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_playground.data import PadToMaxCollator

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--n_batches", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    model.train()
    params = {}
    for name, p in model.named_parameters():
        keep = name.endswith(".weight") and any(f".{t}." in name for t in TARGETS)
        p.requires_grad_(keep)
        if keep:
            params[name] = p
    acc = {n: torch.zeros(p.shape, dtype=torch.float32, device=dev) for n, p in params.items()}
    acc_q = None

    ds = load_from_disk(os.path.join(args.data_dir, "eval"))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    collate_fn=PadToMaxCollator(seq_length=2048, pad_token_id=tok.pad_token_id or tok.eos_token_id))
    t0 = time.time(); n = 0; ntok = 0
    for batch in dl:
        if n >= args.n_batches:
            break
        batch = {k: v.to(dev) for k, v in batch.items()}
        toks = int((batch["labels"][:, 1:] != -100).sum())
        loss = model(**batch).loss * toks          # token-weighted sum, normalized at the end
        loss.backward()
        with torch.no_grad():
            for nm, p in params.items():
                acc[nm] += p.grad.float(); p.grad = None
        n += 1; ntok += toks
        if n == args.n_batches // 4:
            acc_q = {nm: a / ntok for nm, a in acc.items()}; ntok_q = ntok
    print(f"{n} batches, {ntok} tokens, {time.time() - t0:.0f}s", flush=True)

    out = {"n_batches": n, "tokens": ntok, "tokens_quarter": ntok_q, "layers": {}}
    for nm in params:
        res = {}
        for tag, G in (("full", acc[nm] / ntok), ("quarter", acc_q[nm])):
            s = torch.linalg.svdvals(G).cpu().numpy()
            c = np.cumsum(s)
            res[tag] = {"sv_top512": s[:512].tolist(), "fro": float(np.sqrt((s ** 2).sum())),
                        "R_256_16": float(c[255] / c[15]), "R_64_16": float(c[63] / c[15])}
        out["layers"][nm] = res
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"))
    R = np.array([v["full"]["R_256_16"] for v in out["layers"].values()])
    Rq = np.array([v["quarter"]["R_256_16"] for v in out["layers"].values()])
    print(f"R = sum_{{i<=256}} sigma / sum_{{i<=16}} sigma over {len(R)} matrices: median {np.median(R):.2f} "
          f"(10-90%: {np.percentile(R, 10):.2f}-{np.percentile(R, 90):.2f}); quarter-data median {np.median(Rq):.2f}")
    for t in TARGETS:
        v = [x["full"]["R_256_16"] for k, x in out["layers"].items() if f".{t}." in k]
        print(f"  {t:10s} median R {np.median(v):.2f}")
    print("GRAD_SPECTRUM_DONE")


if __name__ == "__main__":
    main()
