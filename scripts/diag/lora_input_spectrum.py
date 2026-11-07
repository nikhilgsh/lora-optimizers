"""Input-covariance spectrum of every LoRA-target layer and the alignment of the trained A factor with it.

Real-model counterpart of the toy result (scripts/toy/shared_sstar_cenorm2.py, results/toy/c2s_sgd_none_spec*.json):
there the loss-optimal rate obeys eta* x lambda_max(A Sigma_x A^T) = const across ranks, with lambda_max a spike
lambda_1 ||A q_1||^2 on Sigma_x's top direction q_1. Here, per LoRA layer of a trained adapter:
    Sigma_x = E[x x^T] over non-pad tokens of held-out openmath docs (x = the layer's input),
    lambda_1..lambda_k of Sigma_x, trace, effective rank tr^2 / sum lambda^2,
    A Sigma_x A^T eigenvalues (r x r), ||A q_1||^2 against the random-overlap value ||A||_F^2 / d_in,
    the same for a PEFT-init random A (kaiming-uniform, bound 1/sqrt(d_in)) as the control.
The real test is across adapters: the ratio of median lambda_max(A Sigma_x A^T) between r256 and r16 against
eta*_16 / eta*_256 (toy law) or 16 (pure random overlap).
Usage: python scripts/diag/lora_input_spectrum.py --adapter <peft dir> --out results/lora_input_spectrum/<tag>.json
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


def top_eigs(S, k):
    """Eigenvalues (descending) and top eigenvector of a symmetric PSD matrix; CPU float64 fallback on failure."""
    try:
        w, V = torch.linalg.eigh(S)
    except Exception:  # CUDA eigh non-convergence (seen at r256 in train.py's merged_spectrum)
        w, V = torch.linalg.eigh(S.double().cpu())
        w, V = w.to(S.device), V.to(S.device, S.dtype)
    w = w.flip(0); V = V.flip(1)
    return w[:k], V[:, 0], w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--n_batches", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter).to(dev)
    model.eval()

    layers = {n: m for n, m in model.named_modules() if hasattr(m, "lora_A") and any(n.endswith(f".{t}") for t in TARGETS)}
    assert len(layers) == 112, f"expected 112 LoRA layers for Llama-3.2-1B all-linear, found {len(layers)}"
    acc = {n: torch.zeros(m.base_layer.in_features, m.base_layer.in_features, dtype=torch.float32, device=dev) for n, m in layers.items()}
    state = {"mask": None, "ntok": 0}

    def make_hook(name):
        def hook(mod, inputs):
            x = inputs[0]
            m = state["mask"]
            x = x[m] if m is not None else x.reshape(-1, x.shape[-1])
            x = x.float()
            acc[name].addmm_(x.T, x)
        return hook

    handles = [m.register_forward_pre_hook(make_hook(n)) for n, m in layers.items()]
    ds = load_from_disk(os.path.join(args.data_dir, "eval"))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    collate_fn=PadToMaxCollator(seq_length=2048, pad_token_id=tok.pad_token_id or tok.eos_token_id))
    t0 = time.time(); n = 0
    with torch.no_grad():
        for batch in dl:
            if n >= args.n_batches:
                break
            batch = {k: v.to(dev) for k, v in batch.items()}
            state["mask"] = batch["attention_mask"].bool()
            state["ntok"] += int(state["mask"].sum())
            model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            n += 1
    for h in handles:
        h.remove()
    ntok = state["ntok"]
    print(f"{n} batches, {ntok} non-pad tokens, {time.time() - t0:.0f}s", flush=True)

    g = torch.Generator(device=dev).manual_seed(args.seed)
    out = {"adapter": args.adapter, "n_batches": n, "tokens": ntok, "layers": {}}
    t0 = time.time()
    for name, mod in layers.items():
        S = acc[name] / ntok
        d_in = S.shape[0]
        lam, q1, lam_all = top_eigs(S, 64)
        A = mod.lora_A["default"].weight.detach().float()            # (r, d_in)
        r = A.shape[0]
        Ar = (torch.rand(r, d_in, generator=g, device=dev) * 2 - 1) / d_in ** 0.5   # PEFT init: kaiming_uniform(a=sqrt(5)) bound 1/sqrt(d_in)
        rec = {"d_in": d_in, "r": r, "lam_top64": lam.tolist(), "trace": float(lam_all.sum()),
               "eff_rank": float(lam_all.sum() ** 2 / (lam_all ** 2).sum()),
               "lam1_over_lam2": float(lam[0] / lam[1]), "lam1_over_mean": float(lam[0] * d_in / lam_all.sum())}
        for tag, M in (("trained", A), ("random", Ar)):
            ASA = M @ S @ M.T
            e = torch.linalg.eigvalsh(ASA).flip(0)
            aq = float((M @ q1).square().sum()); fro2 = float(M.square().sum())
            rec[tag] = {"ASA_eigs": e.tolist(), "ASA_lam_max": float(e[0]), "ASA_trace": float(e.sum()),
                        "Aq1_sq": aq, "A_fro_sq": fro2, "Aq1_sq_over_random": aq / (fro2 / d_in),
                        "spike_frac": float(lam[0]) * aq / float(e[0]), "top_over_trace": float(e[0] / e.sum())}
        out["layers"][name] = rec
    print(f"eigendecompositions {time.time() - t0:.0f}s", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"))

    med = lambda vals: float(np.median(vals))
    L = out["layers"]
    print(f"adapter {args.adapter}  r={next(iter(L.values()))['r']}")
    print(f"Sigma_x over {len(L)} layers (medians): lam1/lam2 {med([v['lam1_over_lam2'] for v in L.values()]):.2f}, "
          f"lam1/mean {med([v['lam1_over_mean'] for v in L.values()]):.0f}, eff_rank {med([v['eff_rank'] for v in L.values()]):.1f}")
    for t in TARGETS:
        vs = [v for k, v in L.items() if k.endswith(f".{t}")]
        print(f"  {t:10s} lam1/lam2 {med([v['lam1_over_lam2'] for v in vs]):6.2f}  lam1/mean {med([v['lam1_over_mean'] for v in vs]):7.0f}  "
              f"eff_rank {med([v['eff_rank'] for v in vs]):6.1f}  | trained: lam_max(ASA) {med([v['trained']['ASA_lam_max'] for v in vs]):.3e} "
              f"top/tr {med([v['trained']['top_over_trace'] for v in vs]):.2f} spike {med([v['trained']['spike_frac'] for v in vs]):.2f} "
              f"|Aq1|^2/random {med([v['trained']['Aq1_sq_over_random'] for v in vs]):6.2f} "
              f"| random A: lam_max(ASA) {med([v['random']['ASA_lam_max'] for v in vs]):.3e} spike {med([v['random']['spike_frac'] for v in vs]):.2f}")
    print(f"ALL layers median: trained lam_max(ASA) {med([v['trained']['ASA_lam_max'] for v in L.values()]):.4e}, "
          f"random-A lam_max(ASA) {med([v['random']['ASA_lam_max'] for v in L.values()]):.4e}, "
          f"trained/random {med([v['trained']['ASA_lam_max'] / v['random']['ASA_lam_max'] for v in L.values()]):.2f}, "
          f"|Aq1|^2/random {med([v['trained']['Aq1_sq_over_random'] for v in L.values()]):.2f}")
    print("LORA_INPUT_SPECTRUM_DONE")


if __name__ == "__main__":
    main()
