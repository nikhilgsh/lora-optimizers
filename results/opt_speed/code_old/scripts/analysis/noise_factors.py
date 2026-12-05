"""Factors of the weight-space gradient noise per adapted matrix at several adapters' weights (docs/notes/
sstar_rank_invariance.md, the direct rank dependence of the noise energy N).

For matrix i and token t the per-token gradient is delta_t a_t^T (delta_t = dL/d(output_t), a_t = input_t), and a
sequence's gradient is sum_t delta_t a_t^T. Per adapter, over the same n_seq sequences (sum-over-tokens loss):
  E_t ||a_t||^2,  E_t ||delta_t||^2,  E_t ||delta_t||^2 ||a_t||^2       (independent-token energy, per token)
  E_seq ||sum_t delta_t a_t^T||_F^2 / E_seq sum_t ||delta_t||^2 ||a_t||^2   = token-correlation factor c_tok
    (1 if the token gradients of a sequence were uncorrelated; ||delta^T a||_F^2 = sum((delta delta^T) * (a a^T)))
Rank exponents of these, against the measured noise exponent -0.10, locate where the rank dependence sits.

Usage: python scripts/analysis/noise_factors.py --adapters r16:<path>,... --out <json> [--n_seq 64]
"""
import argparse
import json
import os
import sys
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling script, not a package: reuse its reader
from projected_snr import load_factors  # noqa: E402

from lora_playground.data import PackingCollator  # noqa: E402

MATRICES = ["model.layers.1.mlp.down_proj", "model.layers.7.self_attn.v_proj", "model.layers.9.self_attn.v_proj",
            "model.layers.6.self_attn.o_proj", "model.layers.8.mlp.down_proj", "model.layers.4.mlp.gate_proj",
            "model.layers.12.self_attn.q_proj", "model.layers.14.mlp.up_proj"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--n_seq", type=int, default=64)
    ap.add_argument("--per_token_out", default=None,
                    help="npz path: per target position, ||delta_t||^2 per matrix, ||p_t - y_t||^2 and the token loss, "
                         "same positions at every adapter (for splitting the gain change into same-position and "
                         "reweighting parts)")
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(0), drop_last=True,
                    collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    it = iter(dl)
    seqs = [next(it) for _ in range(a.n_seq)]
    cache = {}

    def fwd_hook(name):
        def h(mod, inp, out):
            cache[name] = {"a": inp[0].detach()[0].float()}
            out.register_hook(lambda g: cache[name].__setitem__("d", g.detach()[0].float()))
        return h

    handles = [mods[n].register_forward_hook(fwd_hook(n)) for n in MATRICES]
    base, out, per_tok = None, {}, {}
    for spec in a.adapters.split(","):
        tag, path = spec.split(":", 1)
        fac = load_factors(path, dev)
        if base is None:
            base = {n: mods[n].weight.data.clone() for n in fac}
        for n in fac:
            mods[n].weight.data.copy_(base[n] + fac[n][0] @ fac[n][1])
        acc = {n: dict(a2=0.0, d2=0.0, da=0.0, seq=0.0, tok=0) for n in MATRICES}
        pt = {"e2": [], "loss": [], **{n: [] for n in MATRICES}}
        for b in seqs:
            c = {k: v.to(dev) for k, v in b.items()}
            labels = c.pop("labels")
            emb = model.get_input_embeddings()(c["input_ids"]).detach().requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.model(inputs_embeds=emb, attention_mask=c.get("attention_mask"),
                                **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")}).last_hidden_state[:, :-1]
            lb = labels[:, 1:]; m = lb != -100
            logits = model.lm_head(h[m].float()).float()
            loss = torch.nn.functional.cross_entropy(logits, lb[m], reduction="sum")
            loss.backward()
            if a.per_token_out:
                with torch.no_grad():
                    pr = logits.softmax(-1); py = pr.gather(1, lb[m][:, None])[:, 0]
                    pt["e2"].append((pr.square().sum(1) - 2 * py + 1).cpu())        # ||p_t - y_t||^2
                    pt["loss"].append(-py.clamp_min(1e-30).log().cpu())
                del pr
            del logits
            for n in MATRICES:
                A_, D_ = cache[n]["a"], cache[n]["d"]
                an, dn = A_.square().sum(1), D_.square().sum(1)
                acc[n]["a2"] += an.sum().item(); acc[n]["d2"] += dn.sum().item(); acc[n]["da"] += (an * dn).sum().item()
                acc[n]["seq"] += ((D_ @ D_.T) * (A_ @ A_.T)).sum().item(); acc[n]["tok"] += A_.shape[0]
                if a.per_token_out:   # delta at the positions whose next token is a target (same mask as the loss)
                    pt[n].append(dn[:-1][m[0]].cpu())
        out[tag] = {n: {"E_a2": v["a2"] / v["tok"], "E_d2": v["d2"] / v["tok"], "E_d2a2": v["da"] / v["tok"],
                        "c_tok": v["seq"] / v["da"]} for n, v in acc.items()}
        print(tag, {n.replace("model.layers.", "L"): {k: round(x, 4) for k, x in v.items()} for n, v in out[tag].items()},
              f"{time.time() - t0:.0f}s", flush=True)
        if a.per_token_out:
            per_tok[tag] = {k: torch.cat(v).numpy() for k, v in pt.items()}
    for h in handles:
        h.remove()
    if a.per_token_out:
        import numpy as np
        np.savez_compressed(a.per_token_out, **{f"{t}|{k}": v for t, d in per_tok.items() for k, v in d.items()})
        print("PER_TOKEN_OK", a.per_token_out, {k: v.shape for k, v in next(iter(per_tok.values())).items()})
    json.dump({"args": vars(a), "results": out}, open(a.out, "w"), indent=1)
    print("NOISE_FACTORS_OK", a.out)


if __name__ == "__main__":
    main()
