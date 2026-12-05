"""Aggregate split of the back-propagation gain (docs/notes/sstar_rank_invariance.md §8): propagate the logit error
of the adapter of rank a through the network of the adapter of rank b.

Per sequence and per error source a: forward at adapter a, e^(a) = softmax(logits) - onehot(target) at the target
positions. Then for every network b: forward at adapter b and backward with d(loss)/d(logits) := e^(a) (backprop is
linear in e at fixed weights, so attention mixing across positions is included exactly). Hooks record
sum_t ||delta_t||^2 at each matrix's output.
  G(a, b)[matrix] = sum ||delta||^2 / sum ||e^(a)||^2.
G(r, r) reproduces the gain of noise_factors.py. Network part: slope of ln G(a, .) in ln b; error part: slope of
ln G(., b) in ln a. Usage: python scripts/analysis/gain_swap.py --adapters r16:<path>,... --out <json> [--n_seq 32]
"""
import argparse
import json
import math
import os
import sys
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling scripts, not a package: reuse their readers
from noise_factors import MATRICES  # noqa: E402
from projected_snr import load_factors  # noqa: E402

from lora_playground.data import PackingCollator  # noqa: E402


def slope(xs, ys):
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--n_seq", type=int, default=32)
    ap.add_argument("--with_base", action="store_true",
                    help="also use the base model (no adapter) as an error source and a network")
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
    specs = [s.split(":", 1) for s in a.adapters.split(",")]
    tags = [t for t, _ in specs]
    facs = {t: load_factors(p, dev) for t, p in specs}
    base = {n: mods[n].weight.data.clone() for n in next(iter(facs.values()))}
    ranked = list(tags)
    if a.with_base:   # the base model (no adapter) as both an error source and a network
        tags = ["base"] + tags

    def set_adapter(t):
        if t == "base":
            for n in base:
                mods[n].weight.data.copy_(base[n])
            return
        for n, (B, A) in facs[t].items():
            mods[n].weight.data.copy_(base[n] + B @ A)

    d2 = {}

    def fwd_hook(name):
        def h(mod, inp, out):
            if out.requires_grad:   # the error-source forwards run without grad
                out.register_hook(lambda g: d2.__setitem__(name, d2.get(name, 0.0) + g.detach().float().square().sum().item()))
        return h

    handles = [mods[n].register_forward_hook(fwd_hook(n)) for n in MATRICES]
    num = {(ta, tb): {n: 0.0 for n in MATRICES} for ta in tags for tb in tags}
    den = {ta: 0.0 for ta in tags}

    def logits_at(c, emb_grad):
        emb = model.get_input_embeddings()(c["input_ids"]).detach().requires_grad_(emb_grad)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.model(inputs_embeds=emb, attention_mask=c.get("attention_mask"),
                            **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")}).last_hidden_state[:, :-1]
        return h

    for si, b in enumerate(seqs):
        c = {k: v.to(dev) for k, v in b.items()}
        labels = c.pop("labels"); lb = labels[:, 1:]; m = lb != -100
        for ta in tags:
            set_adapter(ta)
            with torch.no_grad():
                h = logits_at(c, False)
                e = model.lm_head(h[m].float()).float().softmax(-1)
                e.scatter_add_(1, lb[m][:, None], -torch.ones_like(e[:, :1]))       # p - y
            den[ta] += e.square().sum().item()
            for tb in tags:
                set_adapter(tb)
                d2.clear()
                h = logits_at(c, True)
                logits = model.lm_head(h[m].float()).float()
                logits.backward(gradient=e)
                for n in MATRICES:
                    num[(ta, tb)][n] += d2[n]
                del logits, h
            del e
        print(f"seq {si + 1}/{len(seqs)} {time.time() - t0:.0f}s", flush=True)
    for hd in handles:
        hd.remove()
    G = {f"{ta}|{tb}": {n: num[(ta, tb)][n] / den[ta] for n in MATRICES} for ta in tags for tb in tags}
    lr_ = [math.log(int(t[1:])) for t in ranked]
    summary = {}
    for n in MATRICES:
        diag = slope(lr_, [math.log(G[f"{t}|{t}"][n]) for t in ranked])
        net = [slope(lr_, [math.log(G[f"{ta}|{tb}"][n]) for tb in ranked]) for ta in ranked]     # vary network
        err = [slope(lr_, [math.log(G[f"{ta}|{tb}"][n]) for ta in ranked]) for tb in ranked]     # vary error source
        if a.with_base:   # total effect of each adapter's network and error, relative to the base model
            print("%-34s ln G(r,base)-ln G(r,r) [network effect]: %s | ln G(base,r)-ln G(r,r) [error effect]: %s" % (
                n.replace("model.layers.", "L"),
                " ".join(f"{math.log(G[f'{t}|base'][n] / G[f'{t}|{t}'][n]):+.3f}" for t in ranked),
                " ".join(f"{math.log(G[f'base|{t}'][n] / G[f'{t}|{t}'][n]):+.3f}" for t in ranked)))
        summary[n] = {"r[Gbar]": diag, "network_part": net, "error_part": err}
        print("%-34s r[Gbar] %+.3f | network part %+.3f (range %+.3f..%+.3f) | error part %+.3f (range %+.3f..%+.3f)" % (
            n.replace("model.layers.", "L"), diag, sum(net) / len(net), min(net), max(net), sum(err) / len(err), min(err), max(err)))
    json.dump({"args": vars(a), "G": G, "summary": summary}, open(a.out, "w"), indent=1)
    print("GAIN_SWAP_OK", a.out)


if __name__ == "__main__":
    main()
