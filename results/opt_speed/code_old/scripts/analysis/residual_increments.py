"""Does the energy of the final residual stream grow by orthogonal (Pythagorean) increments? (sstar_rank_invariance.md §9.)

h = residual stream entering the final RMSNorm at each target token. The loss is invariant to the scale of h, so
grad_h L is orthogonal to h. If parameter updates move h orthogonally to itself, the energy grows by the increment's
energy: for consecutive weights k0 -> k1, with delta = h1 - h0 per token,
    ||h1||^2 - ||h0||^2 = 2 <h0, delta> + ||delta||^2     (identity)
and the orthogonal-increment prediction is  2 <h0, delta> ~ 0, i.e. growth = ||delta||^2.
All quantities are per-token means divided by d (rms^2 units). Chain: base, then each adapter in the order given.
Usage: python scripts/analysis/residual_increments.py --chain r16_s500:<file>,r16_s1000:<file>,... --out <json>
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling scripts, not a package: reuse their reader
from projected_snr import load_factors  # noqa: E402

from lora_playground.data import PackingCollator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", required=True, help="comma list tag:file; base is prepended automatically")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--n_seq", type=int, default=32)
    ap.add_argument("--data_seed", type=int, default=0, help="shuffle seed of the probe sequences")
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(a.data_seed), drop_last=True,
                    collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    it = iter(dl)
    seqs = [next(it) for _ in range(a.n_seq)]
    cap = {}
    model.model.norm.register_forward_pre_hook(lambda mod, args: cap.__setitem__("h", args[0].detach().float()))

    def hidden():
        hs = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for b in seqs:
                c = {k: v.to(dev) for k, v in b.items()}
                labels = c.pop("labels")
                model.model(input_ids=c["input_ids"], attention_mask=c.get("attention_mask"),
                            **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")})
                m = (labels[:, 1:] != -100)[0]
                hs.append(cap["h"][0, :-1][m].half())
        return torch.cat(hs)

    chain = [("base", None)] + [tuple(s.split(":", 1)) for s in a.chain.split(",")]
    base_w = None; prev = None; out = []
    for tag, path in chain:
        if path is not None:
            fac = load_factors(path, dev)
            if base_w is None:
                base_w = {n: mods[n].weight.data.clone() for n in fac}
            for n in fac:
                mods[n].weight.data.copy_(base_w[n] + fac[n][0] @ fac[n][1])
        h = hidden(); d = h.shape[1]
        rec = {"tag": tag, "rms2": h.float().square().sum(1).mean().item() / d}
        if prev is not None:
            h0, h1 = prev.float(), h.float()
            delta = h1 - h0
            u0 = h0 / h0.norm(dim=1, keepdim=True)
            rad = (delta * u0).sum(1)
            rec.update(growth=(h1.square().sum(1) - h0.square().sum(1)).mean().item() / d,
                       cross=2 * (h0 * delta).sum(1).mean().item() / d,
                       delta2=delta.square().sum(1).mean().item() / d,
                       delta2_perp=(delta.square().sum(1) - rad.square()).mean().item() / d,
                       delta2_rad=rad.square().mean().item() / d)
            del h0, h1, delta, u0, rad
        out.append(rec); prev = h
        print(" ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()),
              f"{time.time() - t0:.0f}s", flush=True)
    json.dump({"args": vars(a), "results": out}, open(a.out, "w"), indent=1)
    print("RESIDUAL_INCREMENTS_OK", a.out)


if __name__ == "__main__":
    main()
