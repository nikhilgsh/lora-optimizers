"""Per-token error statistics at several adapters' weights on the same batches (docs/notes/sstar_rank_invariance.md,
rank dependence of the noise energy N).

For every supervised target token t: eps_t = 1 - p(y_t), e2_t = ||p_t - y_t||^2 (eps^2 <= e2 <= 2 eps^2) and the
token loss -ln p(y_t). Reported per adapter: E_t eps^2, E_t e2, E_t loss (means over all target tokens of n_batches
fixed batches), and the shares of E_t e2 from tokens in bins of eps.

Usage: python scripts/analysis/token_error.py --adapters r16:<path>,r32:<path>,... --out <json> [--n_batches 64]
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

BINS = [0.0, 0.01, 0.1, 0.5, 0.9, 1.0001]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--n_batches", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    mods = dict(model.named_modules())
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, generator=torch.Generator().manual_seed(a.seed),
                    drop_last=True, collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    it = iter(dl)
    batches = [next(it) for _ in range(a.n_batches)]
    base = None
    out = {}
    for spec in a.adapters.split(","):
        tag, path = spec.split(":", 1)
        fac = load_factors(path, dev)
        if base is None:
            base = {n: mods[n].weight.data.clone() for n in fac}
        for n in fac:
            mods[n].weight.data.copy_(base[n] + fac[n][0] @ fac[n][1])
        s_e2 = s_eps2 = s_loss = 0.0; cnt = 0; bins = [0.0] * (len(BINS) - 1)
        with torch.no_grad():
            for b in batches:
                for i in range(b["input_ids"].shape[0]):
                    c = {k: v[i:i + 1].to(dev) for k, v in b.items()}
                    labels = c.pop("labels")
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        h = model.model(**c).last_hidden_state[:, :-1]
                    lb = labels[:, 1:]; m = lb != -100
                    logits = model.lm_head(h[m].float()).float()
                    y = lb[m]
                    lp = torch.log_softmax(logits, -1); p = lp.exp()
                    py = p.gather(1, y[:, None]).squeeze(1)
                    eps = 1 - py
                    e2 = p.square().sum(1) - 2 * py + 1
                    s_e2 += e2.sum().item(); s_eps2 += eps.square().sum().item()
                    s_loss += (-lp.gather(1, y[:, None])).sum().item(); cnt += y.numel()
                    for k in range(len(BINS) - 1):
                        sel = (eps >= BINS[k]) & (eps < BINS[k + 1])
                        bins[k] += e2[sel].sum().item()
        out[tag] = {"E_eps2": s_eps2 / cnt, "E_e2": s_e2 / cnt, "E_loss": s_loss / cnt, "n_tokens": cnt,
                    "e2_share_by_eps_bin": {f"{BINS[k]}-{BINS[k + 1]}": bins[k] / s_e2 for k in range(len(bins))}}
        print(tag, {k: v for k, v in out[tag].items() if k != "e2_share_by_eps_bin"}, f"{time.time() - t0:.0f}s", flush=True)
    json.dump({"args": vars(a), "results": out}, open(a.out, "w"), indent=1)
    print("TOKEN_ERROR_OK", a.out)


if __name__ == "__main__":
    main()
