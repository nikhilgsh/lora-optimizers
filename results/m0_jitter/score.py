"""Forward-only loss at several points of one arm, on fixed batches, with per-batch sums (for split-half noise).

Same batches, merge and loss as results/t_vs_gn/jfun_accum.py (train split, DataLoader shuffle seeded by --seed,
4 microbatches x 4 sequences per batch, model.model under bf16 autocast, fp32 lm_head on label tokens, token-mean CE
over all tokens of all batches = its ACCUM_OK "loss"), without the gradient hooks. One model load scores all points:
  ckpt     the checkpoint's adapter (step S)
  first    adapter_step{S+1}
  last     adapter_step{S+40}                                   (w_last)
  bar_fac  B̄ Ā, factor-space mean of the 40 iterates        (w̄ as in jfun_accum.py --iter_dir)
  bar_W    (1/40) Σ_i B_i A_i, weight-space mean of the 40 iterates
Each point is merged into fresh copies of the base weights (W = W0 + delta, alpha / r = 1).
Split "eval": the whole held-out split as train.py's eval_loader (unshuffled, PadToMaxCollator, 4 docs per batch,
token-mean CE = the logged eval_loss up to bf16-model vs fp32+autocast numerics).
Writes --out JSON: per point and per split, per-batch [nll_sum, n_tok].
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import torch
import torch.nn.functional as F
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

from lora_playground.checkpoint import read_checkpoint
from lora_playground.data import PackingCollator, PadToMaxCollator

sys.path.insert(0, "/mnt/home/nghosh/lora/results/t_vs_gn")      # sibling result scripts, not a package
sys.path.insert(0, "/mnt/home/nghosh/lora/scripts/analysis")
from jfun_accum import adapter_factors                          # noqa: E402
from projected_snr import load_factors                          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--iter_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--splits", default="train,eval")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--n_batches", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    ck = read_checkpoint(a.ckpt, adapter_in_memory=True)
    S = ck["meta"]["step"]
    cmd = ck["meta"]["cfg_snapshot"]["command"]
    r = int(re.search(r"--lora_r (\d+)", cmd).group(1)); alpha = int(re.search(r"--lora_alpha (\d+)", cmd).group(1))
    assert alpha == r, (alpha, r)
    ips = [os.path.join(a.iter_dir, f"adapter_step{S + k}.safetensors") for k in range(1, 41)]
    assert all(os.path.exists(p) for p in ips), "missing iterates"
    assert len(glob.glob(os.path.join(a.iter_dir, "adapter_step*.safetensors"))) == 40

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    fac_ck = adapter_factors(ck["adapter"])
    names = sorted(fac_ck)
    assert len(names) == 112, len(names)
    W0 = {n: mods[n].weight.data.clone() for n in names}

    # points: name -> {module: delta} built lazily on GPU
    def delta_of_factors(fac):
        return {n: fac[n][0].to(dev) @ fac[n][1].to(dev) for n in names}

    def bar_points():
        sB = {}; sA = {}; sW = {}
        for p in ips:
            f = load_factors(p, "cpu")
            assert set(f) == set(names)
            for n in names:
                B, A = f[n][0].to(dev), f[n][1].to(dev)
                assert B.shape[1] == r and A.shape[0] == r
                if n in sB:
                    sB[n].add_(B); sA[n].add_(A); sW[n].add_(B @ A)
                else:
                    sB[n] = B.clone(); sA[n] = A.clone(); sW[n] = B @ A
        k = len(ips)
        fac = {n: (sB[n] / k) @ (sA[n] / k) for n in names}
        del sB, sA
        return fac, {n: sW[n].div_(k) for n in sW}

    # fixed microbatches per split (same draw as jfun_accum.py for the train split)
    data = {}
    for sp in a.splits.split(","):
        ds = load_from_disk(os.path.join(a.data_dir, sp))
        if sp == "eval":   # the whole held-out split exactly as train.py's eval_loader (unshuffled, pad-to-max, 4 docs)
            dl = DataLoader(ds, batch_size=a.batch, shuffle=False,
                            collate_fn=PadToMaxCollator(seq_length=a.seq, pad_token_id=0))
            data[sp] = [[b] for b in dl]
            continue
        dl = DataLoader(ds, batch_size=a.batch, shuffle=True, generator=torch.Generator().manual_seed(a.seed),
                        drop_last=True, collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
        it = iter(dl)
        data[sp] = [[next(it) for _ in range(a.accum)] for _ in range(a.n_batches)]
    print(f"ckpt {ck['ckpt_dir']} step {S}; data ready {time.time() - t0:.0f}s", flush=True)

    @torch.no_grad()
    def score(delta):
        for n in names:
            mods[n].weight.data.copy_(W0[n]).add_(delta[n])
        res = {}
        for sp, batches in data.items():
            rows = []
            for mbs in batches:
                nll = 0.0; nt = 0
                for mb in mbs:
                    c = {k: v.to(dev) for k, v in mb.items()}
                    labels = c.pop("labels")
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        h = model.model(input_ids=c["input_ids"], attention_mask=c.get("attention_mask"),
                                        **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")}
                                        ).last_hidden_state[:, :-1]
                    lb = labels[:, 1:]; m = lb != -100
                    logits = model.lm_head(h[m].float()).float()
                    nll += F.cross_entropy(logits, lb[m], reduction="sum").item(); nt += int(m.sum())
                rows.append([nll, nt])
            res[sp] = rows
        return res

    out = {"ckpt": str(ck["ckpt_dir"]), "step": S, "iter_dir": a.iter_dir, "args": vars(a), "points": {}}
    for name, fn in (("ckpt", lambda: delta_of_factors(fac_ck)),
                     ("first", lambda: delta_of_factors(load_factors(ips[0], "cpu"))),
                     ("last", lambda: delta_of_factors(load_factors(ips[-1], "cpu")))):
        d = fn(); out["points"][name] = score(d); del d
        print(name, {sp: sum(x[0] for x in v) / sum(x[1] for x in v) for sp, v in out["points"][name].items()},
              f"{time.time() - t0:.0f}s", flush=True)
    dfac, dW = bar_points()
    for name, d in (("bar_fac", dfac), ("bar_W", dW)):
        out["points"][name] = score(d)
        print(name, {sp: sum(x[0] for x in v) / sum(x[1] for x in v) for sp, v in out["points"][name].items()},
              f"{time.time() - t0:.0f}s", flush=True)
    out["wall_s"] = time.time() - t0
    json.dump(out, open(a.out, "w"))
    print("SCORE_OK", a.out, flush=True)


if __name__ == "__main__":
    main()
