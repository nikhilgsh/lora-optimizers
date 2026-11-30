"""Fluctuation vs offset: on fixed B16 training batches b = 0..39 (same seed for both rules), L(w_b) with w_b the b-th
saved iterate (steps 1001..1040) and L(w̄), w̄ = the factor-space mean of the 40 iterates; F = mean_b L(w_b) - L(w̄)
(paired per batch). All 112 adapters merged; token-mean CE per B16 batch (4 microbatches pooled).
usage: python lag_loss.py <iterate dir> <out json> [--seed 51]"""
import glob
import json
import os
import re
import sys
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

sys.path.insert(0, "/mnt/home/nghosh/lora/scripts/analysis")   # sibling analysis script, not a package: its reader
from projected_snr import load_factors  # noqa: E402

from lora_playground.data import PackingCollator  # noqa: E402

it_dir, outp = sys.argv[1], sys.argv[2]
seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 51
dev = torch.device("cuda"); t0 = time.time()
paths = sorted(glob.glob(os.path.join(it_dir, "adapter_step*.safetensors")), key=lambda p: int(re.search(r"step(\d+)", p).group(1)))
assert len(paths) == 40, len(paths)
its = [load_factors(p, "cpu") for p in paths]
mods_all = sorted(its[0]); assert len(mods_all) == 112
bar = {n: (sum(f[n][0] for f in its) / 40, sum(f[n][1] for f in its) / 40) for n in mods_all}
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B", dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
mods = dict(model.named_modules())
W0 = {n: mods[n].weight.data.clone() for n in mods_all}


def set_w(fac):
    for n in mods_all:
        mods[n].weight.data.copy_(W0[n]).add_(fac[n][0].to(dev) @ fac[n][1].to(dev))


ds = load_from_disk("/mnt/home/nghosh/lora/data/openmath_instruct_2_2m_packed_seq2048_llama32/train")
dl = DataLoader(ds, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(seed), drop_last=True,
                collate_fn=PackingCollator(seq_length=2048, mask_dtype=torch.float32))
itd = iter(dl)
batches = [[next(itd) for _ in range(4)] for _ in range(40)]


@torch.no_grad()
def loss(mbs):
    tot, n = 0.0, 0
    for c0 in mbs:
        c = {k: v.to(dev) for k, v in c0.items()}
        labels = c.pop("labels")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.model(**c).last_hidden_state[:, :-1]
        lb = labels[:, 1:]; m = lb != -100
        lg = model.lm_head(h[m].float()).float()
        tot += torch.nn.functional.cross_entropy(lg, lb[m], reduction="sum").item(); n += int(m.sum())
    return tot / n


Lk, Lb = [], []
for b in range(40):
    set_w(its[b]); Lk.append(loss(batches[b]))
set_w(bar)
for b in range(40):
    Lb.append(loss(batches[b]))
Lk, Lb = torch.tensor(Lk, dtype=torch.float64), torch.tensor(Lb, dtype=torch.float64)
d = Lk - Lb
out = {"L_iter_mean": Lk.mean().item(), "L_bar": Lb.mean().item(), "F": d.mean().item(), "F_se": (d.std() / 40 ** 0.5).item(),
       "L_iter": Lk.tolist(), "L_bar_per_batch": Lb.tolist(), "seed": seed, "wall_s": time.time() - t0}
json.dump(out, open(outp, "w"), indent=1)
print("LAG_LOSS_OK", json.dumps({k: out[k] for k in ("L_iter_mean", "L_bar", "F", "F_se")}), flush=True)
