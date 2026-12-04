"""Per-batch side gradient rows for the post-msign score: at a checkpoint, for each of the 28 sides (layers 5, 11),
x_b = BᵀG (A side, r x d_in) or A Gᵀ (B side, r x d_out) for every B16 noise batch b of a seeded loader, saved fp32 to
<out>/<side>.pt as X (nb, r, d), plus the pair's adapter factors B (d_out x r), A (r x d_in) in <out>/factors.pt.
B128 batches are 8-batch averages (x is linear in the batch gradient). Loader: gpu_capture.noise_stream (streamed).
usage: python gpu_rows.py <ckpt_dir> <out_dir> [--nb 128] [--seed 21]
"""
import argparse
import os
import re
import time

import torch

from lora_playground.metric_score import LoraLLMNet

torch.backends.cuda.matmul.allow_tf32 = False
ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("out")
ap.add_argument("--nb", type=int, default=128)
ap.add_argument("--seed", type=int, default=21)
ap.add_argument("--layers", default="5,11")
a = ap.parse_args()
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
os.makedirs(a.out, exist_ok=True)


def noise_stream(seed, accum=4):
    """As gpu_capture.noise_stream (same loader as LoraLLMNet's noise batches, streamed, 4 collate workers)."""
    from datasets import load_from_disk
    from torch.utils.data import DataLoader

    from lora_playground.data import PackingCollator
    ds = load_from_disk("/mnt/home/nghosh/lora/data/openmath_instruct_2_2m_packed_seq2048_llama32/train")
    it = iter(DataLoader(ds, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(seed),
                         drop_last=True, num_workers=4, prefetch_factor=4,
                         collate_fn=PackingCollator(seq_length=2048, mask_dtype=torch.float32)))
    while True:
        yield [next(it) for _ in range(accum)]


net = LoraLLMNet(a.ckpt, n_batches=1, n_noise=1)
names = net.names
layers = [int(x) for x in a.layers.split(",")]
pairs = [i for i, nm in enumerate(names) if int(re.search(r"layers\.(\d+)", nm).group(1)) in layers]
sel = [(i, s) for i in pairs for s in "AB"]
torch.save({names[i]: {"B": net.fac[names[i]][0].cpu(), "A": net.fac[names[i]][1].cpu()} for i in pairs},
           os.path.join(a.out, "factors.pt"))
X = {key: [] for key in sel}
stream = noise_stream(a.seed)
for b in range(a.nb):
    net.set_w()
    batch = next(stream)
    for c in batch:
        hh, lb = net.hidden(c)
        ce = torch.nn.functional.cross_entropy(net.model.lm_head(hh).float(), lb, reduction="sum")
        (ce / (lb.numel() * len(batch))).backward()
        del hh, ce
    for (i, s) in sel:
        G = net.mods[names[i]].weight.grad.detach().float()
        B, A = net.fac[names[i]]
        X[(i, s)].append((B.T @ G if s == "A" else A @ G.T).cpu())
    if b == 0 or b % 16 == 15:
        log(f"batch {b + 1}/{a.nb}")
for (i, s) in sel:
    torch.save({"X": torch.stack(X[(i, s)]), "name": names[i], "side": s, "seed": a.seed},
               os.path.join(a.out, f"{names[i]}_{s}.pt"))
print("GPU_ROWS_OK", len(sel), f"{time.time() - t0:.0f}s")
