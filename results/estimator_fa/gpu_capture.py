"""U1: split-half d-side gradient-row second moments at a matched-protocol polon checkpoint (B128 WSD50).

Per side (A rows x = BᵀG, r x d_in; B rows x = A Gᵀ, r x d_out; as results/theta_origin/gpu_pass.py) and per
half h in {0, 1} (disjoint noise batches [0, n) and [n, 2n) of the seed-3 loader, each batch 16 sequences):
  S_h = Σ_b x_bᵀ x_b  (d x d, fp64 accumulate)      m_h = Σ_b x_b  (r x d)
The training batch is 128 = 8 x 16 sequences and a B128 gradient is the mean of 8 B16 gradients, so the B128 second
moment is reconstructed offline as the average over all 8-tuples of distinct batches (a U-statistic, PSD):
  T_128 = (1/8) S/n + (7/8) M̂,   M̂ = (mᵀm − S) / (n (n − 1))      (estimator_fa.py: t_at_batch)
Saved per side to <tdir>/step<N>/<side>.pt: S0, S1, m0, m1 (fp32), n. Polon's stored pair state for the
selected pairs and delta are saved to <tdir>/step<N>/polon_state.pt.
usage: python gpu_capture.py <ckpt_dir> <tdir> [--layers 5,11] [--n 64] [--max_pairs 0] [--offset 0 --tag _p0]
A split capture runs parts on disjoint batch ranges [offset, offset + 2n); merge_parts.py sums S, m, n per half.
"""
import argparse
import os
import re
import shlex
import time

import torch

from lora_playground.checkpoint import read_checkpoint
from lora_playground.metric_score import LoraLLMNet

torch.backends.cuda.matmul.allow_tf32 = False
ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("tdir")
ap.add_argument("--layers", default="5,11")
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--max_pairs", type=int, default=0)
ap.add_argument("--offset", type=int, default=0)     # first noise batch: GPU parts use disjoint ranges
ap.add_argument("--tag", default="")                 # output subdir suffix (a part of a split capture)
ap.add_argument("--seed", type=int, default=3)       # noise loader seed (LoraLLMNet's noise_seed = 3); parts use
#                                                      distinct seeds (two shuffles of 2M sequences share ~2 of 2048)
a = ap.parse_args()
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)

raw = read_checkpoint(a.ckpt)
ps, meta = raw["payload"]["pair_state"], raw["meta"]
toks = shlex.split(meta["cfg_snapshot"]["command"])
arg = lambda k: [toks[i + 1] for i, t in enumerate(toks[:-1]) if t == k][-1]
assert arg("--lora_r") == arg("--lora_alpha"), "LoraLLMNet merges B@A at scale 1"
assert arg("--batch_size") == "4" and arg("--grad_accum_steps") == "32", "B128 protocol expected"
delta = float(arg("--precond_delta"))
step = int(meta["step"])
out_dir = os.path.join(a.tdir, f"step{step}{a.tag}")
os.makedirs(out_dir, exist_ok=True)
net = LoraLLMNet(a.ckpt, n_batches=1, n_noise=1)
names = net.names


def noise_stream(seed, accum=4):
    """Noise batches streamed lazily (LoraLLMNet preloads them, and a preloaded 1024-batch capture holds ~128 GB of
    fp32 masks): the same loader as LoraLLMNet's (load_from_disk train split, batch 4, shuffle with a seeded
    generator, PackingCollator, drop_last), collated by 4 workers; one batch = `accum` microbatches. seed 3 with
    offset 0 reproduces LoraLLMNet's noise batches exactly."""
    from datasets import load_from_disk
    from torch.utils.data import DataLoader

    from lora_playground.data import PackingCollator
    ds = load_from_disk("/mnt/home/nghosh/lora/data/openmath_instruct_2_2m_packed_seq2048_llama32/train")
    it = iter(DataLoader(ds, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(seed),
                         drop_last=True, num_workers=4, prefetch_factor=4,
                         collate_fn=PackingCollator(seq_length=2048, mask_dtype=torch.float32)))
    while True:
        yield [next(it) for _ in range(accum)]


stream = noise_stream(a.seed)
for _ in range(a.offset):
    next(stream)
layers = [int(x) for x in a.layers.split(",")]
pairs = [i for i, nm in enumerate(names) if int(re.search(r"layers\.(\d+)", nm).group(1)) in layers]
if a.max_pairs:
    pairs = pairs[:a.max_pairs]
sel = [(i, s) for i in pairs for s in "AB"]
torch.save({"delta": delta, "ckpt": a.ckpt, "step": step, "command": meta["cfg_snapshot"]["command"],
            "names": {i: names[i] for i in pairs},
            "pair_state": {i: {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in ps[i].items()} for i in pairs}},
           os.path.join(out_dir, "polon_state.pt"))
del raw, ps
log(f"step {step}: {len(sel)} sides, delta {delta}, n {a.n} per half")

S, m = {}, {}
for b in range(2 * a.n):
    h = 0 if b < a.n else 1
    if b == a.n:
        for key in sel:
            S[(key, 0)] = S[(key, 0)].cpu()
        torch.cuda.empty_cache()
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
        x = (B.T @ G if s == "A" else A @ G.T).double()
        k = ((i, s), h)
        if k not in S:
            S[k], m[k] = x.T @ x, x.clone()
        else:
            S[k].addmm_(x.T, x)
            m[k].add_(x)
    if b == 0 or b % 16 == 15:
        log(f"batch {b + 1}/{2 * a.n}")
del net
torch.cuda.empty_cache()
for (i, s) in sel:
    key = f"{names[i]}|{s}"
    torch.save({"S0": S[((i, s), 0)].float().cpu(), "S1": S[((i, s), 1)].float().cpu(),
                "m0": m[((i, s), 0)].float().cpu(), "m1": m[((i, s), 1)].float().cpu(), "n": a.n, "offset": a.offset, "seed": a.seed, "pair": i,
                "side": s, "name": names[i]}, os.path.join(out_dir, key.replace("|", "_") + ".pt"))
    S[((i, s), 0)] = S[((i, s), 1)] = None
print("GPU_CAPTURE_OK", step, len(sel), f"{time.time() - t0:.0f}s")
