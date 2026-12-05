"""results/step_decomp/decomp.py's gradient passes for a 44 GB card (L40S), for one slice of the 42 evals.

Same points (w_0..w_40, wbar), same 50 seed-1 batches, same loss and factor-space gradient as decomp.run, with three
memory changes:
  1. D (40 x N fp32, 29 GB) stays in host memory and gD = D @ g runs there with fp64 accumulation over column
     chunks (decomp.py: fp32 on the GPU); norms of D also in fp64 (a CPU fp32 norm over N reads 2.6% low);
  2. each 4-row microbatch is run in row chunks of --rows rows; each chunk's CE sum is divided by the FULL
     microbatch's token count (counted before chunking), so the loss and gradient are the same sum as decomp.py's;
  3. D is filled row by row (no 40-tensor temporary) and iterates this slice does not evaluate are dropped after D
     and wbar are built (host RAM per process ~45 GB instead of ~90 GB peak).
Output format is decomp.run's (kind, idx, L, L_tok, gnorm, gD, D_norm); split.py merges the parts.

usage: python results/decay_split/decomp_lowmem.py --ckpt <ckpt> --iter_dir <dir> --out <out.pt> --lo 0 --hi 21 [--rows 1]
"""
import argparse
import gc
import os
import sys
import time

import torch
import torch.nn.functional as Fn

sys.path.insert(0, "/mnt/home/nghosh/lora/results/step_decomp")   # sibling result script, not a package
from decomp import load_iterates, flat, mean_fac  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--iter_dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--lo", type=int, required=True); ap.add_argument("--hi", type=int, required=True)
ap.add_argument("--rows", type=int, default=1, help="rows per chunk of a 4-row microbatch")
ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
a = ap.parse_args()
SEQ, BATCH, ACCUM, NB, SEED = 2048, 4, 4, 50, 1
os.chdir("/mnt/home/nghosh/lora")

from datasets import load_from_disk  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402
from lora_playground.data import PackingCollator  # noqa: E402

dev = torch.device("cuda"); t0 = time.time()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
st, names, pts = load_iterates(a.ckpt, a.iter_dir)
f0 = flat(pts[0], names); N = f0.numel(); del f0
D = torch.empty(40, N)
prev = flat(pts[0], names)
for t in range(40):
    cur = flat(pts[t + 1], names); torch.sub(cur, prev, out=D[t]); prev = cur
del prev, cur
print(f"step {st}: 41 points, N = {N} factor params, |Delta_t| mean {torch.stack([D[t].double().norm() for t in range(40)]).mean().item():.3e}", flush=True)
evals = [("w", k) for k in range(41)] + [("wbar", -1)]
evals = evals[a.lo:a.hi]
facs = {}
for kind, idx in evals:
    facs[(kind, idx)] = pts[idx] if kind == "w" else mean_fac(pts, range(1, 41), names)
del pts; gc.collect()

model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
for p in model.parameters():
    p.requires_grad_(False)
mods = dict(model.named_modules())
W0 = {n: mods[n].weight.data.clone() for n in names}
for n in names:
    mods[n].weight.requires_grad_(True)
ds = load_from_disk(os.path.join(a.data_dir, "train"))
dl = DataLoader(ds, batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(SEED), drop_last=True,
                collate_fn=PackingCollator(seq_length=SEQ, mask_dtype=torch.float32))
it = iter(dl)
micro = [next(it) for _ in range(NB * ACCUM)]
print(f"model + data loaded {time.time() - t0:.0f}s", flush=True)

CH = 1 << 24
res = dict(step=st, N=N, kind=[], idx=[], L=[], L_tok=[], gnorm=[], gD=[],
           D_norm=torch.stack([D[t].double().norm() for t in range(40)]).float())
for kind, idx in evals:
    fac = facs[(kind, idx)]; tp = time.time()
    with torch.no_grad():
        for n in names:
            B, A = fac[n]
            mods[n].weight.data.copy_(W0[n] + B.to(dev) @ A.to(dev))
            mods[n].weight.grad = None
    Lsum = 0.0; ce_tok = 0.0; ntok = 0
    for c in micro:
        c = {k: v.to(dev) for k, v in c.items()}
        labels = c.pop("labels")
        nt = int((labels[:, 1:] != -100).sum())                       # the full microbatch's token count
        for r0 in range(0, labels.shape[0], a.rows):
            sl = slice(r0, r0 + a.rows)
            extra = {k: v[sl] for k, v in c.items() if k not in ("input_ids", "attention_mask")}
            am = c.get("attention_mask")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.model(input_ids=c["input_ids"][sl], attention_mask=None if am is None else am[sl],
                                **extra).last_hidden_state[:, :-1]
            lb = labels[sl, 1:]; m = lb != -100
            logits = model.lm_head(h[m].float()).float()
            ce = Fn.cross_entropy(logits, lb[m], reduction="sum")
            loss = ce / (nt * ACCUM * NB)
            loss.backward()
            Lsum += loss.item(); ce_tok += ce.item()
            del logits, h, ce, loss
        ntok += nt
    with torch.no_grad():
        g = torch.cat([t.reshape(-1) for n in names for t in
                       ((mods[n].weight.grad @ fac[n][1].to(dev).T), (fac[n][0].to(dev).T @ mods[n].weight.grad))])
        assert g.numel() == N
        gc_ = g.cpu().double()                                         # fp64 accumulation: an fp32 CPU reduction
        gD = torch.zeros(40, dtype=torch.float64)                       # over N = 1.8e8 loses ~3% (measured on norms)
        for j0 in range(0, N, CH):
            gD += D[:, j0:j0 + CH].double() @ gc_[j0:j0 + CH]
        gD = gD.float()
    res["kind"].append(kind); res["idx"].append(idx); res["L"].append(Lsum); res["L_tok"].append(ce_tok / ntok)
    res["gnorm"].append(g.norm().item()); res["gD"].append(gD)
    torch.save(res, a.out + ".tmp"); os.replace(a.out + ".tmp", a.out)
    print(f"PASS {kind} {idx}: L {Lsum:.7f} (token-weighted {ce_tok / ntok:.7f}) |g| {g.norm().item():.4e} "
          f"wall {time.time() - tp:.0f}s total {time.time() - t0:.0f}s", flush=True)
    del g, gc_
print("DECOMP_PASSES_OK", len(res["kind"]), flush=True)
