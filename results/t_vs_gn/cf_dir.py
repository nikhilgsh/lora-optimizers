"""Direct (non-Kronecker) Gauss-Newton curvature along the actual iterate displacements, and the loss gap it should explain.

At w̄ (factor mean of the 40 iterates, steps 401..440), on B16 batches b, targets sampled once from p(w̄):
  s_b(u) = g_b · u for a direction u over ALL 112 adapters, split per (module, factor A / B):
      g_A · u_A = sum_t (δ_t B) · (a_t u_Aᵀ),   g_B · u_B = sum_t (δ_t u_B) · (a_t Aᵀ)
  (δ_t = output grad, a_t = input of the merged module, (A, B) = w̄'s factors), g_b = the B16 step-loss gradient
  (each microbatch's token-mean CE / 4). With sampled targets, E[s_b²] = uᵀ (Σ_mb Σ_{t∈mb} GN_t / (16 n_mb²)) u
  = uᵀHu · κ_b, κ_b = Σ_mb 1/(16 n_mb), if GN_t has the same mean in every microbatch; so uᵀHu = mean_b s_b²/κ_b
  (H = token-mean GN of the training loss; the subset quadratics use the same s restricted to a subset of
  (module, factor) entries, so A-only, B-only, A-B cross, per side, per group and total all come from one pass).
Directions: oscillation δ_k = w_k - w̄ for k in K_OSC, and applied steps Δ_t = w_{t+1} - w_t for t in K_STEP.
Loss variants (no grad) on the same batch, k = b mod 40: L(w_k), L(w̄), L(w̄ + δ_k on attention adapters only),
L(w̄ + δ_k on MLP adapters only): the measured gap mean_k L(w_k) - L(w̄) and its per-group parts.
usage: python cf_dir.py --iter_dir <dir> --out <npz/pt> --n_batches 40
"""
import argparse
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

K_OSC = list(range(0, 40, 5))       # 8 oscillation directions
K_STEP = list(range(0, 39, 5))      # 8 applied steps (401->402, 406->407, ...)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iter_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--n_batches", type=int, default=40)
    ap.add_argument("--seed", type=int, default=21)
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True     # the direction projections (curvature estimate, ~1e-3 rel.)
    paths = sorted(glob.glob(os.path.join(a.iter_dir, "adapter_step*.safetensors")),
                   key=lambda p: int(re.search(r"step(\d+)", p).group(1)))
    its = [load_factors(p, "cpu") for p in paths]
    assert len(its) == 40
    mods_all = sorted(its[0]); M = len(mods_all); assert M == 112
    bar = {n: (sum(f[n][0] for f in its) / 40, sum(f[n][1] for f in its) / 40) for n in mods_all}
    dirs = [("osc", k, {n: (its[k][n][0] - bar[n][0], its[k][n][1] - bar[n][1]) for n in mods_all}) for k in K_OSC]
    dirs += [("step", t, {n: (its[t + 1][n][0] - its[t][n][0], its[t + 1][n][1] - its[t][n][1]) for n in mods_all})
             for t in K_STEP]
    U = len(dirs)
    # stacked per module on the GPU: dB (U, d_out, r), dA (U, r, d_in)
    dB = {n: torch.stack([d[2][n][0] for d in dirs]).to(dev) for n in mods_all}
    dA = {n: torch.stack([d[2][n][1] for d in dirs]).to(dev) for n in mods_all}
    print(f"loaded, {U} directions, {time.time() - t0:.0f}s", flush=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    W0 = {n: mods[n].weight.data.clone() for n in mods_all}
    barg = {n: (bar[n][0].to(dev), bar[n][1].to(dev)) for n in mods_all}
    is_attn = {n: ".self_attn." in n for n in mods_all}

    def set_weights(fn):
        for n in mods_all:
            B, A = fn(n)
            mods[n].weight.data.copy_(W0[n]).add_(B.to(dev) @ A.to(dev))

    midx = {n: i for i, n in enumerate(mods_all)}
    S = torch.zeros(a.n_batches, U, M, 2, dtype=torch.float64, device=dev)
    cur = {"b": 0, "on": False}
    cache = {}

    def fwd_hook(name):
        def h(mod, inp, out):
            if not cur["on"]:
                return
            cache[name] = inp[0].detach()

            def bh(gout):
                d_ = gout.detach().float().reshape(-1, gout.shape[-1])
                a_ = cache.pop(name).float().reshape(-1, inp[0].shape[-1])
                B, A = barg[name]
                dBm = d_ @ B                                               # n x r
                aA = a_ @ A.T                                              # n x r
                sA = torch.einsum("nr,unr->u", dBm, torch.einsum("nd,urd->unr", a_, dA[name]))
                sB = torch.einsum("unr,nr->u", torch.einsum("no,uor->unr", d_, dB[name]), aA)
                S[cur["b"], :, midx[name], 0] += sA.double()
                S[cur["b"], :, midx[name], 1] += sB.double()
            out.register_hook(bh)
        return h

    handles = [mods[n].register_forward_hook(fwd_hook(n)) for n in mods_all]
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, generator=torch.Generator().manual_seed(a.seed),
                    drop_last=True, collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    it = iter(dl)
    gen = torch.Generator(device=dev).manual_seed(a.seed + 7)
    kappa = torch.zeros(a.n_batches, dtype=torch.float64)
    LV = {v: torch.zeros(a.n_batches, dtype=torch.float64) for v in ("iter", "bar", "attn", "mlp")}

    def fwd(c):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hh = model.model(inputs_embeds=c["emb"], attention_mask=c.get("attention_mask"),
                             **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask", "emb", "labels")}
                             ).last_hidden_state[:, :-1]
        lb = c["labels"][:, 1:]; m = lb != -100
        return model.lm_head(hh[m].float()).float(), lb[m]

    for bi in range(a.n_batches):
        k = bi % 40
        mbs = [{kk: v.to(dev) for kk, v in next(it).items()} for _ in range(a.accum)]
        for c in mbs:
            c["emb"] = model.get_input_embeddings()(c["input_ids"]).detach()
        variants = {"iter": lambda n: its[k][n], "bar": lambda n: bar[n],
                    "attn": lambda n: its[k][n] if is_attn[n] else bar[n],
                    "mlp": lambda n: bar[n] if is_attn[n] else its[k][n]}
        with torch.no_grad():
            for v, fn in variants.items():
                set_weights(fn)
                tot, nt = 0.0, 0
                for c in mbs:
                    lg, y = fwd(c)
                    tot += torch.nn.functional.cross_entropy(lg, y, reduction="sum").item(); nt += y.numel()
                    del lg
                LV[v][bi] = tot / nt              # token mean over the batch
        set_weights(variants["bar"])
        cur["b"], cur["on"] = bi, True
        for c in mbs:
            c["emb"] = c["emb"].requires_grad_(True)
            lg, y = fwd(c)
            nt = y.numel(); kappa[bi] += 1.0 / (16 * nt)
            with torch.no_grad():
                pr = lg.softmax(-1)
                ys = torch.multinomial(pr, 1, generator=gen)[:, 0]
                g = pr; g.scatter_add_(1, ys[:, None], -torch.ones_like(g[:, :1])); g.mul_(1.0 / (nt * a.accum))
            lg.backward(gradient=g)
            del lg, pr, g
        cur["on"] = False
        if bi % 5 == 0 or bi == a.n_batches - 1:
            gap = (LV["iter"][:bi + 1] - LV["bar"][:bi + 1]).mean().item()
            print(f"batch {bi} {time.time() - t0:.0f}s gap {gap:.5f}", flush=True)
    for hd in handles:
        hd.remove()
    torch.save({"S": S.cpu(), "kappa": kappa, "LV": LV, "mods": mods_all, "dirs": [(d[0], d[1]) for d in dirs],
                "args": vars(a)}, a.out)
    print("CF_DIR_OK", a.out, f"wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
