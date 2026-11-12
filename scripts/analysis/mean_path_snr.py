"""SNR_f and SNR_W of note docs/notes/sstar_rank_invariance.md at one adapter's weights, streamed over many draws.

At W = W0 + B A (PEFT scale alpha/r = 1 in the runs this is used on; asserted) the gradient G_d of the mean token
loss of draw d (accum x batch sequences) with respect to every target weight is computed for n draws. Per matrix i:

    x_d = (B^T G_d, G_d A^T)          factor gradient
    ||gbar_i||^2, E||xi_i||^2         unbiased mean and noise energy of G_i     (weight space)
    ||xbar_i||^2, E||zeta_i||^2       the same for x_i                          (factor space)
    SNR_W = sum_i ||gbar_i||^2 / sum_i E||xi_i||^2,   SNR_f = sum_i ||xbar_i||^2 / sum_i E||zeta_i||^2.

Nothing per draw is kept. The draws are split into n_groups consecutive groups; the group sums of G_i and x_i are moved
to the host at the end of each group and their Gram matrix over groups is formed, so the energies and their
delete-one-group jackknife standard errors come from the group Gram and the per-group sums of squared norms.

Usage: python scripts/analysis/mean_path_snr.py --adapter <safetensors> --out <json> [--n_draws 2048 --n_groups 8]
"""
import argparse
import json
import os
import sys
import time

import torch
from datasets import load_from_disk
from torch.func import functional_call
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling script, not a package: reuse its reader
from projected_snr import load_factors  # noqa: E402

from lora_playground.data import PackingCollator  # noqa: E402


def energies(M, d, n):
    """Unbiased (mean energy, noise energy) from the group Gram M (G x G of group sums) and per-group sums d of
    squared norms; n draws in total."""
    tot, dd = M.sum().item(), d.sum().item()
    sig = (tot - dd) / (n * (n - 1))
    return sig, dd / n - sig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--n_draws", type=int, default=2048)
    ap.add_argument("--n_groups", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert a.n_draws % a.n_groups == 0
    dev = torch.device("cuda"); t0 = time.time()

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules()); body = model.model
    fac = load_factors(a.adapter, dev)
    names = sorted(fac)
    r = next(iter(fac.values()))[1].shape[0]
    W = {n: mods[n].weight.data + fac[n][0] @ fac[n][1] for n in names}   # PEFT scale alpha/r = 1 (lora_alpha = r)

    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, generator=torch.Generator().manual_seed(a.seed),
                    drop_last=True, collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    it = iter(dl)

    def draw_grad():
        leaves = {n: W[n].clone().requires_grad_(True) for n in names}
        params = {n[len("model."):] + ".weight": leaves[n] for n in names}
        bs = [next(it) for _ in range(a.accum)]
        tot, loss = None, 0.0
        for b in bs:
            n_tok = int((b["labels"][:, 1:] != -100).sum())
            for i in range(0, b["input_ids"].shape[0], a.chunk):
                c = {k: v[i:i + a.chunk].to(dev) for k, v in b.items()}
                labels = c.pop("labels")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = functional_call(body, params, args=(), kwargs=c).last_hidden_state[:, :-1]
                    lb = labels[:, 1:]; m = lb != -100
                    l = torch.nn.functional.cross_entropy(model.lm_head(h[m]).float(), lb[m], reduction="sum")
                gs = torch.autograd.grad(l, [leaves[n] for n in names])
                gs = [g.float() / (n_tok * len(bs)) for g in gs]
                tot = gs if tot is None else [x + y for x, y in zip(tot, gs)]
                loss += l.item() / (n_tok * len(bs))
        return tot, loss

    L = len(names); Gn = a.n_groups; per = a.n_draws // Gn
    MG = torch.zeros(L, Gn, Gn, dtype=torch.float64); MX = torch.zeros(L, Gn, Gn, dtype=torch.float64)
    dG = torch.zeros(L, Gn, dtype=torch.float64); dX = torch.zeros(L, Gn, dtype=torch.float64)
    hostG = [[] for _ in names]; hostX = [[] for _ in names]       # finished group sums, on the host
    losses = []
    for g in range(Gn):
        sG = [None] * L; sX = [None] * L
        for _ in range(per):
            G, ls = draw_grad(); losses.append(ls)
            for li, (n, gr) in enumerate(zip(names, G)):
                B, A = fac[n]
                x = torch.cat([(B.T @ gr).flatten(), (gr @ A.T).flatten()])
                sG[li] = gr if sG[li] is None else sG[li] + gr
                sX[li] = x if sX[li] is None else sX[li] + x
                dG[li, g] += gr.double().square().sum().item(); dX[li, g] += x.double().square().sum().item()
            del G
            if len(losses) == 1:
                print(f"r{r}: first draw {time.time() - t0:.0f}s since start, loss {ls:.4f}", flush=True)
        for li in range(L):
            vG = sG[li].flatten().cpu(); vX = sX[li].cpu()          # fp32 on the host (~4 GB per group)
            hostG[li].append(vG); hostX[li].append(vX)
            for h in range(g + 1):
                MG[li, g, h] = MG[li, h, g] = torch.dot(vG.double(), hostG[li][h].double()).item()
                MX[li, g, h] = MX[li, h, g] = torch.dot(vX.double(), hostX[li][h].double()).item()
        del sG, sX
        print(f"r{r}: group {g + 1}/{Gn} done, {time.time() - t0:.0f}s", flush=True)
    del hostG, hostX

    def summary(keep):
        k = torch.tensor(keep); n = per * len(keep)
        rows = []
        for li, nm in enumerate(names):
            g2, xi2 = energies(MG[li][k][:, k], dG[li][k], n)
            x2, z2 = energies(MX[li][k][:, k], dX[li][k], n)
            rows.append(dict(name=nm, gbar2=g2, Exi2=xi2, xbar2=x2, Ezeta2=z2))
        s = {q: sum(row[q] for row in rows) for q in ("gbar2", "Exi2", "xbar2", "Ezeta2")}
        s["snr_W"] = s["gbar2"] / s["Exi2"]; s["snr_f"] = s["xbar2"] / s["Ezeta2"]
        return s, rows

    full, rows = summary(list(range(Gn)))
    jk = [summary([h for h in range(Gn) if h != g])[0] for g in range(Gn)]
    se = {q + "_se": ((Gn - 1) / Gn * sum((j[q] - sum(jj[q] for jj in jk) / Gn) ** 2 for j in jk)) ** 0.5 for q in full}
    res = dict(args=vars(a), rank=r, n_draws=a.n_draws, train_loss=sum(losses) / len(losses), summary={**full, **se},
               per_matrix=rows)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"r{r}: SNR_W {full['snr_W']:.4e} ± {se['snr_W_se']:.1e}  SNR_f {full['snr_f']:.4e} ± {se['snr_f_se']:.1e}",
          flush=True)
    print(f"MEAN_PATH_SNR_OK {a.out} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
