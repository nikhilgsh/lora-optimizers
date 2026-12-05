"""Central-flow test of the d-side T: gradients at the iterates vs at their average (results/t_vs_gn).

Iterates w_1..w_K = the LoRA factors saved after steps 401..440 of the full-Phi run (cont.sh); w̄ = the factor-space
mean (Ā = mean A_k, B̄ = mean B_k per module; merged weight W0 + B̄ Ā). On the same B16 batches b (global index
b = share * n_batches + i), per side (t_vs_gn.py's 10 sides and its gradient / Z machinery, all 112 adapters merged):
  raw : Z(w_{b mod K}; batch b), true targets          -> T_raw = mean ZᵀZ
  bar : Z(w̄; batch b), true targets                    -> T_bar
  fbar: Z(w̄; batch b), targets sampled once from p(w̄)  -> T_fish(w̄)
Saved per side: the three sums split by batch parity, and the sums of Z (for centring).
usage: python cf.py --iter_dir <dir> --tdir <out dir> --n_batches 25 --share <s> [--seed 11]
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: t_vs_gn.py's side list
from t_vs_gn import SIDES, mod_name  # noqa: E402

from lora_playground.data import PackingCollator  # noqa: E402

KINDS = ("raw", "bar", "fbar")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iter_dir", required=True)
    ap.add_argument("--tdir", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--n_batches", type=int, default=25)
    ap.add_argument("--share", type=int, default=0)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    os.makedirs(a.tdir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(a.iter_dir, "adapter_step*.safetensors")),
                   key=lambda p: int(re.search(r"step(\d+)", p).group(1)))
    steps = [int(re.search(r"step(\d+)", p).group(1)) for p in paths]
    assert steps == list(range(401, 441)), steps
    its = [load_factors(p, "cpu") for p in paths]          # [{module: (B, A)}], fp32 on the host
    mods_all = sorted(its[0])
    assert len(mods_all) == 112, len(mods_all)
    r = its[0][mods_all[0]][1].shape[0]
    bar = {n: (sum(f[n][0] for f in its) / len(its), sum(f[n][1] for f in its) / len(its)) for n in mods_all}
    print(f"{len(its)} iterates, steps {steps[0]}..{steps[-1]}, r {r}, load {time.time() - t0:.0f}s", flush=True)

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    W0 = {n: mods[n].weight.data.clone() for n in mods_all}
    names = sorted({mod_name(L, m) for L, m, _ in SIDES})
    sides_of = {n: [s for L, m, s in SIDES if mod_name(L, m) == n] for n in names}
    cur = {"kind": None, "fac": None}

    def set_weights(fac_cpu):
        for n in mods_all:
            B, A = fac_cpu[n]
            mods[n].weight.data.copy_(W0[n]).add_(B.to(dev, non_blocking=True) @ A.to(dev, non_blocking=True))
        cur["fac"] = {n: (fac_cpu[n][0].to(dev), fac_cpu[n][1].to(dev)) for n in names}

    cache, gbuf = {}, {}

    def fwd_hook(name):
        def h(mod, inp, out):
            cache[name] = inp[0].detach()

            def bh(gout):
                d_ = gout.detach().float().reshape(-1, gout.shape[-1])
                a_ = cache[name].float().reshape(-1, cache[name].shape[-1])
                B, A = cur["fac"][name]
                for s in sides_of[name]:
                    g = (d_ @ B).T @ a_ if s == "A" else ((a_ @ A.T).T @ d_)
                    key = (name, s, cur["kind"])
                    if key in gbuf:
                        gbuf[key].add_(g)
                    else:
                        gbuf[key] = g
            out.register_hook(bh)
        return h

    handles = [mods[n].register_forward_hook(fwd_hook(n)) for n in names]
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, generator=torch.Generator().manual_seed(a.seed + a.share),
                    drop_last=True, collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    it = iter(dl)
    gen = torch.Generator(device=dev).manual_seed(a.seed + 7 + a.share)
    acc, zsum = {}, {}
    loss = {"raw": [0.0, 0], "bar": [0.0, 0]}

    def run_pass(mbs, kinds):
        for c0 in mbs:
            c = {k: v.to(dev) for k, v in c0.items()}
            labels = c.pop("labels")
            emb = model.get_input_embeddings()(c["input_ids"]).detach().requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hh = model.model(inputs_embeds=emb, attention_mask=c.get("attention_mask"),
                                 **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")}
                                 ).last_hidden_state[:, :-1]
            lb = labels[:, 1:]; m = lb != -100
            logits = model.lm_head(hh[m].float()).float()
            nt = int(m.sum())
            with torch.no_grad():
                pr = logits.softmax(-1); y = lb[m]
                lk = kinds[0]
                loss[lk][0] += -pr.gather(1, y[:, None])[:, 0].clamp_min(1e-30).log().sum().item(); loss[lk][1] += nt
                ys = torch.multinomial(pr, 1, generator=gen)[:, 0] if "fbar" in kinds else None
            for j, kind in enumerate(kinds):
                cur["kind"] = kind
                yy = ys if kind == "fbar" else y
                g = pr.clone(); g.scatter_add_(1, yy[:, None], -torch.ones_like(g[:, :1]))
                g.mul_(1.0 / (nt * a.accum))
                logits.backward(gradient=g, retain_graph=j < len(kinds) - 1)
                del g
            del logits, pr, hh, emb

    for bi in range(a.n_batches):
        gb = a.share * a.n_batches + bi
        mbs = [next(it) for _ in range(a.accum)]
        gbuf.clear()
        set_weights(its[gb % len(its)])
        run_pass(mbs, ("raw",))
        set_weights(bar)
        run_pass(mbs, ("bar", "fbar"))
        half = bi % 2
        for (n, s, kind), g in gbuf.items():
            Z = (g / r ** 0.5).double()
            key = (n, s, kind, half)
            M = Z.T @ Z
            if key in acc:
                acc[key].add_(M)
            else:
                acc[key] = M
            zs = zsum.get((n, s, kind)); zsum[(n, s, kind)] = Z.clone() if zs is None else zs.add_(Z)
        if bi % 5 == 0 or bi == a.n_batches - 1:
            print(f"batch {bi} {time.time() - t0:.0f}s loss raw {loss['raw'][0] / loss['raw'][1]:.4f} "
                  f"bar {loss['bar'][0] / loss['bar'][1]:.4f}", flush=True)
    for hd in handles:
        hd.remove()
    nh = [(a.n_batches + 1) // 2, a.n_batches // 2]
    for n in names:
        for s in sides_of[n]:
            L = int(re.search(r"layers\.(\d+)", n).group(1)); m = n.split(".")[-1]
            obj = {f"{kind}_h{h_}": (acc[(n, s, kind, h_)] / nh[h_]).cpu() for kind in KINDS for h_ in (0, 1)}
            obj.update({f"zsum_{kind}": zsum[(n, s, kind)].cpu() for kind in KINDS})
            obj.update(name=n, side=s, n_half=nh)
            torch.save(obj, os.path.join(a.tdir, f"L{L}_{m}_{s}.pt"))
    meta = {"args": vars(a), "steps": steps, "loss_raw": loss["raw"][0] / loss["raw"][1],
            "loss_bar": loss["bar"][0] / loss["bar"][1], "wall_s": time.time() - t0}
    json.dump(meta, open(os.path.join(a.tdir, "cf_meta.json"), "w"), indent=1)
    print("CF_OK", json.dumps({k: meta[k] for k in ("loss_raw", "loss_bar")}), f"wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
