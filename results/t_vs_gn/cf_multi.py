"""Whole-network projections of several step directions at one weight point (cf_pair.py's estimator), plus held-out
one-step loss changes.
At the weights of --at (all 112 adapters merged), for directions u_i = (factors of adapter_i) - (factors of base_i)
(base = a checkpoint dir, adapter = a save_adapter file), per B16 training batch and (module, factor):
  s_true(u) = g_b·u (true targets), s_fish(u) = g_b·u (targets drawn once from p) -- cf_pair.py's projections.
With --heldout N: on N batches of the EVAL split, the token-mean loss at the --at weights and at --at + u_i for the
directions whose base is the --at checkpoint (the one-step loss change of applying that step there), paired by batch.
usage: python cf_multi.py --at <ckpt> --dir name:<base ckpt>:<adapter> [...] --out <pt> [--n_batches 40] [--fish]
       [--heldout 40]"""
import argparse
import os
import sys
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

sys.path.insert(0, "/mnt/home/nghosh/lora/scripts/analysis")   # sibling analysis script, not a package: its reader
from projected_snr import load_factors  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: t_vs_gn.py's PEFT reader
from t_vs_gn import adapter_factors  # noqa: E402

from lora_playground.checkpoint import read_checkpoint  # noqa: E402
from lora_playground.data import PackingCollator, PadToMaxCollator  # noqa: E402


def ckfac(path):
    return {n: (B.float(), A.float()) for n, (B, A) in adapter_factors(read_checkpoint(path, adapter_in_memory=True)["adapter"]).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--at", required=True)
    ap.add_argument("--dir", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--n_batches", type=int, default=40)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--fish", action="store_true")
    ap.add_argument("--heldout", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True     # the direction projections only
    w0 = ckfac(a.at); mods_all = sorted(w0); M = len(mods_all); assert M == 112
    names, dirs, local = [], [], []
    base_cache = {os.path.realpath(a.at): w0}
    for spec in a.dir:
        nm, base, adp = spec.split(":")
        key = os.path.realpath(base)
        if key not in base_cache:
            base_cache[key] = ckfac(base)
        b = base_cache[key]; w1 = load_factors(adp, "cpu")
        dirs.append({n: (w1[n][0] - b[n][0], w1[n][1] - b[n][1]) for n in mods_all})
        names.append(nm); local.append(key == os.path.realpath(a.at))
        print(nm, "‖Δ‖_F", sum(x.square().sum() + y.square().sum() for x, y in dirs[-1].values()).sqrt().item(), "local", local[-1], flush=True)
    U = len(dirs)
    dB = {n: torch.stack([d[n][0] for d in dirs]).to(dev) for n in mods_all}
    dA = {n: torch.stack([d[n][1] for d in dirs]).to(dev) for n in mods_all}
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    W0 = {}
    for n in mods_all:
        W0[n] = mods[n].weight.data.clone()
        mods[n].weight.data.add_(w0[n][0].to(dev) @ w0[n][1].to(dev))
    barg = {n: (w0[n][0].to(dev), w0[n][1].to(dev)) for n in mods_all}
    midx = {n: i for i, n in enumerate(mods_all)}
    kinds = ("true", "fish") if a.fish else ("true",)
    S = {k: torch.zeros(a.n_batches, U, M, 2, dtype=torch.float64, device=dev) for k in kinds}
    cur = {"b": 0, "kind": "true", "on": True}
    cache = {}

    def fwd_hook(name):
        def h(mod, inp, out):
            if not cur["on"]:
                return
            cache[name] = inp[0].detach()

            def bh(gout):
                d_ = gout.detach().float().reshape(-1, gout.shape[-1])
                a_ = cache[name].float().reshape(-1, inp[0].shape[-1])
                B, A = barg[name]
                sA = torch.einsum("nr,unr->u", d_ @ B, torch.einsum("nd,urd->unr", a_, dA[name]))
                sB = torch.einsum("unr,nr->u", torch.einsum("no,uor->unr", d_, dB[name]), a_ @ A.T)
                S[cur["kind"]][cur["b"], :, midx[name], 0] += sA.double()
                S[cur["kind"]][cur["b"], :, midx[name], 1] += sB.double()
            out.register_hook(bh)
        return h

    handles = [mods[n].register_forward_hook(fwd_hook(n)) for n in mods_all]
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, generator=torch.Generator().manual_seed(a.seed),
                    drop_last=True, collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    it = iter(dl)
    gen = torch.Generator(device=dev).manual_seed(a.seed + 7)
    kappa = torch.zeros(a.n_batches, dtype=torch.float64)

    def body(c, emb):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model.model(inputs_embeds=emb, attention_mask=c.get("attention_mask"),
                               **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")}).last_hidden_state[:, :-1]

    for bi in range(a.n_batches):
        cur["b"] = bi
        for _ in range(a.accum):
            c = {kk: v.to(dev) for kk, v in next(it).items()}
            labels = c.pop("labels")
            emb = model.get_input_embeddings()(c["input_ids"]).detach().requires_grad_(True)
            hh = body(c, emb)
            lb = labels[:, 1:]; m = lb != -100
            lg = model.lm_head(hh[m].float()).float()
            y = lb[m]; nt = y.numel(); kappa[bi] += 1.0 / (16 * nt)
            with torch.no_grad():
                pr = lg.softmax(-1)
                ys = torch.multinomial(pr, 1, generator=gen)[:, 0] if a.fish else None
            for j, kind in enumerate(kinds):
                cur["kind"] = kind
                yy = y if kind == "true" else ys
                g = pr.clone(); g.scatter_add_(1, yy[:, None], -torch.ones_like(g[:, :1])); g.mul_(1.0 / (nt * a.accum))
                lg.backward(gradient=g, retain_graph=j < len(kinds) - 1)
                del g
            del lg, pr, hh, emb
        if bi % 10 == 0 or bi == a.n_batches - 1:
            print(f"batch {bi} {time.time() - t0:.0f}s", flush=True)
    for hd in handles:
        hd.remove()
    out = {"S_true": S["true"].cpu(), "kappa": kappa, "mods": mods_all, "names": names, "local": local, "args": vars(a)}
    if a.fish:
        out["S_fish"] = S["fish"].cpu()
    if a.heldout:
        cur["on"] = False
        ev = load_from_disk(os.path.join(a.data_dir, "eval"))
        de = DataLoader(ev, batch_size=a.batch, shuffle=True, generator=torch.Generator().manual_seed(a.seed + 1),
                        drop_last=True, collate_fn=PadToMaxCollator(seq_length=a.seq, pad_token_id=128001))
        ie = iter(de)     # the eval split is unpacked: train.py's eval collator (pad id irrelevant: labels mask it)
        mbs = [{kk: v.to(dev) for kk, v in next(ie).items()} for _ in range(a.heldout)]
        sel = [i for i in range(U) if local[i]]
        LV = torch.zeros(a.heldout, 1 + len(sel), dtype=torch.float64)

        @torch.no_grad()
        def losses(col):
            for bi, c in enumerate(mbs):
                c2 = dict(c); labels = c2.pop("labels")
                emb = model.get_input_embeddings()(c2["input_ids"])
                hh = body(c2, emb)
                lb = labels[:, 1:]; m = lb != -100
                lg = model.lm_head(hh[m].float()).float()
                LV[bi, col] = torch.nn.functional.cross_entropy(lg, lb[m]).item()

        losses(0)
        for j, i in enumerate(sel):
            for n in mods_all:                                    # w + u_i: (B + dB)(A + dA)
                B, A = barg[n]
                mods[n].weight.data.copy_(W0[n]).add_((B + dB[n][i]) @ (A + dA[n][i]))
            losses(1 + j)
            for n in mods_all:
                B, A = barg[n]
                mods[n].weight.data.copy_(W0[n]).add_(B @ A)
        out["heldout"] = {"names": [names[i] for i in sel], "L": LV}
        d = LV[:, 1:] - LV[:, :1]
        print("HELDOUT dL mean " + " ".join(f"{names[i]}: {d[:, j].mean().item():+.3e} (se {d[:, j].std().item() / a.heldout ** 0.5:.1e})"
                                          for j, i in enumerate(sel)), flush=True)
    torch.save(out, a.out)
    print("CF_MULTI_OK", a.out, f"wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
