"""[cf_steps.py, from cf_pair.py] Directions = the 40 applied steps Δ_t = w_{t+1} - w_t, t = 400..439 (w_400 = the
checkpoint, w_401..w_440 the continuation's saved iterates); same projections and estimators as cf_pair.py.
cf_pair.py's description follows.
Paired step test: whole-network first-order decrease and GN quadratic of the step-401 update under two d-side rules.

w0 = the step-400 checkpoint's factors (all 112 adapters merged). Directions u_rule = w401_rule - w0, rule in
{phi, cand} (dstep.sh: the production step from the same state and batch; cand = oiD zeroed, so the step's d-side
D^-1/2 is polon's damped diagonal `_rdinv(Q/P)`, same U, K, ℓ). On B16 batches at w0, per (module, factor):
  s_true(u) = g_b·u with the true targets  -> first-order -ḡ·u = -mean_b Σ s_true
  s_fish(u) = g_b·u with targets drawn once from p  -> uᵀHu = mean_b (Σ s_fish)² / κ_b   (cf_dir.py's estimator)
The projection formulas are cf_dir.py's: g_A·u_A = Σ_t (δ_t B)·(a_t u_Aᵀ), g_B·u_B = Σ_t (δ_t u_B)·(a_t Aᵀ).
usage: python cf_pair.py --ckpt <ckpt dir> --phi <adapter_step401> --cand <adapter_step401> --out <pt> --n_batches 40
"""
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
from lora_playground.data import PackingCollator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--iter_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--n_batches", type=int, default=40)
    ap.add_argument("--seed", type=int, default=31)
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True     # the direction projections only
    w0 = {n: (B.float(), A.float()) for n, (B, A) in adapter_factors(read_checkpoint(a.ckpt, adapter_in_memory=True)["adapter"]).items()}
    mods_all = sorted(w0); M = len(mods_all); assert M == 112
    import glob, re
    paths = sorted(glob.glob(os.path.join(a.iter_dir, "adapter_step*.safetensors")),
                   key=lambda p: int(re.search(r"step(\d+)", p).group(1)))
    assert [int(re.search(r"step(\d+)", p).group(1)) for p in paths] == list(range(401, 441))
    seq = [w0] + [load_factors(p, "cpu") for p in paths]
    dirs = [{n: (seq[t + 1][n][0] - seq[t][n][0], seq[t + 1][n][1] - seq[t][n][1]) for n in mods_all} for t in range(40)]
    del seq
    rules = [f"step{401 + t}" for t in range(40)]
    U = len(dirs)
    dB = {n: torch.stack([d[n][0] for d in dirs]).to(dev) for n in mods_all}
    dA = {n: torch.stack([d[n][1] for d in dirs]).to(dev) for n in mods_all}
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    for n in mods_all:
        mods[n].weight.data.add_(w0[n][0].to(dev) @ w0[n][1].to(dev))
    barg = {n: (w0[n][0].to(dev), w0[n][1].to(dev)) for n in mods_all}
    midx = {n: i for i, n in enumerate(mods_all)}
    S = {k: torch.zeros(a.n_batches, U, M, 2, dtype=torch.float64, device=dev) for k in ("true", "fish")}
    cur = {"b": 0, "kind": "true"}
    cache = {}

    def fwd_hook(name):
        def h(mod, inp, out):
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
    for bi in range(a.n_batches):
        cur["b"] = bi
        for _ in range(a.accum):
            c = {kk: v.to(dev) for kk, v in next(it).items()}
            labels = c.pop("labels")
            emb = model.get_input_embeddings()(c["input_ids"]).detach().requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hh = model.model(inputs_embeds=emb, attention_mask=c.get("attention_mask"),
                                 **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")}
                                 ).last_hidden_state[:, :-1]
            lb = labels[:, 1:]; m = lb != -100
            lg = model.lm_head(hh[m].float()).float()
            y = lb[m]; nt = y.numel(); kappa[bi] += 1.0 / (16 * nt)
            with torch.no_grad():
                pr = lg.softmax(-1)
                ys = torch.multinomial(pr, 1, generator=gen)[:, 0]
            for j, (kind, yy) in enumerate((("true", y), ("fish", ys))):
                cur["kind"] = kind
                g = pr.clone(); g.scatter_add_(1, yy[:, None], -torch.ones_like(g[:, :1])); g.mul_(1.0 / (nt * a.accum))
                lg.backward(gradient=g, retain_graph=j == 0)
                del g
            del lg, pr, hh, emb
        if bi % 5 == 0 or bi == a.n_batches - 1:
            print(f"batch {bi} {time.time() - t0:.0f}s", flush=True)
    for hd in handles:
        hd.remove()
    torch.save({"S_true": S["true"].cpu(), "S_fish": S["fish"].cpu(), "kappa": kappa, "mods": mods_all,
                "rules": rules, "args": vars(a)}, a.out)
    print("CF_PAIR_OK", a.out, f"wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
