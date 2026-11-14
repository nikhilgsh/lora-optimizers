"""Curvature at the top of the network: is the matrix-shared fall of tr H_i already in the Fisher at the final hidden state?
(docs/notes/sstar_rank_invariance.md §9.)

Per target token t, with labels sampled from the model, y ~ p_t (K_SAMPLES draws), and e = p_t - onehot(y):
  V_pre  = E ||d logits/d h_pre ^T e||^2    h_pre  = residual stream entering the final RMSNorm
  V_post = E ||W_U^T e||^2                  h_post = output of the final RMSNorm (the lm_head input)
  unc    = 1 - ||p_t||^2,  loss,  rms(h_pre).
V_pre is the per-token Fisher trace at h_pre; every tr H_i reaches the logits through it. V_post / unc is the
embedding-space spread of the predictive distribution per unit of uncertainty.
Same sequences as fisher_check.py (shuffle seed 0). Usage: python scripts/analysis/top_curv.py --adapters r16:<file>,...,base:none --out <json>
"""
import argparse
import json
import os
import sys
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling scripts, not a package: reuse their reader
from projected_snr import load_factors  # noqa: E402

from lora_playground.data import PackingCollator  # noqa: E402

K_SAMPLES = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--n_seq", type=int, default=64)
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(0), drop_last=True,
                    collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    it = iter(dl)
    seqs = [next(it) for _ in range(a.n_seq)]
    norm = model.model.norm
    cap = {}

    def pre_hook(mod, args):          # make h_pre a leaf so its gradient is available
        x = args[0].detach().float().requires_grad_(True)
        cap["pre"] = x
        return (x,)

    def post_hook(mod, args, out):    # make h_post a leaf too (lm_head is applied by hand below)
        y = out.detach().requires_grad_(True)
        cap["post_src"] = out
        cap["post"] = y
        return y

    norm.register_forward_pre_hook(pre_hook)
    norm.register_forward_hook(post_hook)
    base = None; out = {}
    for spec in a.adapters.split(","):
        tag, path = spec.split(":", 1)
        if path == "none":
            assert base is not None, "list an adapter before base:none"
            for n in base:
                mods[n].weight.data.copy_(base[n])
        else:
            fac = load_factors(path, dev)
            if base is None:
                base = {n: mods[n].weight.data.clone() for n in fac}
            for n in fac:
                mods[n].weight.data.copy_(base[n] + fac[n][0] @ fac[n][1])
        acc = dict(v_pre=0.0, v_post=0.0, unc=0.0, loss=0.0, rms2=0.0, n=0)
        for b in seqs:
            c = {k: v.to(dev) for k, v in b.items()}
            labels = c.pop("labels")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                model.model(input_ids=c["input_ids"], attention_mask=c.get("attention_mask"),
                            **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")})
            m = (labels[:, 1:] != -100)[0]
            hpre = cap["pre"][0, :-1][m].detach().requires_grad_(True)        # (n_tok, d) target positions
            with torch.enable_grad():
                hp = hpre
                hn = norm.weight * (hp * torch.rsqrt(hp.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon))
                hn_leaf = hn.detach().requires_grad_(True)
                logits = model.lm_head(hn_leaf).float()
                with torch.no_grad():
                    pr = logits.softmax(-1); y = labels[0, 1:][m]
                    acc["unc"] += (1 - pr.square().sum(1)).sum().item()
                    acc["loss"] += -pr.gather(1, y[:, None])[:, 0].clamp_min(1e-30).log().sum().item()
                    acc["rms2"] += hp.detach().pow(2).mean(-1).sum().item(); acc["n"] += y.numel()
                for j in range(K_SAMPLES):
                    yy = torch.multinomial(pr, 1)[:, 0]
                    e = pr.clone(); e.scatter_add_(1, yy[:, None], -torch.ones_like(e[:, :1]))
                    gpost, = torch.autograd.grad(logits, hn_leaf, grad_outputs=e, retain_graph=True)
                    gpre, = torch.autograd.grad(hn, hp, grad_outputs=gpost, retain_graph=True)
                    acc["v_post"] += gpost.square().sum().item() / K_SAMPLES
                    acc["v_pre"] += gpre.square().sum().item() / K_SAMPLES
            del logits, pr, hpre, hn, hn_leaf, cap["pre"], cap["post"], cap["post_src"]
        n = acc.pop("n")
        out[tag] = {k: v / n for k, v in acc.items()}
        print(tag, " ".join(f"{k}={v:.5g}" for k, v in out[tag].items()), f"{time.time() - t0:.0f}s", flush=True)
    json.dump({"args": vars(a), "K_SAMPLES": K_SAMPLES, "results": out}, open(a.out, "w"), indent=1)
    print("TOP_CURV_OK", a.out)


if __name__ == "__main__":
    main()
