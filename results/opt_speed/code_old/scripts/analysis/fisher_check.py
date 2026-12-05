"""Is the gradient noise the Fisher (= Gauss-Newton curvature)? (docs/notes/sstar_rank_invariance.md §9.)

At each adapter, on the same sequences, per adapted matrix i:
  N_emp  = E_seq ||sum_t delta_t a_t^T||_F^2 with the true targets       (the measured noise energy, up to 1/n)
  N_fish = the same with targets sampled from the model, y_t ~ p_t       (= tr of the per-sequence Fisher of W_i,
                                                                          = tr of the Gauss-Newton curvature of W_i)
and per token E||p_t - y_t||^2 (true targets) against E(1 - ||p_t||^2) (= its expectation under y ~ p).
The empirical Fisher equals the Fisher when the model is calibrated; then N is curvature and r[N] = r[tr GN].
With an adapter (B, A) loaded, also the factor-space Fisher traces under y ~ p (Damian et al. 2106.06530 Prop. 5:
noise with covariance ~ H drifts the factors down tr H_theta):  fA = E_seq ||B^T G||_F^2,  fB = E_seq ||G A^T||_F^2,
G = sum_t delta_t a_t^T.  Tags may carry a suffix (r16_s500); the rank exponent is fitted only over tags of the form r<int>.
K_SAMPLES label draws per sequence. Usage: python scripts/analysis/fisher_check.py --adapters r16:<path>,... --out <json>
"""
import argparse
import json
import math
import os
import sys
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling scripts, not a package: reuse their readers
from noise_factors import MATRICES  # noqa: E402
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
    ap.add_argument("--n_seq", type=int, default=32)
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
    cache = {}

    def fwd_hook(name):
        def h(mod, inp, out):
            cache[name] = {"a": inp[0].detach()[0].float()}
            out.register_hook(lambda g: cache[name].__setitem__("d", g.detach()[0].float()))
        return h

    handles = [mods[n].register_forward_hook(fwd_hook(n)) for n in MATRICES]
    base, out = None, {}
    for spec in a.adapters.split(","):
        tag, path = spec.split(":", 1)
        if path == "none":   # the base model: restore the original weights (needs an adapter earlier in the list)
            assert base is not None, "list an adapter before base:none"
            for n in base:
                mods[n].weight.data.copy_(base[n])
        else:
            fac = load_factors(path, dev)
            if base is None:
                base = {n: mods[n].weight.data.clone() for n in fac}
            for n in fac:
                mods[n].weight.data.copy_(base[n] + fac[n][0] @ fac[n][1])
        acc = {n: dict(emp=0.0, fish=0.0, d2_emp=0.0, d2_fish=0.0, fA=0.0, fB=0.0) for n in MATRICES}
        cur = None if path == "none" else fac
        tok = dict(e2=0.0, unc=0.0, loss=0.0, n=0)
        for b in seqs:
            c = {k: v.to(dev) for k, v in b.items()}
            labels = c.pop("labels")
            emb = model.get_input_embeddings()(c["input_ids"]).detach().requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.model(inputs_embeds=emb, attention_mask=c.get("attention_mask"),
                                **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")}).last_hidden_state[:, :-1]
            lb = labels[:, 1:]; m = lb != -100
            logits = model.lm_head(h[m].float()).float()
            with torch.no_grad():
                pr = logits.softmax(-1); y = lb[m]
                py = pr.gather(1, y[:, None])[:, 0]; p2 = pr.square().sum(1)
                tok["e2"] += (p2 - 2 * py + 1).sum().item(); tok["unc"] += (1 - p2).sum().item()
                tok["loss"] += -py.clamp_min(1e-30).log().sum().item(); tok["n"] += y.numel()
                grads = [("emp", y)] + [("fish", torch.multinomial(pr, 1)[:, 0]) for _ in range(K_SAMPLES)]
            for j, (kind, yy) in enumerate(grads):
                g = pr.clone(); g.scatter_add_(1, yy[:, None], -torch.ones_like(g[:, :1]))      # p - onehot(yy)
                logits.backward(gradient=g, retain_graph=j < len(grads) - 1)
                w = 1.0 if kind == "emp" else 1.0 / K_SAMPLES
                for n in MATRICES:
                    A_, D_ = cache[n]["a"], cache[n]["d"]
                    acc[n][kind] += w * ((D_ @ D_.T) * (A_ @ A_.T)).sum().item()
                    acc[n]["d2_" + kind] += w * D_.square().sum().item()
                    if kind == "fish" and cur is not None:   # B^T G = (D B)^T A_,  G A^T = D^T (A_ A^T)
                        Bf, Af = cur[n]
                        acc[n]["fA"] += w * ((D_ @ Bf).T @ A_).square().sum().item()
                        acc[n]["fB"] += w * (D_.T @ (A_ @ Af.T)).square().sum().item()
                del g
            del logits, pr, h
        ns = len(seqs)
        out[tag] = {"tokens": {"E_e2": tok["e2"] / tok["n"], "E_uncertainty": tok["unc"] / tok["n"], "loss": tok["loss"] / tok["n"]},
                    "matrices": {n: {"N_emp": v["emp"] / ns, "N_fisher": v["fish"] / ns,
                                     "d2_emp": v["d2_emp"] / ns, "d2_fisher": v["d2_fish"] / ns,
                                     "fA_fisher": v["fA"] / ns, "fB_fisher": v["fB"] / ns} for n, v in acc.items()}}
        t = out[tag]["tokens"]
        print(tag, f"E||p-y||^2 {t['E_e2']:.4f}  E(1-||p||^2) {t['E_uncertainty']:.4f}  loss {t['loss']:.4f} |",
              " ".join(f"{n.split('layers.')[1][:12]}:{v['N_emp'] / v['N_fisher']:.3f}" for n, v in out[tag]["matrices"].items()),
              f"{time.time() - t0:.0f}s", flush=True)
    for hd in handles:
        hd.remove()
    if "base" in out:
        for t in out:
            if t != "base":
                print(f"{t}: ln trH(adapter) - ln trH(base) per matrix: " + " ".join(
                    f"{n.split('layers.')[1][:10]}:{math.log(out[t]['matrices'][n]['N_fisher'] / out['base']['matrices'][n]['N_fisher']):+.3f}"
                    for n in MATRICES))
    tags = [t for t in out if t[0] == "r" and t[1:].isdigit()]; lr_ = [math.log(int(t[1:])) for t in tags]

    def slope(ys):
        mx, my = sum(lr_) / len(lr_), sum(ys) / len(ys)
        return sum((x - mx) * (y - my) for x, y in zip(lr_, ys)) / sum((x - mx) ** 2 for x in lr_)

    if len(tags) < 2:   # one rank (plus base): no rank exponent, but keep the per-adapter results
        json.dump({"args": vars(a), "K_SAMPLES": K_SAMPLES, "results": out}, open(a.out, "w"), indent=1)
        print("FISHER_CHECK_OK", a.out)
        return
    for q in ("E_e2", "E_uncertainty", "loss"):
        print(f"rank exponent {q}: {slope([math.log(out[t]['tokens'][q]) for t in tags]):+.3f}")
    for n in MATRICES:
        print("%-34s rank exponent N_emp %+.3f  N_fisher %+.3f  (ratio emp/fisher %s)" % (
            n.replace("model.layers.", "L"), slope([math.log(out[t]["matrices"][n]["N_emp"]) for t in tags]),
            slope([math.log(out[t]["matrices"][n]["N_fisher"]) for t in tags]),
            " ".join(f"{out[t]['matrices'][n]['N_emp'] / out[t]['matrices'][n]['N_fisher']:.2f}" for t in tags)))
    json.dump({"args": vars(a), "K_SAMPLES": K_SAMPLES, "results": out}, open(a.out, "w"), indent=1)
    print("FISHER_CHECK_OK", a.out)


if __name__ == "__main__":
    main()
