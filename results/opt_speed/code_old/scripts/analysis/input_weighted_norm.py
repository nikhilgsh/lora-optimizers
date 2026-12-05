"""Is the rank-free step size the Frobenius norm or the input-weighted norm? (docs/notes/sstar_rank_invariance.md §12.)

Per adapted matrix i with input covariance Sigma_i = E[x x^T] (base model, packed training sequences) and an update
dW (a saved adapter B A, or the difference of two adapters saved along one run), the input-weighted norm is
  S_x^2 = tr(dW Sigma_i dW^T)     (mean square change of the layer output),
and its ratio to what an isotropic input of the same energy would give,
  rho_i = tr(dW Sigma_i dW^T) / (||dW||_F^2 tr(Sigma_i) / d_in).
rho = 1 when Sigma_i is proportional to I or dW is spread evenly over input directions. If the Frobenius S* is
rank-free, the input-weighted S* is rank-free exactly when rho does not depend on rank.
Also reported: the participation ratio of Sigma_i, (tr Sigma)^2 / tr Sigma^2, over d_in (1 for Sigma prop. to I).
Usage: python scripts/analysis/input_weighted_norm.py --adapters r16:<path>,... [--runs r16:<dir with step*/>,...] --out <json>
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling scripts, not a package: reuse their readers
from projected_snr import load_factors  # noqa: E402

from lora_playground.data import PackingCollator  # noqa: E402


def peft_factors(path, dev):
    """{module name: (B, A)} from a PEFT adapter_model.safetensors (increment_correlation.py layout), scaling folded in."""
    from safetensors.torch import load_file
    sd = load_file(path)
    cfgp = os.path.join(os.path.dirname(path), "adapter_config.json")
    cfg = json.load(open(cfgp)) if os.path.exists(cfgp) else {}
    out = {}
    for k, v in sd.items():
        m = re.match(r"(?:base_model\.model\.)?(.*)\.lora_A(?:\.default)?\.weight$", k)
        if m:
            B = sd[k.replace("lora_A", "lora_B")].to(dev, torch.float32)
            scale = cfg.get("lora_alpha", B.shape[1]) / B.shape[1]
            out[m.group(1)] = (scale * B, v.to(dev, torch.float32))
    assert out, path
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", default="")
    ap.add_argument("--runs", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--n_seq", type=int, default=16)
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    mods = dict(model.named_modules())
    sig, cnt = {}, {"n": 0}
    # q/k/v share one input and gate/up another: one covariance per input, looked up through KEY
    names = [n for n in mods if re.search(r"layers\.\d+\.(self_attn|mlp)\.(q|k|v|o|gate|up|down)_proj$", n)]
    KEY = {n: re.sub(r"\.(q|k|v)_proj$", ".qkv_in", re.sub(r"\.(gate|up)_proj$", ".gu_in", n)) for n in names}
    first = {}
    for n in names:
        first.setdefault(KEY[n], n)

    def hook(key):
        def h(mod, inp, out):
            x = inp[0].detach()[0].float()
            sig[key] = sig.get(key, 0) + x.T @ x
        return h

    hs = [mods[n].register_forward_hook(hook(k)) for k, n in first.items()]
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(0), drop_last=True,
                    collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    it = iter(dl)
    with torch.no_grad():
        for _ in range(a.n_seq):
            b = next(it)
            model(input_ids=b["input_ids"].to(dev)); cnt["n"] += b["input_ids"].shape[1]
    for h in hs:
        h.remove()
    for n in sig:
        sig[n] /= cnt["n"]
    pr = {k: (torch.trace(S) ** 2 / (S * S).sum() / S.shape[0]).item() for k, S in sig.items()}
    print(f"input covariance from {cnt['n']} tokens ({time.time() - t0:.0f}s); participation ratio / d_in: "
          f"median {sorted(pr.values())[len(pr) // 2]:.4f} min {min(pr.values()):.4f} max {max(pr.values()):.4f}", flush=True)

    def stats(dW):
        out = {}
        for n, M in dW.items():
            S = sig[KEY[n]]
            num = ((M @ S) * M).sum().item(); fro = (M * M).sum().item()
            out[n] = dict(sx2=num, fro2=fro, iso=fro * torch.trace(S).item() / S.shape[0])
        return out

    res = dict(participation_over_din=pr, adapters={}, increments={})
    for spec in filter(None, a.adapters.split(",")):
        tag, path = spec.split(":", 1)
        f = load_factors(path, dev)
        res["adapters"][tag] = stats({n: B @ A for n, (B, A) in f.items()})
    for spec in filter(None, a.runs.split(",")):
        tag, d = spec.split(":", 1)
        steps = sorted(int(re.search(r"step(\d+)$", p).group(1)) for p in glob.glob(os.path.join(d, "step*")))
        prev = None; res["increments"][tag] = {}
        for s in steps:
            f = peft_factors(os.path.join(d, f"step{s}", "adapter_model.safetensors"), dev)
            W = {n: B @ A for n, (B, A) in f.items()}
            if prev is not None:
                res["increments"][tag][s] = stats({n: W[n] - prev[n] for n in W})
            prev = W
    json.dump(res, open(a.out, "w"))
    print(f"INPUT_WEIGHTED_NORM_OK {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
