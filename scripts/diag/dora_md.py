"""DoRA's weight-decomposition analysis (arXiv 2402.09353, Eq. 3-4) of a LoRA run's merged weights.

For each adapted matrix W = W0 + (alpha/r) B A (PyTorch layout out x in), DoRA's columns are the k = d_in columns
w_n of the d_out x d_in matrix. Per matrix, at one checkpoint:
    dM = mean_n | ||w_n|| - ||w0_n|| |            (Eq. 3, magnitude change)
    dD = mean_n (1 - cos(w_n, w0_n))               (Eq. 4, direction change)
plus rel_dM = mean_n | ||w_n|| - ||w0_n|| | / ||w0_n|| (scale-free, for comparing modules).
Base weights are read from the model's safetensors in the HF cache; the adapter from a checkpoint's adapter/ dir.

    python scripts/diag/dora_md.py --adapter <ckpt>/adapter [--adapter ...] --out <json>
"""
import argparse
import glob
import json
import os
import re

import torch
from safetensors import safe_open


def base_tensors(model_name):
    root = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub",
                        "models--" + model_name.replace("/", "--"), "snapshots")
    files = sorted(glob.glob(os.path.join(root, "*", "*.safetensors")))
    if not files:
        raise SystemExit(f"no safetensors under {root}")
    out = {}
    for f in files:
        with safe_open(f, "pt") as h:
            for k in h.keys():
                out[k] = (f, k)
    return out


def score(adapter_dir, base_idx, dev):
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]
    rows = []
    with safe_open(os.path.join(adapter_dir, "adapter_model.safetensors"), "pt") as h:
        keys = [k for k in h.keys() if k.endswith("lora_A.weight")]
        for ka in sorted(keys):
            kb = ka.replace("lora_A", "lora_B")
            m = re.search(r"layers\.(\d+)\.(\w+)\.(\w+_proj)\.lora_A", ka)
            L, mod = int(m.group(1)), m.group(3)
            wkey = f"model.layers.{L}.{m.group(2)}.{mod}.weight"
            f, k = base_idx[wkey]
            with safe_open(f, "pt") as hb:
                W0 = hb.get_tensor(k).to(dev, torch.float32)
            A = h.get_tensor(ka).to(dev, torch.float32)
            B = h.get_tensor(kb).to(dev, torch.float32)
            W = W0 + scale * (B @ A)
            n0, n1 = W0.norm(dim=0), W.norm(dim=0)            # column norms (over d_out), one per input feature
            cos = (W * W0).sum(0) / (n0 * n1).clamp_min(1e-30)
            rows.append(dict(layer=L, module=mod, dM=(n1 - n0).abs().mean().item(),
                             rel_dM=((n1 - n0).abs() / n0.clamp_min(1e-30)).mean().item(),
                             dD=(1 - cos).mean().item(), rel_update=(scale * (B @ A)).norm().item() / W0.norm().item()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", action="append", required=True)
    ap.add_argument("--model_name", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx = base_tensors(a.model_name)
    res = {}
    for ad in a.adapter:
        rows = score(ad, idx, dev)
        res[ad] = rows
        print(ad)
        print(f"{'module':>10} {'dD med':>10} {'rel_dM med':>11} {'rel_dM/dD':>10} {'|BA|/|W0|':>10}")
        for mod in sorted({r["module"] for r in rows}):
            rr = [r for r in rows if r["module"] == mod]
            med = lambda x: sorted(x)[len(x) // 2]
            dD, rM = med([r["dD"] for r in rr]), med([r["rel_dM"] for r in rr])
            print(f"{mod:>10} {dD:10.2e} {rM:11.2e} {rM / dD:10.2f} {med([r['rel_update'] for r in rr]):10.3f}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
