"""Is the input covariance of each adapted matrix close to diagonal, or is its anisotropy in non-coordinate directions?

Per distinct input (q/k/v share one, gate/up another) of Llama-3.2-1B on packed training sequences, with
S = E[x x^T] (uncentered, as in input_weighted_norm.py) and Sc = S - mu mu^T (centered):
  pr_eig      (tr S)^2 / tr S^2 / d             eigenvalue participation ratio (coordinate-free)
  pr_diag     (sum S_jj)^2 / sum S_jj^2 / d     participation ratio of the diagonal (coordinate energies)
  diag_share  sum S_jj^2 / ||S||_F^2            share of the Frobenius norm on the diagonal (1 = diagonal)
  pr_corr     eigenvalue participation ratio of D^-1/2 S D^-1/2, D = diag(S): the anisotropy left after diagonal
              whitening (1 = a diagonal rescaling removes all of it)
  mean_share  ||mu||^2 / tr S                    share of the input energy in the mean
  top1_coord  largest squared entry of the top eigenvector of S (1 = the top direction is one coordinate)
  top1_mu_cos2  cos^2 between the top eigenvector of S and the mean mu (1 = the top direction is the mean)
  top2_eig_share  second eigenvalue of S over tr S
Each quantity is also given for Sc (suffix _c).
Usage: python scripts/analysis/input_cov_structure.py --out <json> [--n_seq 16]
"""
import argparse
import json
import os
import re
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

from lora_playground.data import PackingCollator


def structure(S):
    d = S.shape[0]
    S = S.double()
    ev, V = torch.linalg.eigh(S)
    dg = S.diagonal()
    Dm = dg.clamp_min(1e-30).rsqrt()
    C = Dm[:, None] * S * Dm[None, :]
    return dict(
        pr_eig=(ev.sum() ** 2 / (ev ** 2).sum() / d).item(),
        pr_diag=(dg.sum() ** 2 / (dg ** 2).sum() / d).item(),
        diag_share=((dg ** 2).sum() / (S ** 2).sum()).item(),
        pr_corr=(torch.trace(C) ** 2 / (C ** 2).sum() / d).item(),
        top1_coord=(V[:, -1] ** 2).max().item(),
        top1_eig_share=(ev[-1] / ev.sum()).item(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--n_seq", type=int, default=16)
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    mods = dict(model.named_modules())
    names = [n for n in mods if re.search(r"layers\.\d+\.(self_attn|mlp)\.(q|k|v|o|gate|up|down)_proj$", n)]
    KEY = {n: re.sub(r"\.(q|k|v)_proj$", ".qkv_in", re.sub(r"\.(gate|up)_proj$", ".gu_in", n)) for n in names}
    first = {}
    for n in names:
        first.setdefault(KEY[n], n)
    sig, mu, cnt = {}, {}, {"n": 0}

    def hook(key):
        def h(mod, inp, out):
            x = inp[0].detach()[0].float()
            sig[key] = sig.get(key, 0) + x.T @ x
            mu[key] = mu.get(key, 0) + x.sum(0)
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
    res = {"n_tokens": cnt["n"], "per_input": {}}
    for k in sig:
        S = sig[k] / cnt["n"]; m = mu[k] / cnt["n"]
        r = structure(S)
        r.update({f"{kk}_c": v for kk, v in structure(S - torch.outer(m, m)).items()})
        r["mean_share"] = (m @ m / torch.trace(S)).item()
        ev, V = torch.linalg.eigh(S.double())
        md = m.double()
        r["top1_mu_cos2"] = ((V[:, -1] @ md) ** 2 / (md @ md)).item()
        r["top2_eig_share"] = (ev[-2] / ev.sum()).item()
        r["d_in"] = S.shape[0]
        res["per_input"][k] = r
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"{cnt['n']} tokens, {time.time() - t0:.0f}s")
    cols = ["pr_eig", "pr_diag", "diag_share", "pr_corr", "top1_coord", "top1_eig_share", "mean_share",
            "top1_mu_cos2", "top2_eig_share",
            "pr_eig_c", "pr_corr_c", "diag_share_c"]
    print("type      " + " ".join(f"{c:>13s}" for c in cols))
    for typ in ["qkv_in", "o_proj", "gu_in", "down_proj"]:
        rows = [v for k, v in res["per_input"].items() if k.endswith(typ)]
        med = {c: sorted(r[c] for r in rows)[len(rows) // 2] for c in cols}
        print(f"{typ:9s} " + " ".join(f"{med[c]:13.4f}" for c in cols))


if __name__ == "__main__":
    main()
