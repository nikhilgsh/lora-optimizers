"""Effective dimension D of the weight-space gradient noise on the output side of chosen adapted matrices, at one
adapter's weights (docs/notes/sstar_rank_invariance.md Appendix D.2, the B^T g block).

For matrix i the output-side noise covariance is C_i = E[xi_i xi_i^T] (d_out x d_out), and
    D_i = (tr C_i)^2 / tr(C_i^2),
the participation ratio of its eigenvalues. Per draw d the dense gradient G_d (computed as in mean_path_snr.py) is
sketched on the input side, Y_d = G_d R / sqrt(k) with a fixed Gaussian R (d_in x k), which keeps E[Y Y^T] = C + mean
part in expectation over R. With Xi_d = Y_d - mean(Y), the unbiased pair estimators over draws d != e give
    tr C   = mean_d ||Xi_d||^2 (n/(n-1) corrected),   tr C^2 = mean_{d != e} ||Xi_d^T Xi_e||_F^2,
and also the factor-side prediction: the participation ratio of B^T C B (r x r), which is the d_sigma of the B^T g
block, from the same sketches. Output JSON per matrix: D, d_sigma_factor, r, d_out.

With --sample_labels the targets are drawn from the model, so C is the Fisher of the same matrix (its D is compared
with the noise D to test whether the noise covariance is proportional to the Fisher as a matrix, not only in trace).
Usage: python scripts/analysis/noise_dim.py --adapter <safetensors> --out <json> [--n_draws 256 --k 256] [--sample_labels]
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

DEFAULT_MATRICES = ["model.layers.1.mlp.down_proj", "model.layers.7.self_attn.v_proj", "model.layers.9.self_attn.v_proj",
                    "model.layers.6.self_attn.o_proj", "model.layers.3.self_attn.v_proj", "model.layers.8.mlp.down_proj",
                    "model.layers.4.mlp.gate_proj", "model.layers.12.self_attn.q_proj"]


def pr_pairs(X):
    """(tr C, tr C^2) unbiased from per-draw centred sketches X (n x d_out x k)."""
    n = X.shape[0]
    Xc = X - X.mean(0, keepdim=True)
    Xc = Xc.double()
    trC = (Xc.square().sum() / (n - 1)).item()
    # sum_{a != b} ||Xi_a^T Xi_b||_F^2 = ||sum_a Xi_a Xi_a^T||_F^2 - sum_a ||Xi_a^T Xi_a||_F^2
    M = torch.einsum("aik,ajk->ij", Xc, Xc)
    diag = torch.einsum("aik,ail->akl", Xc, Xc).square().sum().item()
    trC2 = ((M.square().sum().item() - diag) / (n * (n - 1)))
    return trC, trC2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--n_draws", type=int, default=256)
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--matrices", default=",".join(DEFAULT_MATRICES))
    ap.add_argument("--sample_labels", action="store_true",
                    help="targets drawn from the model, y ~ p: the covariance is then the Fisher (Gauss-Newton), not the noise")
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules()); body = model.model
    fac = load_factors(a.adapter, dev)
    names = sorted(fac)
    want = [m for m in a.matrices.split(",") if m in fac]
    assert want, f"none of {a.matrices} in adapter"
    W = {n: mods[n].weight.data + fac[n][0] @ fac[n][1] for n in names}
    g = torch.Generator(device="cpu").manual_seed(1234)
    R = {n: (torch.randn(W[n].shape[1], a.k, generator=g) / a.k ** 0.5).to(dev) for n in want}
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, generator=torch.Generator().manual_seed(a.seed),
                    drop_last=True, collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    it = iter(dl)
    Y = {n: [] for n in want}
    gs_cuda = torch.Generator(device=dev).manual_seed(a.seed + 7)
    for d in range(a.n_draws):
        leaves = {n: W[n].clone().requires_grad_(True) for n in names}
        params = {n[len("model."):] + ".weight": leaves[n] for n in names}
        bs = [next(it) for _ in range(a.accum)]
        tot = {n: None for n in want}
        for b in bs:
            n_tok = int((b["labels"][:, 1:] != -100).sum())
            for i in range(b["input_ids"].shape[0]):
                c = {kk: v[i:i + 1].to(dev) for kk, v in b.items()}
                labels = c.pop("labels")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = functional_call(body, params, args=(), kwargs=c).last_hidden_state[:, :-1]
                    lb = labels[:, 1:]; m = lb != -100
                    logits = model.lm_head(h[m]).float()
                    y = lb[m]
                    if a.sample_labels:
                        y = torch.multinomial(torch.softmax(logits.detach(), -1), 1, generator=gs_cuda).squeeze(1)
                    l = torch.nn.functional.cross_entropy(logits, y, reduction="sum")
                gs = torch.autograd.grad(l, [leaves[n] for n in want])
                for n, gr in zip(want, gs):
                    gr = gr.float() / (n_tok * len(bs))
                    tot[n] = gr if tot[n] is None else tot[n] + gr
        for n in want:
            Y[n].append((tot[n] @ R[n]).cpu())
        if d % 32 == 0:
            print(f"draw {d} {time.time() - t0:.0f}s", flush=True)
    rows = []
    for n in want:
        X = torch.stack(Y[n])                                   # n x d_out x k
        trC, trC2 = pr_pairs(X)
        B = fac[n][0].double().cpu()                            # d_out x r
        XB = torch.matmul(B.T, X.double())                      # n x r x k: sketch of B^T xi
        trF, trF2 = pr_pairs(XB)
        rows.append({"name": n, "d_out": W[n].shape[0], "d_in": W[n].shape[1], "r": B.shape[1],
                     "trC": trC, "trC2": trC2, "D": trC ** 2 / trC2,
                     "d_sigma_factor": trF ** 2 / trF2,
                     "d_sigma_random_prediction": B.shape[1] * (trC ** 2 / trC2) / (B.shape[1] + trC ** 2 / trC2)})
        print(rows[-1], flush=True)
    json.dump({"args": vars(a), "rows": rows}, open(a.out, "w"), indent=1)
    print("NOISE_DIM_OK", a.out, f"wall {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
