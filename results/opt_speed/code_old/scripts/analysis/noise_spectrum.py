"""Eigenvalue spectrum of the output-side gradient-noise covariance C_i = E[xi_i xi_i^T] at the BASE model (no adapter),
for every adapted matrix of Llama-3.2-1B (docs: /mnt/home/nghosh/scikb/docs/notes_noise_penalty.md).

Per packed sequence s (seq 2048, same data/pipeline as mean_path_snr.py / noise_dim.py) the dense gradient G_s of the
sequence's mean token loss w.r.t. each target weight W_i (d_out x d_in) is formed, and C_i is accumulated EXACTLY (no
sketch) as sum_s G_s G_s^T, separately on two disjoint halves of the sequences, together with sum_s G_s for centring:
    C_h = (sum_{s in h} G_s G_s^T - n_h gbar_h gbar_h^T) / (n_h - 1),   gbar_h = mean over half h.
Output per matrix:
    trC                         tr of the full-sample C (unbiased)
    trC2_cross                  tr(C_a C_b), unbiased for tr C^2 (independent halves)
    D                           trC^2 / trC2_cross, the participation ratio
    eig_in[k]                   eigenvalues of the full-sample C (in-sample, biased spread), top K_SAVE
    eig_cv[k]                   cross-validated: 1/2 (u_k^a' C_b u_k^a + u_k^b' C_a u_k^b), u^h eigvecs of C_h;
                                unbiased for the curvature along eigvecs estimated on the other half (a lower bound in
                                the Ky Fan sense on the top-k sums), top K_SAVE
    n_resolved                  number of leading k with eig_cv[k] >= 0.5 * (in-sample half eigenvalue)
Scale: per-sequence covariance of the mean-token-loss gradient; only ratios (Phi, D, shares) are used downstream.
Usage: python scripts/analysis/noise_spectrum.py --out results/noise_spectrum/base_spectra.json [--n_seq 1024]
"""
import argparse
import json
import os
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

from lora_playground.data import PackingCollator

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
K_SAVE = 768


def spectrum_rows(name, Ca, Cb, gsa, gsb, n_a, n_b):
    """Centre each half-sample second moment on its own mean (so the halves stay independent), return the row."""
    ga, gb = gsa / n_a, gsb / n_b
    Ca = (Ca - n_a * ga @ ga.T) / (n_a - 1)
    Cb = (Cb - n_b * gb @ gb.T) / (n_b - 1)
    C = 0.5 * (Ca + Cb)
    gbar = (gsa + gsb) / (n_a + n_b)
    trC = C.trace().item()
    trC2_cross = (Ca * Cb).sum().item()
    ea, Ua = torch.linalg.eigh(Ca)
    eb, Ub = torch.linalg.eigh(Cb)
    ea, Ua, eb, Ub = ea.flip(0), Ua.flip(1), eb.flip(0), Ub.flip(1)
    K = min(K_SAVE, C.shape[0])
    cv = 0.5 * (((Ua[:, :K].T @ Cb) * Ua[:, :K].T).sum(1) + ((Ub[:, :K].T @ Ca) * Ub[:, :K].T).sum(1))
    half_in = 0.5 * (ea[:K] + eb[:K])
    ok = (cv >= 0.5 * half_in).cpu().tolist()
    n_res = next((k for k, v in enumerate(ok) if not v), K)
    e_in = torch.linalg.eigvalsh(C).flip(0)[:K]
    return dict(name=name, d_out=C.shape[0], trC=trC, trC2_cross=trC2_cross, D=trC ** 2 / trC2_cross,
                trC2_insample=(C * C).sum().item(), mean_energy=(gbar.square().sum()).item(),
                n_resolved=n_res, eig_in=e_in.cpu().tolist(), eig_cv=cv.cpu().tolist(), eig_half_in=half_in.cpu().tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--n_seq", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", default="", help="comma list of layer ids (default all)")
    ap.add_argument("--only", default="", help="comma list of module-name suffixes, e.g. 1.mlp.down_proj (default all)")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda"); t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    layers = set(int(x) for x in a.layers.split(",")) if a.layers else None
    for p in model.parameters():
        p.requires_grad_(False)
    params = {}
    for n, mod in model.named_modules():
        only_ok = not a.only or any(n.endswith("layers." + o) for o in a.only.split(","))
        if n.split(".")[-1] in TARGETS and (layers is None or int(n.split(".")[2]) in layers) and only_ok:
            params[n] = mod.weight.requires_grad_(True)
    names = sorted(params)
    acc = {n: [torch.zeros(params[n].shape[0], params[n].shape[0], device=dev) for _ in range(2)] for n in names}
    gsum = {n: [torch.zeros_like(params[n]) for _ in range(2)] for n in names}
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(a.seed), drop_last=True,
                    collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    s, counts, losses = 0, [0, 0], []
    for b in dl:
        for i in range(b["input_ids"].shape[0]):
            if s >= a.n_seq:
                break
            c = {k: v[i:i + 1].to(dev) for k, v in b.items()}
            labels = c.pop("labels")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.model(**c).last_hidden_state[:, :-1]
                lb = labels[:, 1:]; m = lb != -100
                l = torch.nn.functional.cross_entropy(model.lm_head(h[m]).float(), lb[m])
            gs = torch.autograd.grad(l, [params[n] for n in names])
            half = s % 2
            for n, g in zip(names, gs):
                g = g.float()
                acc[n][half].addmm_(g, g.T)
                gsum[n][half].add_(g)
            counts[half] += 1; losses.append(l.item()); s += 1
            if s % 64 == 0:
                print(f"seq {s} {time.time() - t0:.0f}s loss {sum(losses[-64:]) / 64:.4f}", flush=True)
        if s >= a.n_seq:
            break
    rows = []
    for n in names:
        rows.append(spectrum_rows(n, acc[n][0], acc[n][1], gsum[n][0], gsum[n][1], counts[0], counts[1]))
        del acc[n], gsum[n]
        r = rows[-1]
        print(f"{n:40s} trC {r['trC']:.3e} D {r['D']:.1f} resolved {r['n_resolved']}", flush=True)
    json.dump({"args": vars(a), "n_seq": s, "halves": counts, "mean_loss": sum(losses) / len(losses), "rows": rows},
              open(a.out, "w"))
    print("NOISE_SPECTRUM_OK", a.out, f"wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
