"""Curvature of the loss along the trained adapter, relative to random directions of the same size
(docs/notes/sstar_rank_invariance.md §9, origin of the sqrt(T) growth of the adapter norm).

At weights W = W0 + Delta (Delta = B A per adapted matrix), on the target positions of n_seq sequences:
  v^T H v = sum_t (J v)_t^T V_t (J v)_t,   V_t = diag(p_t) - p_t p_t^T    (Gauss-Newton curvature along v)
with J v the change of the logits along v, from the central difference (z(W + eps v) - z(W - eps v)) / (2 eps) in fp32.
  rho = Delta^T H Delta / mean_R R^T H R
R: a Gaussian direction rescaled to ||Delta_i||_F in every matrix i, so the denominator is the curvature of a random
direction with the same per-matrix size. rho << 1: the adapter lies in directions the loss barely feels (a random walk
in flat directions); rho >~ 1: it lies along curved directions.
With --strip_top k, also the "noise part" v = Delta minus its best rank-k approximation per matrix (the mean sits in
the top 1-4 directions), with h_noise = v^T H v / ||v||_F^2 per token, the curvature per unit squared norm along it,
and rho_noise against random directions with the noise part's per-matrix norm.
Usage: python scripts/analysis/curvature_along.py --adapters T1000_r256:<path>,... --out <json> [--n_seq 16] [--strip_top 4]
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling script, not a package: reuse its reader
from projected_snr import load_factors  # noqa: E402

from lora_playground.data import PackingCollator  # noqa: E402

N_RANDOM = 2
EPS = float(os.environ.get("CURV_EPS", "0.02"))   # step along a direction with the adapter's own norm; ||eps Delta||_F ~ 1 against ||W0||_F ~ 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--n_seq", type=int, default=16)
    ap.add_argument("--strip_top", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(0), drop_last=True,
                    collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    it = iter(dl)
    seqs = [next(it) for _ in range(a.n_seq)]
    base = None
    out = {}

    @torch.no_grad()
    def logits(c, m):
        h = model.model(input_ids=c["input_ids"], attention_mask=c.get("attention_mask"),
                        **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")}).last_hidden_state[:, :-1]
        return model.lm_head(h[m]).float()

    def set_w(delta, v, s):   # W0 + delta + s v
        for n in delta:
            w = base[n] + delta[n]
            if s:
                w = w + s * v[n]
            mods[n].weight.data.copy_(w)

    for spec in a.adapters.split(","):
        tag, path = spec.split(":", 1)
        fac = load_factors(path, dev)
        if base is None:
            base = {n: mods[n].weight.data.clone() for n in fac}
        delta = {n: (B @ A) for n, (B, A) in fac.items()}
        g = torch.Generator(device=dev).manual_seed(1)
        rand = []
        for _ in range(N_RANDOM):
            r = {}
            for n, d in delta.items():
                x = torch.randn(d.shape, generator=g, device=dev)
                r[n] = x * (d.norm() / x.norm())
            rand.append(r)
        # Same singular values as the adapter in every matrix, random singular vectors: separates the direction of the
        # adapter from the shape of its spectrum (a low-rank direction can sit on curved directions by being low-rank).
        spec = []
        for i in range(0 if a.strip_top else N_RANDOM):   # skipped with --strip_top to fit the extra directions in memory
            r = {}
            for n, (B, A) in fac.items():
                Rb = torch.linalg.qr(B.double())[1]; Ra = torch.linalg.qr(A.T.double())[1]
                S = torch.linalg.svdvals(Rb @ Ra.T).float()
                U = torch.linalg.qr(torch.randn(B.shape[0], S.numel(), generator=g, device=dev))[0]
                V = torch.linalg.qr(torch.randn(A.shape[1], S.numel(), generator=g, device=dev))[0]
                r[n] = (U * S) @ V.T
            spec.append(r)
        dirs = ([("adapter", delta)] + [(f"random{i}", r) for i, r in enumerate(rand)]
                + [(f"spectrum{i}", r) for i, r in enumerate(spec)])
        noise = None
        if a.strip_top:
            noise = {}
            for n, (B, A) in fac.items():
                Qb, Rb = torch.linalg.qr(B.double()); Qa, Ra = torch.linalg.qr(A.T.double())
                U, S, Vh = torch.linalg.svd(Rb @ Ra.T)
                k = a.strip_top
                top = ((Qb @ U[:, :k]) * S[:k]) @ (Qa @ Vh[:k].T).T
                noise[n] = (delta[n].double() - top).float()
            dirs.append(("noise", noise))
            for i in range(N_RANDOM):
                r = {}
                for n, d in noise.items():
                    x = torch.randn(d.shape, generator=g, device=dev)
                    r[n] = x * (d.norm() / x.norm())
                dirs.append((f"randnoise{i}", r))
        acc = {k: 0.0 for k, _ in dirs}; ntok = 0
        for b in seqs:
            c = {k: v.to(dev) for k, v in b.items()}
            labels = c.pop("labels"); m = (labels[:, 1:] != -100)
            set_w(delta, None, 0)
            p = logits(c, m).softmax(-1)
            ntok += p.shape[0]
            for k, v in dirs:
                set_w(delta, v, EPS); zp = logits(c, m)
                set_w(delta, v, -EPS); zm = logits(c, m)
                jv = (zp - zm) / (2 * EPS)
                acc[k] += ((p * jv.square()).sum(1) - (p * jv).sum(1).square()).sum().item()
                del zp, zm, jv
            del p
        set_w(delta, None, 0)
        rnd = sum(acc[f"random{i}"] for i in range(N_RANDOM)) / N_RANDOM
        norm2 = sum(d.square().sum().item() for d in delta.values())
        out[tag] = {"adapter_vHv_per_token": acc["adapter"] / ntok, "random_vHv_per_token": rnd / ntok,
                    "random_spread": [acc[f"random{i}"] / ntok for i in range(N_RANDOM)],
                    "rho": acc["adapter"] / rnd, "delta_fro": norm2 ** 0.5, "tokens": ntok,
                    "rho_same_spectrum": (acc["adapter"] / (sum(acc[f"spectrum{i}"] for i in range(N_RANDOM)) / N_RANDOM)
                                          if spec else None)}
        if noise is not None:
            nn2 = sum(d.square().sum().item() for d in noise.values())
            rn = sum(acc[f"randnoise{i}"] for i in range(N_RANDOM)) / N_RANDOM
            out[tag].update(noise_fro=nn2 ** 0.5, h_noise=acc["noise"] / ntok / nn2, h_adapter=acc["adapter"] / ntok / norm2,
                            h_random_noise_norm=rn / ntok / nn2, rho_noise=acc["noise"] / rn, strip_top=a.strip_top)
            print(f"{tag}: noise part ||v||_F {nn2 ** 0.5:.1f}  h_noise {out[tag]['h_noise']:.4g}  "
                  f"h_adapter {out[tag]['h_adapter']:.4g}  rho_noise {out[tag]['rho_noise']:.3f}", flush=True)
        print(f"{tag}: ||Delta||_F {norm2 ** 0.5:.1f}  rho = {out[tag]['rho']:.4f}  "
              f"rho vs same-spectrum random {out[tag]['rho_same_spectrum']}  (adapter {out[tag]['adapter_vHv_per_token']:.4g}, random {out[tag]['random_vHv_per_token']:.4g} per token)  "
              f"{time.time() - t0:.0f}s", flush=True)
        del dirs, rand, spec, noise, delta
        torch.cuda.empty_cache()
    json.dump({"args": vars(a), "EPS": EPS, "N_RANDOM": N_RANDOM, "results": out}, open(a.out, "w"), indent=1)
    print("CURV_ALONG_OK", a.out)


if __name__ == "__main__":
    main()
