"""Noise-driven flattening under a normalized step: is k * ||grad_theta ln tr H_theta||^2 constant along a run?
(docs/notes/sstar_rank_invariance.md §9.)

theta = all LoRA factors (A_i, B_i). tr H_theta is the trace of the Fisher (= Gauss-Newton) of the per-sequence loss in
theta, estimated without label sampling by a reparameterised probe: per target token t with softmax p_t,
    u_t = sqrt(p_t) * v_t - p_t (sqrt(p_t) . v_t),  v_t ~ N(0, I_vocab)   =>   E_v[u_t u_t^T] = diag(p_t) - p_t p_t^T,
    q = || J^T u ||^2 (J = d logits / d theta),   E_v q = sum_t tr(J_t^T (diag p_t - p_t p_t^T) J_t) = tr H_theta (one seq).
v does not depend on theta, so grad_theta q (double backward, through J and through u(p(theta))) is an unbiased estimate
of grad_theta tr H_theta. Two halves over DISJOINT sequences (and independent v), G1 and G2, give the unbiased
squared norm <G1, G2> of the population gradient (halves sharing sequences would keep each sequence's own gradient).

Prediction (normalized step of Euclidean size S, Damian et al. 2106.06530 Prop. 5 with eta_eff = S/||g||, Sigma ~ H):
    d ln tr H_theta / dk = -(S^2/2) ||grad ln tr H_theta||^2 ;  ln-T flattening  <=>  k ||grad ln tr H_theta||^2 = const.
Adapters: PEFT step dirs converted to {name}.A/.B safetensors (B already scaled: alpha = r). Attention runs eager
(the fused SDPA kernels have no double backward).
Usage: python scripts/analysis/flatten_drift.py --adapters r16_s500:<file>,... --out <json> [--n_seq 16] [--fd_check]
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


def check_probe_covariance():
    """E_v[u u^T] = diag(p) - p p^T on a toy softmax (guards the probe construction)."""
    g = torch.Generator().manual_seed(0)
    p = torch.softmax(torch.randn(7, generator=g, dtype=torch.float64), 0)
    v = torch.randn(400000, 7, generator=g, dtype=torch.float64)
    sp = p.sqrt()
    u = sp * v - p[None] * (v @ sp)[:, None]
    err = ((u.T @ u) / v.shape[0] - (torch.diag(p) - torch.outer(p, p))).abs().max().item()
    assert err < 5e-3, f"probe covariance off by {err}"
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--n_seq", type=int, default=16)
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--fd_check", action="store_true", help="finite-difference check of grad q on the first adapter")
    ap.add_argument("--fp32", action="store_true", help="no bf16 autocast (for the finite-difference check)")
    a = ap.parse_args()
    print("probe covariance max err", check_probe_covariance(), flush=True)
    dev = torch.device("cuda"); t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager").to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(0), drop_last=True,
                    collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    it = iter(dl)
    seqs = [next(it) for _ in range(a.n_seq)]
    lora = {}   # module name -> (B, A), leaf tensors with grad

    def hook(name):
        def h(mod, inp, out):
            B, A = lora[name]
            return out + (inp[0] @ A.T.to(inp[0].dtype)) @ B.T.to(inp[0].dtype)
        return h

    handles, out = [], {}
    for spec in a.adapters.split(","):
        tag, path = spec.split(":", 1)
        fac = load_factors(path, dev)
        if not handles:
            handles = [mods[n].register_forward_hook(hook(n)) for n in fac]
            names = list(fac)
        assert list(fac) == names, "adapters must cover the same matrices"
        for n in names:
            lora[n] = (fac[n][0].clone().requires_grad_(True), fac[n][1].clone().requires_grad_(True))
        params = [t for n in names for t in lora[n]]

        def q_and_grad(seed, seqs):
            """One probe draw over all sequences: q = sum_seq ||J^T u||^2 and its gradient; seed fixes v."""
            gen = torch.Generator(device=dev).manual_seed(seed)
            qs, grads = 0.0, [torch.zeros_like(t) for t in params]
            for b in seqs:
                c = {k: v.to(dev) for k, v in b.items()}
                labels = c.pop("labels")
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not a.fp32):
                    h = model.model(input_ids=c["input_ids"], attention_mask=c.get("attention_mask"),
                                    **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")}
                                    ).last_hidden_state[:, :-1]
                m = labels[:, 1:] != -100
                logits = model.lm_head(h[m].float()).float()
                pr = logits.softmax(-1); sp = pr.sqrt()
                v = torch.randn(pr.shape, generator=gen, device=dev)
                u = sp * v - pr * (sp * v).sum(-1, keepdim=True)
                g = torch.autograd.grad(logits, params, grad_outputs=u, create_graph=True)
                q = sum(x.square().sum() for x in g)
                gq = torch.autograd.grad(q, params)
                qs += q.item()
                for acc, x in zip(grads, gq):
                    acc += x
                del logits, pr, sp, v, u, g, q, gq, h
            return qs / len(seqs), [x / len(seqs) for x in grads]

        half = len(seqs) // 2
        qa, G1 = q_and_grad(1000, seqs[:half])
        qb, G2 = q_and_grad(2000, seqs[half:])
        trH = 0.5 * (qa + qb)
        g12 = sum((x * y).sum().item() for x, y in zip(G1, G2))
        g11 = sum(x.square().sum().item() for x in G1); g22 = sum(x.square().sum().item() for x in G2)
        theta2 = sum(t.detach().square().sum().item() for t in params)
        rec = {"trH_theta": trH, "trH_halves": [qa, qb], "grad_sq_unbiased": g12, "grad_sq_halves": [g11, g22],
               "cos_halves": g12 / (g11 * g22) ** 0.5, "grad_ln_sq": g12 / trH ** 2, "theta_sq": theta2}
        if a.fd_check and not out:
            d = [x / g11 ** 0.5 for x in G1]
            eps = 0.01 * qa / g11 ** 0.5   # moves ln q by ~0.01 along d
            with torch.no_grad():
                for t, dd in zip(params, d):
                    t += eps * dd
            qp, _ = q_and_grad(1000, seqs[:half])
            with torch.no_grad():
                for t, dd in zip(params, d):
                    t -= 2 * eps * dd
            qm, _ = q_and_grad(1000, seqs[:half])
            with torch.no_grad():
                for t, dd in zip(params, d):
                    t += eps * dd
            rec["fd_check"] = {"finite_diff": (qp - qm) / (2 * eps), "autograd": g11 ** 0.5}
            print("FD_CHECK finite-diff %.4g  autograd %.4g" % ((qp - qm) / (2 * eps), g11 ** 0.5), flush=True)
        out[tag] = rec
        print(tag, " ".join(f"{k}={v:.4g}" for k, v in rec.items() if isinstance(v, float)), f"{time.time() - t0:.0f}s",
              flush=True)
        del G1, G2
    for hd in handles:
        hd.remove()
    json.dump({"args": vars(a), "results": out}, open(a.out, "w"), indent=1)
    print("FLATTEN_DRIFT_OK", a.out)


if __name__ == "__main__":
    main()
