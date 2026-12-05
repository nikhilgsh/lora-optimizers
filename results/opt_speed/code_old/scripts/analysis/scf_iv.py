"""Test (SCF-iv) of the noise-penalty lemma (/mnt/home/nghosh/scikb/docs/proofs/sstar.md): along each eigen-direction v_k
of a matrix's output-side noise covariance C_i = E[xi xi^T], is the noise energy n_k = v_k^T C v_k proportional to the
curvature h_k = v_k^T H v_k, with one constant c for all k and all adapters?

Per packed sequence s and matrix W_i, G_s = sum_t delta_t a_t^T (delta_t = dlogit-gradient p_t - e_y backpropagated to
W_i's output, a_t its input), the same per-token normalisation for both labels:
    C = Cov_s[G_s G_s^T]  with y = the true targets          (centred on the half-sample mean gradient)
    H = E_s E_{y~p}[G_s G_s^T]  with y drawn from the model   (output-side Fisher = Gauss-Newton block; mean zero in y)
Directions v_k: eigenvectors of the BASE-model C. They are estimated on one half of the sequences and n_k, h_k are read
on the other half (both swaps averaged), so the selection of v_k does not bias n_k upward. The same base v_k are used
at every adapter; the adapter's own C eigenvectors give a second read ("own").
Fit per (matrix, state): OLS of ln n_k on ln h_k over the top K_FIT base directions with n_k, h_k > 0 (slope 1 and
small residual scatter = proportionality), and ln c = mean(ln n_k - ln h_k).
Usage: python scripts/analysis/scf_iv.py --adapters r16:<path>,r256:<path> --out results/noise_spectrum/scf_iv.json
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling scripts, not a package: reuse their reader
from projected_snr import load_factors  # noqa: E402

from lora_playground.data import PackingCollator  # noqa: E402

MATRICES = ["model.layers.1.mlp.down_proj", "model.layers.3.self_attn.v_proj", "model.layers.7.self_attn.v_proj",
            "model.layers.6.self_attn.o_proj"]
K_FIT = 200


def fit(n, h):
    ok = (n > 0) & (h > 0)
    x, y = h[ok].log(), n[ok].log()
    if x.numel() < 3:
        return dict(n_used=int(ok.sum()))
    xm, ym = x.mean(), y.mean()
    slope = ((x - xm) * (y - ym)).sum() / (x - xm).square().sum()
    res = y - ym - slope * (x - xm)
    d = y - x
    return dict(n_used=int(ok.sum()), slope=slope.item(), resid_sd=res.std().item(), r2=1 - (res.var() / y.var()).item(),
                ln_c=d.mean().item(), ln_c_sd=d.std().item(), ln_h_range=(x.max() - x.min()).item(),
                spearman=torch.corrcoef(torch.stack([x.argsort().argsort().float(), y.argsort().argsort().float()]))[0, 1].item())


def cv_read(Ua, Ub, Ma, Mb, K):
    """1/2 (u^a' M_b u^a + u^b' M_a u^b) over the top K directions."""
    return 0.5 * (((Ua[:, :K].T @ Mb) * Ua[:, :K].T).sum(1) + ((Ub[:, :K].T @ Ma) * Ub[:, :K].T).sum(1))


def top_eig(M):
    e, U = torch.linalg.eigh(M.double())
    return U.flip(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--n_seq", type=int, default=512)
    ap.add_argument("--acc_dir", required=True, help="per-state accumulators <tag>.pt are saved/loaded here")
    ap.add_argument("--run", default="", help="comma list of state tags to accumulate this call (default all); the "
                    "analysis runs once every state's <tag>.pt exists, so states can be split across short calls")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda"); t0 = time.time()
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    base_w = {n: mods[n].weight.data.clone() for n in mods if n.startswith("model.layers.") and hasattr(mods[n], "weight")
              and mods[n].weight.dim() == 2}
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(1), drop_last=True,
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
    states = [("base", "none")] + [tuple(s.split(":", 1)) for s in a.adapters.split(",")]
    run = set(a.run.split(",")) if a.run else {t for t, _ in states}
    os.makedirs(a.acc_dir, exist_ok=True)
    acc, losses = {}, {}
    for tag, path in states:
        if tag not in run:
            continue
        for n, w in base_w.items():
            mods[n].weight.data.copy_(w)
        if path != "none":
            fac = load_factors(path, dev)
            for n in fac:
                mods[n].weight.data.copy_(base_w[n] + fac[n][0] @ fac[n][1])
        z = lambda n: torch.zeros(mods[n].weight.shape[0], mods[n].weight.shape[0], device=dev, dtype=torch.float64)
        A = {n: dict(C=[z(n), z(n)], H=[z(n), z(n)], g=[torch.zeros_like(mods[n].weight, dtype=torch.float64)
                                                        for _ in range(2)]) for n in MATRICES}
        cnt, ls, ntok = [0, 0], 0.0, 0
        for s, b in enumerate(seqs):
            half = s % 2
            c = {k: v.to(dev) for k, v in b.items()}
            labels = c.pop("labels")
            emb = model.get_input_embeddings()(c["input_ids"]).detach().requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hdn = model.model(inputs_embeds=emb, attention_mask=c.get("attention_mask"),
                                  **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")}).last_hidden_state[:, :-1]
            lb = labels[:, 1:]; m = lb != -100
            logits = model.lm_head(hdn[m].float()).float()
            with torch.no_grad():
                pr = logits.softmax(-1); y = lb[m]
                ls += -pr.gather(1, y[:, None])[:, 0].clamp_min(1e-30).log().sum().item(); ntok += y.numel()
                ys = [("C", y), ("H", torch.multinomial(pr, 1)[:, 0])]
            for j, (kind, yy) in enumerate(ys):
                g = pr.clone(); g.scatter_add_(1, yy[:, None], -torch.ones_like(g[:, :1]))   # p - onehot(yy)
                logits.backward(gradient=g, retain_graph=j == 0)
                for n in MATRICES:
                    G = cache[n]["d"].T @ cache[n]["a"]
                    A[n][kind][half].add_((G @ G.T).double())
                    if kind == "C":
                        A[n]["g"][half].add_(G.double())
                del g
            cnt[half] += 1
            del logits, pr, hdn
            if (s + 1) % 64 == 0:
                print(f"{tag} seq {s + 1} {time.time() - t0:.0f}s loss {ls / ntok:.4f}", flush=True)
        for n in MATRICES:
            for hf in range(2):
                gb = A[n]["g"][hf] / cnt[hf]
                A[n]["C"][hf] = (A[n]["C"][hf] - cnt[hf] * gb @ gb.T) / (cnt[hf] - 1)
                A[n]["H"][hf] = A[n]["H"][hf] / cnt[hf]
            del A[n]["g"]
        torch.save({"A": {n: {k: [x.cpu() for x in v] for k, v in A[n].items()} for n in A}, "loss": ls / ntok,
                    "cnt": cnt, "n_seq": a.n_seq, "path": path}, os.path.join(a.acc_dir, f"{tag}.pt"))
        print(f"{tag} done loss {ls / ntok:.4f} {time.time() - t0:.0f}s", flush=True)
    for hd in handles:
        hd.remove()
    for tag, path in states:
        f = os.path.join(a.acc_dir, f"{tag}.pt")
        if not os.path.exists(f):
            print("waiting for state", tag, "- analysis skipped", flush=True)
            return
        d = torch.load(f)
        assert d["n_seq"] == a.n_seq and d["path"] == path, (tag, d["n_seq"], d["path"])
        acc[tag] = {n: {k: [x.to(dev) for x in v] for k, v in d["A"][n].items()} for n in MATRICES}
        losses[tag], cnt = d["loss"], d["cnt"]
    out = {"args": vars(a), "K_FIT": K_FIT, "halves": cnt, "loss": losses, "matrices": {}}
    for n in MATRICES:
        Ua, Ub = top_eig(acc["base"][n]["C"][0]), top_eig(acc["base"][n]["C"][1])
        K = min(K_FIT, Ua.shape[0])
        row = {}
        for tag, _ in states:
            Ca, Cb = acc[tag][n]["C"]; Ha, Hb = acc[tag][n]["H"]
            nk, hk = cv_read(Ua, Ub, Ca, Cb, K), cv_read(Ua, Ub, Ha, Hb, K)
            r = dict(base_dirs=fit(nk, hk), n_k=nk.tolist(), h_k=hk.tolist(),
                     trC=(0.5 * (Ca + Cb)).trace().item(), trH=(0.5 * (Ha + Hb)).trace().item())
            for kk in (30, 100):
                r[f"base_dirs_top{kk}"] = fit(nk[:kk], hk[:kk])
            if tag != "base":
                Oa, Ob = top_eig(Ca), top_eig(Cb)
                r["own_dirs"] = fit(cv_read(Oa, Ob, Ca, Cb, K), cv_read(Oa, Ob, Ha, Hb, K))
            row[tag] = r
            f = r["base_dirs"]
            print(f"{n.replace('model.layers.', 'L'):24s} {tag:5s} slope {f.get('slope', float('nan')):.3f} "
                  f"resid_sd {f.get('resid_sd', float('nan')):.3f} ln_c {f.get('ln_c', float('nan')):+.3f} "
                  f"used {f['n_used']}/{K}  trC/trH {r['trC'] / r['trH']:.3f}", flush=True)
        out["matrices"][n] = row
    json.dump(out, open(a.out, "w"))
    print("SCF_IV_OK", a.out, f"wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
