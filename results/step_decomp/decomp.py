"""Step decomposition along a saved continuation: which reference point / order makes the linearized step match the
measured per-step loss change?

Setting: the candidate's run lin_cand_lr0.12 (llama32 openmath r256 B16), resumed at its step-250 checkpoint for 40
steps with per-step adapters saved (iter250: plain; iter250_l1: --lowrank_track_level_one; results/t_vs_gn/level_cont.sh).
w_0 = the checkpoint's adapter, w_k = adapter_step{250+k}, k = 1..40; w = all 112 LoRA factor pairs (A, B), flattened
as one vector (alpha/r = 1, merged weight W0 + B A).

L(w) = (1/50) sum_b sum_{j<4} CE_tokmean(microbatch b,j) / 4: the training loss of one B16 step (4 microbatches x 4
sequences, token-mean CE / accum, as jfun_accum.py), averaged over the SAME 50 batches as the existing shares (seed 1,
results/t_vs_gn/jfun_accum.py's DataLoader). Forward in bf16 autocast over fp32 weights, CE in fp32. g(w) = its gradient
in factor space: gA = B^T gW, gB = gW A^T with gW the merged weight's gradient.

Per step t = 0..39, Delta_t = w_{t+1} - w_t:
  dL_t = L(w_{t+1}) - L(w_t)                                    measured
  a_t  = <g(wbar), Delta_t>, wbar = mean of w_1..w_40             the fixed reference (as bar250_s1)
  b_t  = <g(w_t), Delta_t>                                       first order at the iterate
  c_t  = <(g(w_t) + g(w_{t+1}))/2, Delta_t>                       trapezoid: exact to second order, c - b = (1/2) D^T H D
                                                                 up to third order
  d_t  = <g(wbar_t), Delta_t>, wbar_t = mean of w_s, |s - t| <= 5 (truncated at 0, 40)
         d_t is formed two ways: d_win_t = mean_{s in window} <g(w_s), Delta_t> (equals <g(wbar_t), Delta_t> up to
         (1/2) grad^3 L[Sigma_t] since the window's deviations from wbar_t average to zero), and exactly at the
         --smooth_exact indices (one extra gradient pass each) to check that approximation.
Everything is saved as the matrix M[s, t] = <g(w_s), Delta_t>, the vector <g(wbar), Delta_t>, and the exact smoothed
products, plus L at every point, so all columns come from one set of passes.

usage (one unit per GPU):
  python results/step_decomp/decomp.py --ckpt <F>/ckpt250 --iter_dir <F>/iter250 --out results/step_decomp/iter250.pt
  python results/step_decomp/decomp.py ... --analyze results/step_decomp/iter250.pt     # tables only
with F = /mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as Fn

HALF = 5


def load_iterates(ckpt, iter_dir):
    from lora_playground.checkpoint import read_checkpoint
    sys.path.insert(0, "/mnt/home/nghosh/lora/results/t_vs_gn")         # sibling result script, not a package
    from jfun_accum import adapter_factors
    from safetensors.torch import load as st_load

    def load_factors(path):
        """projected_snr.load_factors' key mapping, reading the file in one sequential read: safetensors' mmap
        load_file pulls tensors at ~8 MB/s from Ceph, a plain read at ~300 MB/s."""
        with open(path, "rb") as fh:
            sd = st_load(fh.read())
        return {re.sub(r"^.*?base_model\.model\.", "", k[:-2]).replace("[default]", ""):
                (sd[k[:-2] + ".B"].float(), sd[k].float()) for k in sd if k.endswith(".A")}
    ck = read_checkpoint(ckpt, adapter_in_memory=True)
    cmd = ck["meta"]["cfg_snapshot"]["command"]
    r = int(re.search(r"--lora_r (\d+)", cmd).group(1)); alpha = int(re.search(r"--lora_alpha (\d+)", cmd).group(1))
    assert alpha == r, (alpha, r)
    st = ck["meta"]["step"]
    pts = [adapter_factors(ck["adapter"])]
    ips = [os.path.join(iter_dir, f"adapter_step{st + k}.safetensors") for k in range(1, 41)]
    assert all(os.path.exists(p) for p in ips), iter_dir
    pts += [load_factors(p) for p in ips]
    names = sorted(pts[0])
    assert len(names) == 112 and all(sorted(p) == names for p in pts)
    return st, names, pts


def flat(f, names):
    return torch.cat([t.reshape(-1) for n in names for t in f[n]])       # (B, A) per module


def mean_fac(pts, idx, names):
    return {n: tuple(sum(pts[i][n][j] for i in idx) / len(idx) for j in (0, 1)) for n in names}


def window(t, n=41):
    return list(range(max(0, t - HALF), min(n - 1, t + HALF) + 1))


def run(a):
    from datasets import load_from_disk
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM
    from lora_playground.data import PackingCollator
    dev = torch.device("cuda"); t0 = time.time()
    st, names, pts = load_iterates(a.ckpt, a.iter_dir)
    D = torch.stack([flat(pts[t + 1], names) - flat(pts[t], names) for t in range(40)]).to(dev)    # 40 x N fp32
    N = D.shape[1]
    print(f"step {st}: 41 points, N = {N} factor params, |Delta_t| mean {D.norm(dim=1).mean().item():.3e}", flush=True)
    evals = [("w", k, pts[k]) for k in range(41)] + [("wbar", -1, mean_fac(pts, range(1, 41), names))]
    evals += [("smooth", t, mean_fac(pts, window(t), names)) for t in a.smooth_exact]
    if a.max_points:
        evals = evals[:a.max_points]

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    W0 = {n: mods[n].weight.data.clone() for n in names}
    for n in names:
        mods[n].weight.requires_grad_(True)
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, generator=torch.Generator().manual_seed(a.seed),
                    drop_last=True, collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    it = iter(dl)
    micro = [next(it) for _ in range(a.n_batches * a.accum)]         # the same microbatches for every point
    print(f"model + data loaded {time.time() - t0:.0f}s", flush=True)

    res = dict(step=st, N=N, kind=[], idx=[], L=[], L_tok=[], gnorm=[], gD=[], D_norm=D.norm(dim=1).cpu())
    if os.path.exists(a.out) and not a.max_points:                # resume: skip points already done
        res = torch.load(a.out)
    done = set(zip(res["kind"], res["idx"]))
    for kind, idx, fac in evals:
        if (kind, idx) in done:
            continue
        tp = time.time()
        with torch.no_grad():
            for n in names:
                B, A = fac[n]
                mods[n].weight.data.copy_(W0[n] + B.to(dev) @ A.to(dev))
                mods[n].weight.grad = None
        Lsum = 0.0; ce_tok = 0.0; ntok = 0
        for c in micro:
            c = {k: v.to(dev) for k, v in c.items()}
            labels = c.pop("labels")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.model(input_ids=c["input_ids"], attention_mask=c.get("attention_mask"),
                                **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")}
                                ).last_hidden_state[:, :-1]
            lb = labels[:, 1:]; m = lb != -100
            logits = model.lm_head(h[m].float()).float()
            ce = Fn.cross_entropy(logits, lb[m], reduction="sum")
            nt = int(m.sum())
            loss = ce / (nt * a.accum * a.n_batches)
            loss.backward()
            Lsum += loss.item(); ce_tok += ce.item(); ntok += nt
            del logits, h, ce, loss
        with torch.no_grad():
            g = torch.cat([t.reshape(-1) for n in names for t in
                           ((mods[n].weight.grad @ fac[n][1].to(dev).T), (fac[n][0].to(dev).T @ mods[n].weight.grad))])
            assert g.numel() == N
            gD = (D @ g).cpu()
        res["kind"].append(kind); res["idx"].append(idx); res["L"].append(Lsum); res["L_tok"].append(ce_tok / ntok)
        res["gnorm"].append(g.norm().item()); res["gD"].append(gD)
        torch.save(res, a.out + ".tmp"); os.replace(a.out + ".tmp", a.out)
        print(f"PASS {kind} {idx}: L {Lsum:.7f} (token-weighted {ce_tok / ntok:.7f}) |g| {g.norm().item():.4e} "
              f"wall {time.time() - tp:.0f}s total {time.time() - t0:.0f}s", flush=True)
        del g
    print("DECOMP_PASSES_OK", len(res["kind"]), flush=True)


def trend(y):
    x = np.arange(len(y), dtype=float)
    s, i = np.polyfit(x, y, 1)
    return i, i + s * (len(y) - 1), s


def analyze(path):
    res = torch.load(path)
    key = {(k, i): j for j, (k, i) in enumerate(zip(res["kind"], res["idx"]))}
    assert all(("w", k) in key for k in range(41)) and ("wbar", -1) in key, "missing passes"
    L = np.array([res["L"][key[("w", k)]] for k in range(41)])
    M = np.stack([res["gD"][key[("w", s)]].double().numpy() for s in range(41)])          # M[s, t]
    dL = np.diff(L)
    col = {"dL": dL,
           "a": res["gD"][key[("wbar", -1)]].double().numpy(),
           "b": np.array([M[t, t] for t in range(40)]),
           "c": np.array([(M[t, t] + M[t + 1, t]) / 2 for t in range(40)]),
           "e": np.array([M[t + 1, t] for t in range(40)]),           # first order at the step's end point
           "d_win": np.array([M[window(t), t].mean() for t in range(40)])}
    out = {"step": res["step"], "N": res["N"], "L_w0": L[0], "L_w40": L[-1],
           "L_wbar": res["L"][key[("wbar", -1)]], "L_tok_wbar": res["L_tok"][key[("wbar", -1)]],
           "gnorm_w": [res["gnorm"][key[("w", k)]] for k in range(41)], "gnorm_wbar": res["gnorm"][key[("wbar", -1)]]}
    sm = sorted(i for k, i in key if k == "smooth")
    out["d_exact"] = {t: res["gD"][key[("smooth", t)]][t].item() for t in sm}
    out["d_win_at_exact"] = {t: col["d_win"][t] for t in sm}
    rows = {}
    for k, y in col.items():
        i0, i1, s = trend(y)
        rows[k] = dict(sum=y.sum(), corr=np.corrcoef(y, dL)[0, 1] if k != "dL" else 1.0, fit_t0=i0, fit_t39=i1,
                       slope=s, resid_rms_vs_dL=np.sqrt(np.mean((y - dL) ** 2)) if k != "dL" else 0.0)
    out["rows"] = rows
    out["second_order_sum"] = (col["c"] - col["b"]).sum()
    out["ref_shift_sum"] = (col["b"] - col["a"]).sum()
    out["trap_err_rms"] = np.sqrt(np.mean((col["c"] - dL) ** 2)); out["dL_rms"] = np.sqrt(np.mean(dL ** 2))
    out["per_step"] = {k: v.tolist() for k, v in col.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt"); ap.add_argument("--iter_dir"); ap.add_argument("--out")
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4); ap.add_argument("--n_batches", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--smooth_exact", default="5,20,34", help="step indices t with an exact g(wbar_t) pass")
    ap.add_argument("--max_points", type=int, default=0, help="timing: stop after this many passes")
    ap.add_argument("--analyze", default=None, help="print the tables of a finished .pt and write <path>.json")
    a = ap.parse_args()
    if a.analyze:
        o = analyze(a.analyze)
        json.dump(o, open(a.analyze.replace(".pt", ".json"), "w"), indent=1, default=float)
        print(f"step {o['step']}  L(w0) {o['L_w0']:.6f}  L(w40) {o['L_w40']:.6f}  L(wbar) {o['L_wbar']:.6f}")
        print(f"{'col':6s} {'sum':>11s} {'corr':>7s} {'fit t=0':>11s} {'fit t=39':>11s} {'rms(col-dL)':>11s}")
        for k, r_ in o["rows"].items():
            print(f"{k:6s} {r_['sum']:11.3e} {r_['corr']:7.3f} {r_['fit_t0']:11.3e} {r_['fit_t39']:11.3e} "
                  f"{r_['resid_rms_vs_dL']:11.3e}")
        print(f"sum(c-b) {o['second_order_sum']:.3e}  sum(b-a) {o['ref_shift_sum']:.3e}  rms(c-dL) {o['trap_err_rms']:.3e} "
              f"rms(dL) {o['dL_rms']:.3e}")
        print("d exact vs window mean:", {t: (o['d_exact'][t], o['d_win_at_exact'][t]) for t in o['d_exact']})
        return
    a.smooth_exact = [int(x) for x in a.smooth_exact.split(",") if x]
    run(a)


if __name__ == "__main__":
    main()
