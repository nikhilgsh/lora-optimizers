"""Which stability regime is a LoRA run in?  Top Hessian eigenvalue of the held-out loss in the adapter
parameters, raw and Adam-preconditioned, at a train.py checkpoint (docs/notes/stability_regime.md).

theta      the LoRA factors (A_i, B_i) of every adapted matrix, flat in named_parameters order (base frozen)
H          Hessian of the mean supervised-token cross entropy on S_A = n_ctx packed held-out rows (eval split)
D          AdamW's per-coordinate denominator at the checkpoint, as applied by torch.optim.AdamW:
             theta <- theta - eta m / D,   D = (1 - b1^t) (sqrt(v / (1 - b2^t)) + eps)
           (Cohen et al. 2207.14484 eq. 2: the bias-corrected Adam preconditioner P_t)
lam_H      top Ritz value of H        (Lanczos, nlalib.lanczos_full, full reorthogonalisation)
lam_PH     top Ritz value of D^-1/2 H D^-1/2 (= lambda_1(P^-1 H), the preconditioned sharpness)
edges      SGD / GD:          eta lam_H  vs 2        (rho0 = eta lam_H; auto-lr's below-edge test rho0 <= 1)
           Adam, EMA momentum: eta lam_PH vs (2 + 2 b1)/(1 - b1)  (= 38 at b1 = 0.9; 2207.14484 Sec. 2)
Held-out read: the top Ritz vector y selected on S_A is re-measured on a disjoint row set S_B,
  rq_B = y^T H_B y (resp. y^T D^-1/2 H_B D^-1/2 y), a lower bound on lambda_1 there; S_A and S_B are disjoint
  slices of the eval split, which no training step sees.

Usage (GPU):
  python scripts/diag/stability_regime.py --ckpt <ckpt dir> --lr <eta> [--precond] --out <json>
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from nlalib.curvature import curvature_operator
from nlalib.lanczos import lanczos_full


# ---------------------------------------------------------------------------------------------- contexts
def packed_eval_rows(eval_ds, seq, n_rows, skip_rows=0):
    """Pack eval docs (input_ids, prompt_len) into seq-wide rows exactly as training packs train docs
    (lora_playground.data.pack_documents, prompt-masked labels), and return rows [skip_rows, skip_rows+n_rows)."""
    from lora_playground.data import pack_documents
    docs, need, out = [], n_rows + skip_rows, []
    for i in range(len(eval_ds)):
        d = eval_ds[i]
        docs.append({"input_ids": list(d["input_ids"])[:seq], "prompt_len": int(d["prompt_len"])})
        if i % 64 == 63:
            out = pack_documents(docs, seq, pad_token_id=0)
            if len(out) > need:          # the last slot may still grow; keep only closed ones
                break
    else:
        out = pack_documents(docs, seq, pad_token_id=0)
    if len(out) < need:
        raise ValueError(f"eval split packs into {len(out)} rows, need {need}")
    return out[skip_rows:skip_rows + n_rows]


def contexts_from_rows(rows, device, mask_dtype):
    """nlalib list contexts: x[j] a dict of model inputs, y[j] next-token targets (-100 = unsupervised),
    w[j] float weights (1 on supervised targets). labels are HF-style (unshifted), so y_t = labels_{t+1}."""
    from lora_playground.data import PackingCollator
    coll = PackingCollator(seq_length=len(rows[0]["input_ids"]), mask_dtype=mask_dtype)
    xs, ys, ws = [], [], []
    for r in rows:
        b = coll([r])
        lab = b["labels"][0]
        y = torch.full_like(lab, -100)
        y[:-1] = lab[1:]
        xs.append({"input_ids": b["input_ids"].to(device), "position_ids": b["position_ids"].to(device),
                   "attention_mask": b["attention_mask"].to(device)})
        ys.append(y)
        ws.append((y != -100).float())
    return xs, ys, ws


def hf_forward(call, xb):
    """Stack a chunk of list contexts and return logits (b, T, V)."""
    kw = {k: torch.cat([x[k] for x in xb]) for k in xb[0]}
    return call(**kw).logits


# ---------------------------------------------------------------------------------------------- Adam state
def lora_param_names(model):
    return [n for n, _ in model.named_parameters() if "lora_A" in n or "lora_B" in n]


def adam_denominator(model, pytorch_state, names):
    """Flat D over `names` (named_parameters order) from a LoRAPlusAdamW state_dict: param index i of the
    state_dict is the i-th parameter of the concatenated groups [all lora_A in named order] + [all lora_B]
    (optim.LoRAPlusAdamW). Returns (D float32 flat on the parameter device, info dict)."""
    groups = pytorch_state["param_groups"]
    if len(groups) != 2:
        raise ValueError(f"expected 2 param groups (lora_A, lora_B), got {len(groups)}")
    pd = dict(model.named_parameters())
    a_names = [n for n in names if "lora_A" in n]
    b_names = [n for n in names if "lora_B" in n]
    order = a_names + b_names
    ids = list(groups[0]["params"]) + list(groups[1]["params"])
    if len(ids) != len(order):
        raise ValueError(f"state has {len(ids)} params, model has {len(order)} LoRA params")
    b1, b2 = groups[0]["betas"]
    eps = groups[0]["eps"]
    for g in groups:
        if tuple(g["betas"]) != (b1, b2) or g["eps"] != eps or g.get("weight_decay", 0.0) != 0.0:
            raise ValueError(f"param groups differ or carry weight decay: {[(g['betas'], g['eps']) for g in groups]}")
    lr_groups = [float(g["lr"]) for g in groups]
    by_name, steps = {}, set()
    for n, i in zip(order, ids):
        st = pytorch_state["state"][i]
        v = st["exp_avg_sq"]
        if tuple(v.shape) != tuple(pd[n].shape):
            raise ValueError(f"{n}: state shape {tuple(v.shape)} != param {tuple(pd[n].shape)}")
        t = int(st["step"])
        steps.add(t)
        bc1, bc2 = 1 - b1**t, 1 - b2**t
        by_name[n] = (bc1*(v.float().sqrt()/math.sqrt(bc2) + eps)).reshape(-1)
    D = torch.cat([by_name[n] for n in names]).to(pd[names[0]].device, torch.float32)
    return D, dict(beta1=b1, beta2=b2, eps=eps, adam_step=sorted(steps), lr_groups=lr_groups,
                   D_quantiles={str(q): float(torch.quantile(D[::97].double(), q)) for q in (0.01, 0.5, 0.99)})


# ---------------------------------------------------------------------------------------------- Lanczos
GPU_ROWS = 4      # Lanczos basis rows kept on the device; the rest on the host (a 180M-dim basis of 16 rows is 11.5 GB)


def top_ritz(product, d, device, steps, seed, log=None):
    """Lanczos (full reorthogonalisation) on product; returns (top-3 Ritz values, top Ritz vector (unit),
    convergence dict (top Ritz value one step earlier, alpha, beta), seconds)."""
    g = torch.Generator(device=device).manual_seed(seed)
    v0 = torch.randn(d, device=device, generator=g, dtype=torch.float32)
    t0 = time.time()
    lz = lanczos_full(lambda j, q: product(q), v0, steps, dot_dtype=torch.float32, gpu_rows=GPU_ROWS, log=log,
                      log_every=5)
    al, be = np.asarray(lz["alpha"]), np.asarray(lz["beta"])
    m = len(al)
    T = np.diag(al) + np.diag(be[:m - 1], 1) + np.diag(be[:m - 1], -1)
    th, S = np.linalg.eigh(T)
    k = int(np.argmax(th))
    sk = torch.tensor(S[:, k], dtype=torch.float32)
    Qg, Qc = lz["Qg"], lz["Qc"]
    ng = Qg.shape[0]
    y = Qg.T.float() @ sk[:ng].to(device)
    if Qc is not None and m > ng:
        y = y + (Qc[:m - ng].T.float() @ sk[ng:m]).to(device)
    y = y/y.norm()
    # lanczos_full does not return the last beta, so the residual is not available; the convergence read is the
    # change of the top Ritz value between the (m-1)- and m-step tridiagonals
    prev = float(np.linalg.eigvalsh(T[:m - 1, :m - 1])[-1]) if m > 1 else float("nan")
    return sorted(th.tolist(), reverse=True)[:3], y, dict(top_ritz_prev_step=prev, alpha=al.tolist(),
                                                          beta=be.tolist()), time.time() - t0


def build_ops(model, names, rows_A, rows_B, device, chunk, mask_dtype):
    ops = {}
    for tag, rows in (("A", rows_A), ("B", rows_B)):
        x, y, w = contexts_from_rows(rows, device, mask_dtype)
        ops[tag] = curvature_operator("hessian", model, x, y, chunk=chunk, params=names, forward=hf_forward, mask=w)
    return ops


def mean_loss(op):
    tot = 0.0
    with torch.no_grad():
        for sub in op.batches():
            tot += float(op._loss(sub, op.n_examples))
    return tot


def measure(model, names, ops, steps, seed, D=None, log=None, max_minutes=None, skip_H=False):
    """lam_H (and lam_PH if D is given) on S_A, re-measured on S_B. Self-checks first."""
    opA, opB = ops["A"], ops["B"]
    d, dev = opA.d, opA.device

    def H(op, v):
        return op.matvec_into_grad(v).clone()
    out = {"d": d, "loss_A": mean_loss(opA), "loss_B": mean_loss(opB)}
    g = torch.Generator(device=dev).manual_seed(seed + 7)
    u = torch.randn(d, device=dev, generator=g); u /= u.norm()
    v = torch.randn(d, device=dev, generator=g); v /= v.norm()
    t0 = time.time()
    Hu = H(opA, u)
    out["seconds_per_hvp"] = time.time() - t0
    Hv = H(opA, v)
    Hu2 = H(opA, u)
    out["check_symmetry_rel"] = float(abs(torch.dot(v, Hu) - torch.dot(u, Hv))/max(abs(float(torch.dot(v, Hu))), 1e-30))
    out["check_repeat_rel"] = float((Hu - Hu2).norm()/Hu.norm())
    out["rand_rq_A"] = float(torch.dot(u, Hu))
    n_hvp = ((D is not None) + (not skip_H))*(steps + 1)
    out["projected_minutes"] = n_hvp*out["seconds_per_hvp"]/60
    if log:
        log(f"d {d}, loss_A {out['loss_A']:.4f} loss_B {out['loss_B']:.4f}, {out['seconds_per_hvp']:.1f} s/HVP, "
            f"symmetry {out['check_symmetry_rel']:.1e}, repeat {out['check_repeat_rel']:.1e}; "
            f"projected {n_hvp} HVPs = {out['projected_minutes']:.1f} min")
    if max_minutes is not None and out["projected_minutes"] > max_minutes:
        out["aborted"] = f"projected {out['projected_minutes']:.1f} min > budget {max_minutes} min"
        return out
    if skip_H:
        out["H"] = None
    else:
        th, y, res, sec = top_ritz(lambda q: H(opA, q), d, dev, steps, seed, log)
        out["H"] = dict(ritz_top3_A=th, lam_A=th[0], convergence=res, rq_B=float(torch.dot(y, H(opB, y))),
                    lanczos_steps=steps, seconds=sec)
    if log and not skip_H:
        log(f"H: top Ritz {th} (one step earlier {res['top_ritz_prev_step']:.4g}), held-out rq_B {out['H']['rq_B']:.4g}")
    if D is not None:
        s = D.rsqrt()
        th, y, res, sec = top_ritz(lambda q: s*H(opA, s*q), d, dev, steps, seed + 1, log)
        out["PH"] = dict(ritz_top3_A=th, lam_A=th[0], convergence=res, rq_B=float(torch.dot(y, s*H(opB, s*y))),
                         lanczos_steps=steps, seconds=sec)
        if log:
            log(f"P^-1 H: top Ritz {th} (one step earlier {res['top_ritz_prev_step']:.4g}), held-out rq_B "
                f"{out['PH']['rq_B']:.4g}")
    return out


def edges(res, lr, beta1):
    """Ratios of sharpness to the optimizer's stability threshold (1 = at the edge)."""
    e = {"lr": lr}
    if res.get("H"):
        e.update(eta_lamH=lr*res["H"]["lam_A"], eta_lamH_over_2=lr*res["H"]["lam_A"]/2,
                 eta_lamH_heldout=lr*res["H"]["rq_B"])
    if "PH" in res:
        thr = (2 + 2*beta1)/(1 - beta1)
        e.update(adam_threshold_eta=thr, eta_lamPH=lr*res["PH"]["lam_A"],
                 adam_ratio=lr*res["PH"]["lam_A"]/thr, adam_ratio_heldout=lr*res["PH"]["rq_B"]/thr)
    return e


# ---------------------------------------------------------------------------------------------- main
def load_model(model_name, adapter_dir, device, dtype):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, attn_implementation="sdpa").to(device)
    model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=True).to(device)
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()       # train.py keeps LoRA factors fp32 (Adam state is fp32 of the same shape)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="train.py checkpoint dir (adapter/ + optimizer state)")
    ap.add_argument("--lr", type=float, required=True, help="the run's eta (checked against the Adam state)")
    ap.add_argument("--precond", action="store_true", help="also the Adam-preconditioned sharpness (AdamW ckpt)")
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=1024, help="packed row length (2048 OOMs a 48 GB card in the "
                    "double backward)")
    ap.add_argument("--n_ctx", type=int, default=32, help="packed rows per set (32 x 1024 = one training batch of tokens)")
    ap.add_argument("--lanczos", type=int, default=20)
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_minutes", type=float, default=30.0, help="stop after the timing if the projected "
                    "Lanczos cost exceeds this")
    ap.add_argument("--skip_H", action="store_true", help="only the preconditioned operator (n_ctx scaling check)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):           # read already done (e.g. by a parallel allocation): never measure twice
        print(f"{a.out} exists; skipping", flush=True)
        return
    from datasets import load_from_disk
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:7.0f}s] {s}", flush=True)  # noqa: E731
    dev = torch.device("cuda")
    meta = json.load(open(os.path.join(a.ckpt, "meta.json")))
    model = load_model(a.model, os.path.join(a.ckpt, "adapter"), dev, torch.bfloat16)
    names = lora_param_names(model)
    log(f"loaded {a.ckpt} (step {meta['step']}): {len(names)} LoRA tensors")
    ev = load_from_disk(os.path.join(a.data_dir, "eval"))
    rows = packed_eval_rows(ev, a.seq, 2*a.n_ctx)
    ops = build_ops(model, names, rows[:a.n_ctx], rows[a.n_ctx:], dev, a.chunk, torch.bfloat16)
    D, dinfo, beta1 = None, None, None
    if a.precond:
        from lora_playground.checkpoint import load_optimizer_payload
        D, dinfo = adam_denominator(model, load_optimizer_payload(a.ckpt)["pytorch_state"], names)
        beta1 = dinfo["beta1"]
        if any(abs(x - a.lr) > 1e-12*max(a.lr, 1) for x in dinfo["lr_groups"]):
            raise ValueError(f"--lr {a.lr} != state lr {dinfo['lr_groups']}")
        log(f"Adam state: step {dinfo['adam_step']}, D quantiles {dinfo['D_quantiles']}")
    res = measure(model, names, ops, a.lanczos, a.seed, D, log, a.max_minutes, a.skip_H)
    rec = dict(tag=a.tag, ckpt=a.ckpt, step=meta["step"], command=meta["cfg_snapshot"]["command"],
               n_ctx=a.n_ctx, seq=a.seq, selection_rows=[0, a.n_ctx], measurement_rows=[a.n_ctx, 2*a.n_ctx],
               rows_source=f"{a.data_dir}/eval packed by pack_documents", adam=dinfo, **res,
               edges=None if "aborted" in res else edges(res, a.lr, beta1 if beta1 is not None else 0.9),
               gpu=torch.cuda.get_device_name(), seconds_total=time.time() - t0)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)
    log(f"edges {rec['edges']}")


if __name__ == "__main__":
    main()
