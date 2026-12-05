"""Activation-weighted size of one merged LoRA step at a fixed checkpoint.

One optimizer step is taken from the checkpoint (momentum and preconditioner as checkpointed),
giving per pair the first-order merged step U = B0 dA + dB A0 (same definition as
optim_diagnostics.merged_step_norms). The factors are then restored to (A0, B0) and held-out batches
are run with a forward pre-hook on every LoRA module, accumulating over real (attention-masked) tokens x:

    act      = sqrt(E_x ||U x||^2)               output change the step causes in that layer
    fro      = ||U||_F                           the weight-space step size S
    x_rms    = sqrt(E_x ||x||^2)
    base_rms = sqrt(E_x ||W0 x||^2)              base-layer output size (W0 = frozen weight)
    align    = act^2 / (fro^2 x_rms^2 / d_in)    1 if x were isotropic; >1 when U acts on high-variance input directions
    rel      = act / base_rms                    relative output change

U x is formed as [B0, dB] @ ([dA; A0] @ x), never densifying U.
"""
from __future__ import annotations

import json
import statistics

import torch

from .checkpoint import load_checkpoint
from .optim_diagnostics import snapshot_lora_factors
from .training_kernel import run_one_train_step


def activation_step_probe(*, ckpt, bare_model, model, optimizer, scheduler, pairs, names, train_iter,
                          train_loader, eval_loader, n_batches, grad_accum, max_grad_norm, device, log):
    load_checkpoint(ckpt, bare_model=bare_model, optimizer=optimizer, scheduler=scheduler)
    pre = snapshot_lora_factors(pairs)
    run_one_train_step(model, optimizer, train_iter, train_loader, grad_accum_steps=grad_accum,
                       max_grad_norm=max_grad_norm, device=device)
    left, right, fro = [], [], []
    with torch.no_grad():
        for (A, B), (A0, B0) in zip(pairs, pre):
            A0f, B0f = A0.float(), B0.float()
            dA, dB = A.float() - A0f, B.float() - B0f
            L = torch.cat([B0f, dB], dim=1)            # (d_out, 2r)
            R = torch.cat([dA, A0f], dim=0)            # (2r, d_in)
            left.append(L)
            right.append(R)
            fro.append(((L.T @ L) * (R @ R.T)).sum().clamp_min(0).sqrt().item())   # ||L R||_F^2 = tr(LᵀL RRᵀ)
            A.copy_(A0)
            B.copy_(B0)
    del pre

    n = len(pairs)
    s_ux, s_x, s_wx, n_tok = [0.0] * n, [0.0] * n, [0.0] * n, [0]
    mask_box = [None]
    mods = {name.rsplit("[", 1)[0]: i for i, name in enumerate(names)}
    hooks = []

    def make_hook(i, mod):
        def hook(_m, inputs):
            x = inputs[0].detach()
            x = x.reshape(-1, x.shape[-1])
            if mask_box[0] is not None:
                x = x[mask_box[0]]
            xf = x.float()
            ux = (xf @ right[i].T) @ left[i].T
            s_ux[i] += ux.square().sum().item()
            s_x[i] += xf.square().sum().item()
            s_wx[i] += mod.base_layer(x).float().square().sum().item()
        return hook

    for mod_name, mod in model.named_modules():
        if mod_name in mods:
            hooks.append(mod.register_forward_pre_hook(make_hook(mods[mod_name], mod)))
    if len(hooks) != n:
        raise RuntimeError(f"hooked {len(hooks)} LoRA modules, expected {n}")

    model.eval()
    try:
        with torch.no_grad():
            for b, batch in enumerate(eval_loader):
                if b >= n_batches:
                    break
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                am = batch.get("attention_mask")
                mask_box[0] = am.reshape(-1).bool() if am is not None else None
                n_tok[0] += int(am.sum().item()) if am is not None else batch["input_ids"].numel()
                model(**batch)
    finally:
        for h in hooks:
            h.remove()
        model.train()

    per = []
    for i in range(n):
        d_in = right[i].shape[1]
        act2, x2, wx2 = s_ux[i] / n_tok[0], s_x[i] / n_tok[0], s_wx[i] / n_tok[0]
        per.append({"name": names[i], "fro": fro[i], "act": act2 ** 0.5, "x_rms": x2 ** 0.5,
                    "base_rms": wx2 ** 0.5, "align": act2 / max(fro[i] ** 2 * x2 / d_in, 1e-30),
                    "rel": act2 ** 0.5 / max(wx2 ** 0.5, 1e-30)})
    med = lambda k: statistics.median(p[k] for p in per)
    rec = {"event": "activation_step", "lr": scheduler.get_last_lr()[0], "grad_accum": grad_accum,
           "n_tokens": n_tok[0], **{f"median_{k}": med(k) for k in ("fro", "act", "x_rms", "base_rms", "align", "rel")},
           "per_pair": per}
    log({k: v for k, v in rec.items() if k != "per_pair"})
    return rec


def write(rec, path):
    with open(path, "w") as f:
        json.dump(rec, f)
