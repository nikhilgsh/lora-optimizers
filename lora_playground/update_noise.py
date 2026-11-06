"""Minibatch noise of the merged LoRA update at a fixed checkpoint.

For each draw b the checkpoint (factors + optimizer state + scheduler) is reloaded, one optimizer
step is taken on fresh training microbatches, and the first-order merged step
U_b = B0 dA + dB A0 (same definition as optim_diagnostics.merged_step_norms) is accumulated per pair.
Over n draws, per pair:

    mean_sq   = E_b ||U_b||_F^2
    N^2       = n/(n-1) (E_b ||U_b||^2 - ||Ubar||^2)        (between-draw scatter)
    signal^2  = ||Ubar||^2 - N^2/n                           (bias-corrected ||E U_b||^2)

Variants: grad_accum (minibatch size at fixed state) x momentum (as checkpointed / beta1 = 0).
"""
from __future__ import annotations

import json
import statistics

import torch

from .checkpoint import load_checkpoint
from .optim_diagnostics import snapshot_lora_factors
from .training_kernel import run_one_train_step


def _set_beta1_zero(optimizer):
    """Momentum off: the step uses the fresh (preconditioned) gradient. Returns a restore closure."""
    if hasattr(optimizer, "beta1"):
        old = optimizer.beta1
        optimizer.beta1 = 0.0
        return lambda: setattr(optimizer, "beta1", old)
    olds = [g["betas"] for g in optimizer.param_groups]
    for g in optimizer.param_groups:
        g["betas"] = (0.0, g["betas"][1])
    def restore():
        for g, b in zip(optimizer.param_groups, olds):
            g["betas"] = b
    return restore


def update_noise_probe(*, ckpt, bare_model, model, optimizer, scheduler, pairs, names, train_iter, train_loader,
                       n_draws, accums, max_grad_norm, device, log):
    results = []
    for momentum in ("checkpointed", "off"):
        for k in accums:
            ssum = [None] * len(pairs)
            sq = [0.0] * len(pairs)
            for d in range(n_draws):
                load_checkpoint(ckpt, bare_model=bare_model, optimizer=optimizer, scheduler=scheduler)
                restore = _set_beta1_zero(optimizer) if momentum == "off" else None
                pre = snapshot_lora_factors(pairs)
                _, _, train_iter, _ = run_one_train_step(model, optimizer, train_iter, train_loader,
                                                         grad_accum_steps=k, max_grad_norm=max_grad_norm, device=device)
                if restore:
                    restore()
                with torch.no_grad():
                    for i, ((A, B), (A0, B0)) in enumerate(zip(pairs, pre)):
                        A0f, B0f = A0.float(), B0.float()
                        U = B0f @ (A.float() - A0f) + (B.float() - B0f) @ A0f
                        sq[i] += U.square().sum().item()
                        Uc = U.cpu()  # running sums live on host: a dense fp32 copy of every target weight is ~4 GB
                        ssum[i] = Uc if ssum[i] is None else ssum[i].add_(Uc)
                        del U
                del pre
                torch.cuda.empty_cache()
                log({"event": "update_noise_draw", "momentum": momentum, "grad_accum": k, "draw": d})
            per = []
            for i in range(len(pairs)):
                mbar2 = (ssum[i] / n_draws).square().sum().item()
                msq = sq[i] / n_draws
                N2 = max(n_draws / (n_draws - 1) * (msq - mbar2), 0.0)
                sig2 = max(mbar2 - N2 / n_draws, 0.0)
                per.append({"name": names[i], "rms_step": msq ** 0.5, "noise": N2 ** 0.5, "signal": sig2 ** 0.5})
            ssum = None
            med = lambda key: statistics.median(p[key] for p in per)
            rec = {"event": "update_noise", "momentum": momentum, "grad_accum": k, "n_draws": n_draws,
                   "lr": scheduler.get_last_lr()[0],
                   "median_rms_step": med("rms_step"), "median_noise": med("noise"), "median_signal": med("signal"),
                   "median_noise_over_signal": statistics.median(p["noise"] / max(p["signal"], 1e-30) for p in per),
                   "median_noise_over_rms": statistics.median(p["noise"] / max(p["rms_step"], 1e-30) for p in per),
                   "per_pair": per}
            log({k2: v for k2, v in rec.items() if k2 != "per_pair"})
            results.append(rec)
    return results


def write(results, path):
    with open(path, "w") as f:
        json.dump(results, f)
