"""Minibatch noise of the merged LoRA update at a fixed checkpoint.

For each draw b the checkpoint (factors + optimizer state + scheduler) is reloaded, one optimizer
step is taken on fresh training microbatches, and the first-order merged step
U_b = B0 dA + dB A0 (same definition as optim_diagnostics.merged_step_norms) is accumulated per pair.
Over n draws, per pair:

    mean_sq   = E_b ||U_b||_F^2
    N^2       = n/(n-1) (E_b ||U_b||^2 - ||Ubar||^2)        (between-draw scatter)
    signal^2  = ||Ubar||^2 - N^2/n                           (bias-corrected ||E U_b||^2)

Response of the step to gradient noise (central-flow floor). With G_b = (G_A, G_B) the accumulated factor
gradient of draw b before clipping and (dA, dB) the factor step taken on it, <G_b, step_b> = <G_A, dA> + <G_B, dB>
is the first-order loss change of the merged step along the draw's own gradient. Its between-draw covariance

    cross_cov = n/(n-1) (E_b <G_b, step_b> - <Gbar, stepbar>)          (summed over pairs)

equals kappa * tr(J C), where C is the gradient-noise covariance, J the Jacobian of the step with respect to its
momentum input, and kappa the weight of the fresh gradient in that input. grad_noise2 is tr C in factor
coordinates, estimated the same way.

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
            gsum = [None] * len(pairs)      # per pair: running sums of (G_A, G_B) and (dA, dB)
            dsum = [None] * len(pairs)
            cross = [0.0] * len(pairs)      # per pair: sum_b <G_b, step_b>
            g2 = [0.0] * len(pairs)         # per pair: sum_b ||G_b||^2
            for d in range(n_draws):
                load_checkpoint(ckpt, bare_model=bare_model, optimizer=optimizer, scheduler=scheduler)
                restore = _set_beta1_zero(optimizer) if momentum == "off" else None
                pre = snapshot_lora_factors(pairs)
                grads = []
                def grab():         # runs after the clip and before optimizer.step(), which may consume .grad
                    grads.extend((A.grad.detach().float().clone(), B.grad.detach().float().clone()) for A, B in pairs)
                _, _, train_iter, norm_stats = run_one_train_step(model, optimizer, train_iter, train_loader,
                                                                  grad_accum_steps=k, max_grad_norm=max_grad_norm,
                                                                  device=device, pre_step_callback=grab)
                if restore:
                    restore()
                # the grabbed gradients are clipped; undo the global clip factor
                gn = norm_stats.get("grad_l2", 0.0)
                unclip = max(1.0, gn / max_grad_norm) if max_grad_norm and max_grad_norm > 0 else 1.0
                with torch.no_grad():
                    for i, ((A, B), (A0, B0)) in enumerate(zip(pairs, pre)):
                        A0f, B0f = A0.float(), B0.float()
                        gA, gB = grads[i][0] * unclip, grads[i][1] * unclip
                        dA, dB = A.float() - A0f, B.float() - B0f
                        cross[i] += (gA * dA).sum().item() + (gB * dB).sum().item()
                        g2[i] += gA.square().sum().item() + gB.square().sum().item()
                        if gsum[i] is None:
                            gsum[i], dsum[i] = [gA.clone(), gB.clone()], [dA.clone(), dB.clone()]
                        else:
                            gsum[i][0] += gA; gsum[i][1] += gB; dsum[i][0] += dA; dsum[i][1] += dB
                        U = B0f @ (A.float() - A0f) + (B.float() - B0f) @ A0f
                        sq[i] += U.square().sum().item()
                        Uc = U.cpu()  # running sums live on host: a dense fp32 copy of every target weight is ~4 GB
                        ssum[i] = Uc if ssum[i] is None else ssum[i].add_(Uc)
                        del U
                del pre
                torch.cuda.empty_cache()
                log({"event": "update_noise_draw", "momentum": momentum, "grad_accum": k, "draw": d})
            per = []
            unb = n_draws / (n_draws - 1)
            cross_cov = grad_noise2 = grad_mean2 = mean_dot = cross_total = 0.0
            for i in range(len(pairs)):
                gbA, gbB = gsum[i][0] / n_draws, gsum[i][1] / n_draws
                dbA, dbB = dsum[i][0] / n_draws, dsum[i][1] / n_draws
                md = (gbA * dbA).sum().item() + (gbB * dbB).sum().item()
                mean_dot += md
                cross_total += cross[i] / n_draws
                cross_cov += unb * (cross[i] / n_draws - md)
                m2 = gbA.square().sum().item() + gbB.square().sum().item()
                grad_noise2 += unb * (g2[i] / n_draws - m2)
                grad_mean2 += m2
            gsum = dsum = None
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
                   "cross_cov": cross_cov,
                   # <E g, E dw>: <mean g, mean dw> over n draws is biased up by tr Cov(g, dw) / n; this removes it.
                   # Factor-space inner products equal merged-space ones (<B^T G, dA> + <G A^T, dB> = <G, B dA + dB A>).
                   "cross_mean": mean_dot - cross_cov / n_draws, "cross_total": cross_total,
                   "mean_fraction": (mean_dot - cross_cov / n_draws) / cross_total if cross_total else float("nan"),
                   "grad_noise2": grad_noise2, "grad_mean2": grad_mean2,
                   "total_rms_step": sum(p["rms_step"] ** 2 for p in per) ** 0.5,
                   "total_noise": sum(p["noise"] ** 2 for p in per) ** 0.5,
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
