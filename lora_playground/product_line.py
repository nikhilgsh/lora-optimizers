"""Line search along an optimizer step: the product (factor) update against its linear part.

Per LoRA pair (A: r x d_in, B: d_out x r, adapter output s B A with s = alpha/r), a factor step (dA, dB) scaled by c
moves the merged weight by

    (B + c dB)(A + c dA) - B A  =  c (B dA + dB A)  +  c^2 dB dA
                                   \\_ linear part _/    \\_ product term _/

Full fine-tuning taking the merged step c (B dA + dB A) has no c^2 dB dA term. This probe evaluates the held-out loss
L(c) along both, from one checkpoint and one step direction:

    factor  : (A + c dA, B + c dB)                      (what the LoRA optimizer does)
    linear  : merged update c (B dA + dB A) only         (forward hooks on the PEFT lora_B modules, factors kept at A, B)

The linear arm is implemented without touching the bf16 base weights: a hook on lora_B adds
c B (dA x) + c dB (A x) (+ q c^2 dB (dA x), q = 1 reproduces the factor arm, used as a check) to lora_B's output,
which PEFT then multiplies by s. Every forward runs in float32 with TF32 off (model cast to float32).

Directions: the real optimizer step from the checkpoint at grad_accum = accum_big (the first step a large-batch branch
takes) and at accum_small (the production batch). For each direction and arm: L(c) on a c grid, a fit
L(c) - L(0) = -a c + b c^2 / 2 over c <= fit_cmax, and c* = a / b (the step multiple where the quadratic model's loss
is lowest). The product term's curvature share is b_factor - b_linear.

Diagnostic exit mode: train.py --product_line_out PATH (with --resume_from).
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from .branch_curvature import make_logits_fn, mean_step_draws


def _lora_modules(model, pairs):
    """(lora_A module, lora_B module) per pair, matched by weight identity."""
    idx = {id(A): i for i, (A, _) in enumerate(pairs)}
    out = [None] * len(pairs)
    for mod in model.modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod.lora_A, "keys"):
            for k in mod.lora_A.keys():
                i = idx.get(id(mod.lora_A[k].weight))
                if i is not None:
                    out[i] = (mod.lora_A[k], mod.lora_B[k])
    if any(o is None for o in out):
        raise RuntimeError("product_line: could not match every LoRA pair to its PEFT modules")
    return out


class _LinearHooks:
    """Adds c*B(dA x) + c*dB(A x) + q*c^2*dB(dA x) to every lora_B output (x = lora_A's input)."""

    def __init__(self, mods, dAs, dBs):
        self.mods, self.dAs, self.dBs = mods, dAs, dBs
        self.c, self.q, self.handles, self.x = 0.0, 0.0, [], {}

    def __enter__(self):
        for i, (ma, mb) in enumerate(self.mods):
            self.handles.append(ma.register_forward_hook(self._grab(i)))
            self.handles.append(mb.register_forward_hook(self._add(i, mb)))
        return self

    def _grab(self, i):
        def f(mod, inp, out):
            self.x[i] = inp[0]
        return f

    def _add(self, i, mb):
        def f(mod, inp, out):
            if self.c == 0.0:
                return out
            x, h = self.x.pop(i), inp[0]                 # h = A x
            ux = x @ self.dAs[i].T                       # dA x
            extra = self.c * (ux @ mb.weight.T + h @ self.dBs[i].T)
            if self.q:
                extra = extra + self.q * self.c ** 2 * (ux @ self.dBs[i].T)
            return out + extra.to(out.dtype)
        return f

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()


def _fit(cs, Ls, L0, cmax):
    z = np.asarray(cs, float)
    y = np.asarray(Ls, float) - L0
    m = (z > 0) & (z <= cmax)
    X = np.stack([-z[m], z[m] ** 2 / 2], 1)
    (a, b), *_ = np.linalg.lstsq(X, y[m], rcond=None)
    return float(a), float(b), (float(a / b) if b > 0 else float("inf"))


def product_line(*, ckpt, bare_model, model, optimizer, scheduler, pairs, names, train_iter, train_loader,
                 eval_loader, accum_big, accum_small, max_grad_norm, device, n_eval, c_grid, fit_cmax, log):
    t0 = time.time()
    dirs = {}
    for tag, acc in (("big", accum_big), ("small", accum_small)):
        dAs, dBs, train_iter = mean_step_draws(
            ckpt=ckpt, bare_model=bare_model, model=model, optimizer=optimizer, scheduler=scheduler, pairs=pairs,
            train_iter=train_iter, train_loader=train_loader, n_draws=1, accum=acc, max_grad_norm=max_grad_norm,
            device=device, log=log, t0=t0)
        dirs[tag] = ([d[0].to(device) for d in dAs], [d[0].to(device) for d in dBs])
        log({"event": "product_line_step", "dir": tag, "accum": acc, "sec": time.time() - t0})

    bare_model.float()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bare_model.eval()
    ctx, cnt = [], 0
    for b in eval_loader:
        ctx.append({k: v.to(device) for k, v in b.items()})
        cnt += b["input_ids"].shape[0]
        if cnt >= n_eval:
            break

    def held_loss():
        tot, nt = 0.0, 0
        with torch.no_grad():
            for cx in ctx:
                lg = make_logits_fn(bare_model, [], cx)().float()
                y = cx["labels"][:, 1:][cx["labels"][:, 1:] != -100]
                tot += torch.nn.functional.cross_entropy(lg, y, reduction="none").double().sum().item()
                nt += int(y.numel())
        return tot / nt, nt

    mods = _lora_modules(model, pairs)
    A0s = [A.detach().clone() for A, _ in pairs]
    B0s = [B.detach().clone() for _, B in pairs]
    L0, ntok = held_loss()
    log({"event": "product_line_L0", "L0": L0, "ntok": ntok, "n_seq": cnt, "sec": time.time() - t0})

    rec = {"L0": L0, "ntok": ntok, "n_seq": cnt, "c_grid": list(c_grid), "fit_cmax": fit_cmax,
           "accum_big": accum_big, "accum_small": accum_small, "dirs": {}}
    for tag, (dAs, dBs) in dirs.items():
        # merged-step Frobenius size per unit c, s = alpha/r applied by PEFT (reported unscaled; the ratio is what
        # matters): median over pairs of ||B dA + dB A||_F
        sizes = [torch.linalg.matrix_norm(B0.float() @ dA + dB @ A0.float()).item()
                 for A0, B0, dA, dB in zip(A0s, B0s, dAs, dBs)]
        prod = [torch.linalg.matrix_norm(dB @ dA).item() for dA, dB in zip(dAs, dBs)]
        out = {"median_lin_fro": float(np.median(sizes)), "median_prod_fro": float(np.median(prod))}
        # factor arm: set the factors
        Lf = []
        for c in c_grid:
            with torch.no_grad():
                for (A, B), A0, B0, dA, dB in zip(pairs, A0s, B0s, dAs, dBs):
                    A.copy_((A0.float() + c * dA).to(A.dtype))
                    B.copy_((B0.float() + c * dB).to(B.dtype))
            Lf.append(held_loss()[0])
            log({"event": "product_line_point", "dir": tag, "arm": "factor", "c": c, "L": Lf[-1],
                 "sec": time.time() - t0})
        with torch.no_grad():
            for (A, B), A0, B0 in zip(pairs, A0s, B0s):
                A.copy_(A0)
                B.copy_(B0)
        # linear arm (and the q=1 check at one c): hooks, factors at the checkpoint
        Ll = []
        with _LinearHooks(mods, [d.to(A0s[0].dtype) for d in dAs], [d.to(B0s[0].dtype) for d in dBs]) as hk:
            for c in c_grid:
                hk.c, hk.q = float(c), 0.0
                Ll.append(held_loss()[0])
                log({"event": "product_line_point", "dir": tag, "arm": "linear", "c": c, "L": Ll[-1],
                     "sec": time.time() - t0})
            cchk = [c for c in c_grid if c > 0][len([c for c in c_grid if c > 0]) // 2]
            hk.c, hk.q = float(cchk), 1.0
            Lchk = held_loss()[0]
        Lf_chk = Lf[list(c_grid).index(cchk)]
        out.update({"L_factor": Lf, "L_linear": Ll, "check_c": cchk, "check_hook_q1": Lchk, "check_factor": Lf_chk,
                    "check_abs_diff": abs(Lchk - Lf_chk)})
        for arm, Ls in (("factor", Lf), ("linear", Ll)):
            a, b, cstar = _fit(c_grid, Ls, L0, fit_cmax)
            out[f"fit_{arm}"] = {"a": a, "b": b, "c_star": cstar,
                                 "c_grid_argmin": float(c_grid[int(np.argmin(Ls))])}
        out["b_product_share"] = (out["fit_factor"]["b"] - out["fit_linear"]["b"]) / out["fit_factor"]["b"]
        rec["dirs"][tag] = out
        log({"event": "product_line_dir", "dir": tag, **{k: v for k, v in out.items()
                                                           if not isinstance(v, list)}, "sec": time.time() - t0})
    return rec


def write(rec, path):
    with open(path, "w") as f:
        json.dump(rec, f, indent=1)
