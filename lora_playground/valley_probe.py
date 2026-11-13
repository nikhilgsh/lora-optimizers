"""River/valley decomposition of the optimizer's actual step at a checkpoint (AMUSE, arXiv:2605.22432, Def. 3.1-3.2).

Restricted to the LoRA factors (A, B) of one transformer layer, at the weights of ``--resume_from``:

  steps      n draws: reload the checkpoint (factors + optimizer state + scheduler), take one real optimizer step on
             fresh training microbatches (production grad_accum), record the factor step s_b = (dA, dB) and the
             unclipped factor gradient g_b. Mean step sbar, mean gradient gbar.
  valley     top-k eigenvectors U of the Gauss-Newton matrix G of the mean masked-token loss in factor space, on
             n_ctx fixed training sequences (Lanczos with full reorthogonalisation, nlalib.lanczos_full). The
             product G v is a JVP of the logits along v followed by a VJP of the softmax-Hessian action.
  reported   for v in {sbar, each s_b, gbar}:
               r_dom(v)  = ||U^T v||^2 / ||v||^2          share of v in the top-k ("valley") directions
               curv(v)   = v^T G v / ||v||^2              curvature the direction sees (stability scale)
             and for the step: the first-order loss decrease per unit step length, split into
               river     = -<gbar, (I - U U^T) sbar> / ||sbar||
               valley    = -<gbar, U U^T sbar> / ||sbar||
             plus the noise part of the step, s_b - sbar, through r_dom.

Diagnostic exit mode: train.py --valley_probe_draws N (with --resume_from) runs this and returns.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from nlalib.lanczos import lanczos_full

from .checkpoint import load_checkpoint
from .optim_diagnostics import snapshot_lora_factors
from .training_kernel import run_one_train_step


def _flat(ts):
    return torch.cat([t.reshape(-1).float() for t in ts])


def valley_probe(*, ckpt, bare_model, model, optimizer, scheduler, pairs, names, train_iter, train_loader,
                 layer, n_draws, accum, max_grad_norm, device, n_ctx, k, lanczos_steps, log):
    t0 = time.time()
    sel = [i for i, n in enumerate(names) if f"layers.{layer}." in n]
    assert sel, f"no LoRA pairs in layer {layer}"
    params = [p for i in sel for p in pairs[i]]          # (A, B) of each selected pair, in order
    sizes = [p.numel() for p in params]
    P = sum(sizes)
    log({"event": "valley_probe_start", "layer": layer, "pairs": [names[i] for i in sel], "P": P,
         "n_draws": n_draws, "grad_accum": accum})

    # ---- steps and gradients of the real optimizer ----
    S = torch.empty(n_draws, P, device=device)
    Gd = torch.empty(n_draws, P, device=device)
    for d in range(n_draws):
        load_checkpoint(ckpt, bare_model=bare_model, optimizer=optimizer, scheduler=scheduler)
        pre = snapshot_lora_factors([pairs[i] for i in sel])
        grads = []

        def grab():
            grads.extend(p.grad.detach().float().clone() for p in params)
        _, _, train_iter, norm_stats = run_one_train_step(model, optimizer, train_iter, train_loader,
                                                          grad_accum_steps=accum, max_grad_norm=max_grad_norm,
                                                          device=device, pre_step_callback=grab)
        gn = norm_stats.get("grad_l2", 0.0)
        unclip = max(1.0, gn / max_grad_norm) if max_grad_norm and max_grad_norm > 0 else 1.0
        with torch.no_grad():
            after = [p.detach().float() for p in params]
            before = [t.float() for ab in pre for t in ab]
            S[d] = _flat([a - b for a, b in zip(after, before)])
            Gd[d] = _flat(grads) * unclip
        del pre, grads
        log({"event": "valley_probe_draw", "draw": d, "step_norm": S[d].norm().item(), "sec": time.time() - t0})
    lr = scheduler.get_last_lr()[0]
    load_checkpoint(ckpt, bare_model=bare_model, optimizer=optimizer, scheduler=scheduler)   # weights at the checkpoint
    basis = _basis_energy(optimizer, pairs, sel, params, sizes, Gd, device) if n_draws > 1 else None
    if basis is not None:
        log({"event": "valley_probe_basis", **basis["total"]})

    # ---- Gauss-Newton operator on this layer's factors ----
    ctx = []
    while len(ctx) < n_ctx:
        try:
            b = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            b = next(train_iter)
        for j in range(b["input_ids"].shape[0]):
            if len(ctx) < n_ctx:
                ctx.append({kk: v[j:j + 1].to(device) for kk, v in b.items()})
    ntok = sum(int((c["labels"][:, 1:] != -100).sum()) for c in ctx)
    pname = {id(p): n for n, p in bare_model.named_parameters()}
    keys = [pname[id(p)] for p in params]

    def split(v):
        out, at = [], 0
        for p, s in zip(params, sizes):
            out.append(v[at:at + s].view_as(p).to(p.dtype)); at += s
        return out

    def logits_of(c, override=None):
        kw = {kk: v for kk, v in c.items() if kk != "labels"}
        m = c["labels"][:, 1:] != -100
        with torch.autocast("cuda", dtype=torch.bfloat16), sdpa_kernel(SDPBackend.MATH):
            if override is None:
                out = bare_model(**kw).logits
            else:
                out = torch.func.functional_call(bare_model, override, args=(), kwargs=kw).logits
        return out[:, :-1][m].float()

    def gn(v):
        tang = split(v.float())
        acc = torch.zeros(P, device=device, dtype=torch.float64)
        for c in ctx:
            with torch.no_grad():
                lg, dz = torch.func.jvp(lambda *ps: logits_of(c, dict(zip(keys, ps))),
                                        tuple(p.detach() for p in params), tuple(tang))
                pr = torch.softmax(lg, -1)
                w = (pr * dz - pr * (pr * dz).sum(-1, keepdim=True)) / ntok
                del lg, dz, pr
            out = (logits_of(c) * w).sum()
            gs = torch.autograd.grad(out, params)
            acc += _flat(gs).double()
            del w, out, gs
        return acc

    gen = torch.Generator(device=device).manual_seed(0)
    u = torch.randn(P, device=device, generator=gen)
    Gu = gn(u)
    quad = torch.dot(u.double(), Gu).item()
    log({"event": "valley_probe_gn_check", "uGu": quad, "positive": quad > 0, "sec": time.time() - t0})
    assert quad > 0, "Gauss-Newton quadratic form must be positive"
    lz = lanczos_full(lambda j, q: gn(q), torch.randn(P, device=device, generator=gen).double(), lanczos_steps)
    al, be = lz["alpha"], lz["beta"]
    T = np.diag(al) + np.diag(be[:len(al) - 1], 1) + np.diag(be[:len(al) - 1], -1)
    th, Y = np.linalg.eigh(T)
    order = np.argsort(th)[::-1][:k]
    U = (lz["Qg"].float().T @ torch.tensor(Y[:, order], device=device, dtype=torch.float32))
    U = torch.linalg.qr(U)[0]

    def rdom(v):
        n2 = v.square().sum().item()
        return (U.T @ v).square().sum().item() / n2 if n2 > 0 else float("nan")

    def curv(v):
        n2 = v.square().sum().item()
        return torch.dot(v.double(), gn(v)).item() / n2 if n2 > 0 else float("nan")

    sbar, gbar = S.mean(0), Gd.mean(0)
    sproj = U @ (U.T @ sbar)
    nrm = sbar.norm().item()
    noise = S - sbar
    res = dict(layer=layer, P=P, lr=lr, n_draws=n_draws, grad_accum=accum, n_ctx=n_ctx, ntok=ntok, k=k,
               ritz_top=th[order].tolist(),
               step=dict(norm=nrm, r_dom=rdom(sbar), curv=curv(sbar),
                         river=-torch.dot(gbar, sbar - sproj).item() / nrm,
                         valley=-torch.dot(gbar, sproj).item() / nrm),
               draw_r_dom=[rdom(S[d]) for d in range(n_draws)],
               noise_r_dom=float(np.mean([rdom(noise[d]) for d in range(n_draws)])) if n_draws > 1 else None,
               # floor drivers: per-draw noise part d_b = s_b - sbar. noise_curv_energy = mean_b d_b^T G d_b
               # (= 2 x the expected first-order-free loss rise from the noise per step); noise_norm2 = mean ||d_b||^2
               noise_curv_energy=(float(np.mean([torch.dot(noise[d].double(), gn(noise[d])).item()
                                                 for d in range(n_draws)])) if n_draws > 1 else None),
               noise_norm2=float(noise.square().sum(1).mean().item()) if n_draws > 1 else None,
               step_curv_energy=torch.dot(sbar.double(), gn(sbar)).item(),
               cos_step_grad=-torch.dot(gbar, sbar).item() / (nrm * gbar.norm().item()),
               gbar_norm=gbar.norm().item(),
               grad=dict(r_dom=rdom(gbar), curv=curv(gbar)),
               random_r_dom=k / P, basis=basis, sec=time.time() - t0)
    log({"event": "valley_probe", **{kk: v for kk, v in res.items() if kk not in ("draw_r_dom", "ritz_top")}})
    return res


def _energies(X):
    """X: (n, m) per-draw vectors. Unbiased (mean energy ||E x||^2, per-draw noise energy E||x - E x||^2)."""
    n = X.shape[0]
    xb = X.mean(0)
    noise = (X - xb).square().sum(1).sum().item() / (n - 1)
    return max(xb.square().sum().item() - noise / n, 0.0), noise


@torch.no_grad()
def _basis_energy(optimizer, pairs, sel, params, sizes, Gd, device):
    """Is the low-rank metric's retained subspace mostly gradient noise or gradient signal?

    For each selected pair and side with a stored basis U (d x k, kl-lowrank-polar-lora, coordinates whitened by
    its diagonal Dw), the per-draw factor gradient is put in those coordinates with its d-side as the row space,
    X_b = g_b Dw^-1/2 (A side: g = grad A, r x d_in; B side: g = grad B^T, r x d_out), and split into
    mean energy ||E X U||^2 and noise energy E||(X - E X) U||^2 (unbiased over draws), against the same split
    over the whole space and over a random k-dimensional subspace. The C_B^-1 whitening on the r side that the
    optimizer's statistic also applies is omitted (it reweights rows, not the d-side subspace)."""
    ps = getattr(optimizer, "pair_state", None)
    if not ps or "lrUq_A" not in ps.get(sel[0], {}):
        return None
    from .optim import LowRankCurvatureWhitenLoRA as LR
    offs = np.r_[0, np.cumsum(sizes)]
    gen = torch.Generator(device=device).manual_seed(1)
    rows, tot = [], {}
    for j, i in enumerate(sel):
        A, B = pairs[i]
        gA = Gd[:, offs[2 * j]:offs[2 * j + 1]].view(-1, *A.shape)            # n x r x d_in
        gB = Gd[:, offs[2 * j + 1]:offs[2 * j + 2]].view(-1, *B.shape)        # n x d_out x r
        e = ps[i]
        for side, g in (("A", gA), ("B", gB.transpose(1, 2))):
            d = g.shape[2]
            U = LR._dq8(e[f"lrUq_{side}"].unsqueeze(0).to(device), e[f"lrUs_{side}"].unsqueeze(0).to(device), d)[0].float()
            U = torch.linalg.qr(U)[0]
            X = g * e[f"lrDw_{side}"].to(device).float().rsqrt().view(1, 1, d)
            k = U.shape[1]
            Q = torch.linalg.qr(torch.randn(d, k, device=device, generator=gen))[0]
            r = {"pair": i, "side": side, "d": d, "k": k}
            for tag, M in (("U", U), ("rand", Q)):
                m, nz = _energies((X @ M).flatten(1))
                r[f"mean_{tag}"], r[f"noise_{tag}"] = m, nz
            m, nz = _energies(X.flatten(1))
            r["mean_all"], r["noise_all"] = m, nz
            rows.append(r)
            for key in ("mean_U", "noise_U", "mean_rand", "noise_rand", "mean_all", "noise_all"):
                tot[key] = tot.get(key, 0.0) + r[key]
    for tag in ("U", "rand", "all"):
        m, nz = tot[f"mean_{tag}"], tot[f"noise_{tag}"]
        tot[f"mean_frac_{tag}"] = m / (m + nz) if m + nz > 0 else float("nan")
    tot["U_share_of_noise"] = tot["noise_U"] / tot["noise_all"]
    tot["U_share_of_mean"] = tot["mean_U"] / tot["mean_all"] if tot["mean_all"] > 0 else float("nan")
    return {"total": tot, "per_side": rows}


def write(res, path):
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
