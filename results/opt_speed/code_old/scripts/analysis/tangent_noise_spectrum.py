"""Gradient signal, gradient noise and curvature spectrum in the tangent space of a saved LoRA adapter.

Question (docs/notes/shared_step_size_central_flow.md, section 6): the noise floor is set by gradient noise in
directions that have curvature. Does that curvature-weighted noise grow with rank like the measured floor, while
the total gradient noise grows faster?

At the merged weights W = W0 + BA of one adapter, the directions the adapter reaches to first order are the
tangent space {dB A + B dA}. With U an orthonormal basis of col(B) and V of row(A), it is parametrized
orthonormally in W-space by theta = (T1, T2) per layer:
    dW = U T1 + (I - U U^T) T2 V^T,   T1: (r_u, d_in),  T2: (d_out, r_v).
The gradient of the training loss with respect to theta at theta = 0 is the W-space gradient projected onto the
tangent space.

Measured, all on training-distribution batches with the training loss (packed sequences, prompt-masked CE):
  g_s         projected gradient of optimizer step s (mean over --accum microbatches of --batch sequences), s < --n_steps
  gbar        mean over steps; signal2 = ||gbar||^2 - sigma2 / n_steps (bias-corrected)
  sigma2      per-step noise energy, sum_s ||g_s - gbar||^2 / (n_steps - 1)
  Lanczos     --k steps of Lanczos on the tangent-projected curvature of the loss on --h_batches fixed microbatches,
              started from gbar, from --n_noise noise vectors g_s - gbar, and from --n_rand isotropic tangent vectors.
              Ritz values and weights give the spectral measure of the curvature as seen by each start vector.
              --curvature hessian: the true Hessian, by finite-difference Hessian-vector products (radius --eps).
              --curvature gn: the Gauss-Newton matrix J^T H_out J (H_out the softmax cross-entropy Hessian in the
              logits; PSD, drops the residual term of the Hessian), exact JVP + VJP products (nlalib.curvature).
Usage:
  python scripts/analysis/tangent_noise_spectrum.py --adapter <...>_pre.safetensors --out results/tangent_noise/<name>.json
"""
import argparse
import json
import os
import re
import time

import torch
from datasets import load_from_disk
from safetensors.torch import load_file
from torch.func import functional_call
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

from lora_playground.data import PackingCollator
from nlalib.curvature import NetworkGN
from nlalib.lanczos import gauss_rule, lanczos_full


def load_factors(path, dev):
    sd = load_file(path)
    out = {}
    for k in sd:
        if k.endswith(".A"):
            name = re.sub(r"^.*?base_model\.model\.", "", k[:-2]).replace("[default]", "")
            out[name] = (sd[k[:-2] + ".B"].to(dev, torch.float32), sd[k].to(dev, torch.float32))
    return out


def orth_basis(M, rtol=1e-5):
    """Orthonormal basis of the column space of M."""
    U, S, _ = torch.linalg.svd(M, full_matrices=False)
    return U[:, S > rtol * S[0]].contiguous()


def tangent_gn(model, body, weights, dim, h_batches, chunk, dev):
    """Gauss-Newton operator of the loss on h_batches in the tangent coordinates theta (at theta = 0), the same
    loss grad() differentiates: mean over microbatches of the per-microbatch token-mean cross entropy. Each
    context is one chunk of `chunk` sequences; its supervised tokens carry weight n_ctx / (len(h_batches) n_tok),
    n_tok the supervised-token count of its microbatch, so with nbar = 1 the operator's mean over contexts is
    that loss."""
    class Tangent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = torch.nn.Parameter(torch.zeros(dim, device=dev))

        def forward(self, b):
            b = {k: v.to(dev) for k, v in b.items()}
            m = b.pop("labels")[:, 1:] != -100
            h = functional_call(body, weights(self.theta), args=(), kwargs=b).last_hidden_state[:, :-1]
            return model.lm_head(h[m])[None]           # (1, supervised tokens, V)

    ctx, n_tok = [], []
    for b in h_batches:
        nt = int((b["labels"][:, 1:] != -100).sum())
        for i in range(0, b["input_ids"].shape[0], chunk):
            ctx.append({k: v[i:i + chunk] for k, v in b.items()})
            n_tok.append(nt)
    mask = [torch.full((1, int((c["labels"][:, 1:] != -100).sum())), len(ctx) / (len(h_batches) * nt))
            for c, nt in zip(ctx, n_tok)]
    return NetworkGN(Tangent(), ctx, None, chunk=1, forward=lambda call, xb: call(xb[0]), mask=mask, nbar=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_qwen25")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--n_steps", type=int, default=16)
    ap.add_argument("--h_batches", type=int, default=2)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--n_noise", type=int, default=2)
    ap.add_argument("--n_rand", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=1, help="sequences per forward pass (memory knob; the loss is token-weighted, so it does not change the result)")
    ap.add_argument("--amp_grad", action=argparse.BooleanOptionalAction, default=True,
                    help="bf16 autocast for the per-step gradient samples; Hessian-vector products are always fp32")
    ap.add_argument("--curvature", choices=["hessian", "gn"], default="hessian",
                    help="operator of the Lanczos runs: 'hessian' = finite-difference Hessian-vector products, "
                         "'gn' = Gauss-Newton products (exact, PSD)")
    ap.add_argument("--eps", type=float, default=0.1, help="finite-difference radius of the HVP, W-space Frobenius "
                                                             "(--curvature hessian only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random_subspace", action="store_true",
                    help="keep the weights W = W0 + B A but replace the adapter's column and row spaces (U, V) by random "
                         "orthonormal bases of the same dimensions: the tangent space of a rank-r matrix in generic position")
    ap.add_argument("--g_device", default=None,
                    help="where the n_steps gradient samples are stored; 'cpu' when n_steps * tangent_dim does not fit on the GPU")
    ap.add_argument("--ch_k", type=int, default=0,
                    help="if > 0: Lanczos of this depth from a random and from a noise start, keeping the basis, and the noise "
                         "variance and signal energy of the step gradients along every Ritz vector (test of noise ~ curvature)")
    ap.add_argument("--smoke_iters", type=int, default=0, help="stop each Lanczos run after this many steps (0 = run all k)")
    ap.add_argument("--noise_only", action="store_true",
                    help="stop after sigma2 / signal2 (no Hessian-vector products, no Lanczos); for the noise-per-direction scan")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    t0 = time.time()

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    fac = load_factors(a.adapter, dev)
    names = sorted(fac)
    W, U, V, shapes = {}, {}, {}, []
    for n in names:
        B, A = fac[n]
        W[n] = mods[n].weight.data + B @ A
        U[n] = orth_basis(B)
        V[n] = orth_basis(A.T)
        if a.random_subspace:
            gen = torch.Generator(device=dev).manual_seed(a.seed + 1000 + len(W))
            U[n] = torch.linalg.qr(torch.randn(U[n].shape, device=dev, generator=gen))[0]
            V[n] = torch.linalg.qr(torch.randn(V[n].shape, device=dev, generator=gen))[0]
        shapes.append(((U[n].shape[1], A.shape[1]), (B.shape[0], V[n].shape[1])))
    sizes = [(s1[0] * s1[1], s2[0] * s2[1]) for s1, s2 in shapes]
    dim = sum(x + y for x, y in sizes)
    rank = fac[names[0]][1].shape[0]
    del fac
    print(f"adapter {a.adapter}: rank {rank}, {len(names)} layers, tangent dim {dim:,}", flush=True)

    body = model.model                      # the transformer without lm_head; adapter names carry its "model." prefix
    assert all(n.startswith("model.") for n in names)

    def weights(theta):
        out, off = {}, 0
        for n, (s1, s2), (z1, z2) in zip(names, shapes, sizes):
            T1 = theta[off:off + z1].view(s1); off += z1
            T2 = theta[off:off + z2].view(s2); off += z2
            T2 = T2 - U[n] @ (U[n].T @ T2)
            out[n[len("model."):] + ".weight"] = W[n] + U[n] @ T1 + T2 @ V[n].T
        return out

    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    g = torch.Generator().manual_seed(a.seed)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, generator=g, drop_last=True,
                    collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32))
    it = iter(dl)
    step_batches = [[next(it) for _ in range(a.accum)] for _ in range(a.n_steps)]
    h_batches = [next(it) for _ in range(a.h_batches)]

    def loss_sum(theta, b, amp):
        """Summed token cross-entropy and token count of one chunk; lm_head runs on labeled positions only."""
        b = {k: v.to(dev) for k, v in b.items()}
        labels = b.pop("labels")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            h = functional_call(body, weights(theta), args=(), kwargs=b).last_hidden_state[:, :-1]
            lb = labels[:, 1:]
            m = lb != -100
            logits = model.lm_head(h[m])
        return torch.nn.functional.cross_entropy(logits.float(), lb[m], reduction="sum"), int(m.sum())

    def grad(theta, batches, amp=False):
        """Gradient of the mean over microbatches of the per-microbatch mean token loss (as grad accumulation does)."""
        tot, loss = torch.zeros(dim, device=dev), 0.0
        for b in batches:
            n_tok = int((b["labels"][:, 1:] != -100).sum())
            for i in range(0, b["input_ids"].shape[0], a.chunk):
                th = theta.detach().clone().requires_grad_(True)
                l, _ = loss_sum(th, {k: v[i:i + a.chunk] for k, v in b.items()}, amp)
                tot += torch.autograd.grad(l, th)[0] / n_tok
                loss += l.item() / n_tok
        return tot / len(batches), loss / len(batches)

    zero = torch.zeros(dim, device=dev)
    gdev = torch.device(a.g_device) if a.g_device else dev
    G, losses = torch.empty(a.n_steps, dim, device=gdev), []
    for s, bs in enumerate(step_batches):
        gs, ls = grad(zero, bs, amp=a.amp_grad)
        G[s] = gs.to(gdev); losses.append(ls)
        del gs
        if s == 0:
            print(f"first step gradient: {time.time() - t0:.1f}s since start, loss {ls:.4f}", flush=True)
            t_first = time.time()
    print(f"gradient samples: {(time.time() - t_first) / max(a.n_steps - 1, 1):.1f}s per step after the first", flush=True)
    gram = (G @ G.T).tolist()               # step-gradient Gram matrix: off-diagonal mean = unbiased ||signal||^2
    gbar = G.mean(0)
    G -= gbar
    xi = G
    sigma2 = xi.square().sum().item() / (a.n_steps - 1)
    mean2 = gbar.square().sum().item()
    signal2 = mean2 - sigma2 / a.n_steps
    print(f"sigma2 {sigma2:.4e}  ||gbar||^2 {mean2:.4e}  signal2 (bias-corrected) {signal2:.4e}  "
          f"snr2 {signal2 / sigma2:.4e}  train loss {sum(losses) / len(losses):.4f}", flush=True)

    if a.noise_only:
        res = dict(args=vars(a), rank=rank, n_layers=len(names), tangent_dim=dim, sigma2=sigma2, mean2=mean2,
                   signal2=signal2, train_loss=sum(losses) / len(losses))
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"NOISE_ONLY_OK {a.out}", flush=True)
        return

    def hvp(v, eps=None):
        eps = a.eps if eps is None else eps
        gp, _ = grad(eps * v, h_batches)
        gm, _ = grad(-eps * v, h_batches)
        return (gp - gm) / (2 * eps)

    if a.curvature == "gn":
        gn = tangent_gn(model, body, weights, dim, h_batches, a.chunk, dev)

        def hvp(v, eps=None):
            return gn.gn_into_grad(v).clone()

    def lanczos(v0, k):
        """Lanczos with full reorthogonalisation (nlalib); Ritz values and weights of the Gauss rule."""
        k = min(k, a.smoke_iters) if a.smoke_iters else k
        out = lanczos_full(lambda j, q: hvp(q.to(torch.float32)), v0, k, dot_dtype=torch.float32)
        al, be = [float(x) for x in out["alpha"]], [float(x) for x in out["beta"]]
        del out
        ritz, weight, _ = gauss_rule(al, be[:len(al) - 1])
        return dict(ritz=ritz.tolist(), weight=weight.tolist(), alpha=al, beta=be)

    def ritz_projections(v0, k, skip):
        """Deep Lanczos from v0; per Ritz vector y_j (Rayleigh quotient theta_j): Gauss weight, noise variance
        y_j^T C y_j estimated from the step gradients (excluding sample `skip` when it is the start vector), and the
        bias-corrected signal energy (gbar . y_j)^2."""
        out = lanczos_full(lambda j, q: hvp(q.to(torch.float32)), v0, k, dot_dtype=torch.float32)
        al, be = [float(x) for x in out["alpha"]], [float(x) for x in out["beta"]]
        Q = out["Qg"][:len(al)]
        theta, w, Uq = gauss_rule(al, be[:len(al) - 1])
        Uq = torch.tensor(Uq, dtype=torch.float32, device=dev)
        px = torch.cat([xi[i:i + 4].to(dev) @ Q.T for i in range(0, a.n_steps, 4)]) @ Uq   # (n, k): noise samples along Ritz vectors
        dof = a.n_steps - 1
        if skip is not None:
            # The start vector is one of the samples: leave it out. The samples are centred on the mean of all
            # n, so the remaining n-1 sum to -xi[skip], which lies along the start vector; recentre them on their
            # own mean, otherwise each Ritz vector gains a spurious ||xi[skip]||^2 * weight / (n-1)^2.
            px = torch.cat([px[:skip], px[skip + 1:]])
            px = px - px.mean(0)
            dof = a.n_steps - 2
        pg = (Q @ gbar.to(dev)) @ Uq
        var = (px.square().sum(0) / dof).tolist()
        sig = (pg.square() - px.square().sum(0) / dof / a.n_steps).tolist()
        del out, Q
        return dict(theta=theta.tolist(), weight=w.tolist(), noise_var=var, signal=sig, alpha=al, beta=be)

    starts = [("signal", gbar)] + [(f"noise{i}", xi[i]) for i in range(a.n_noise)]
    for i in range(a.n_rand):
        z = torch.randn(dim, device=dev, generator=torch.Generator(device=dev).manual_seed(a.seed + 1 + i))
        starts.append((f"rand{i}", z))

    v = xi[0].to(dev); v = v / v.norm()
    if a.curvature == "hessian":
        # finite-difference check: Rayleigh quotient of the first noise vector at eps and 2*eps
        r1 = torch.dot(hvp(v), v).item(); r2 = torch.dot(hvp(v, 2 * a.eps), v).item()
        print(f"HVP check: v^T H v at eps {a.eps:g}: {r1:.5e}, at {2 * a.eps:g}: {r2:.5e}", flush=True)
    else:
        # consistency check: v^T G v from the product (JVP + VJP) and from the JVP alone
        r1 = torch.dot(hvp(v), v).item(); r2 = 2 * float(gn.quad_forms([v])[0])
        print(f"GN check: v^T G v from the product {r1:.5e}, from the JVP alone {r2:.5e}", flush=True)

    res = dict(args=vars(a), rank=rank, n_layers=len(names), tangent_dim=dim, sigma2=sigma2, mean2=mean2,
               signal2=signal2, gram=gram, train_loss=sum(losses) / len(losses), hvp_check=[r1, r2], lanczos={})
    if a.ch_k:
        res["ritz_proj"] = {}
        z = torch.randn(dim, device=dev, generator=torch.Generator(device=dev).manual_seed(a.seed + 101))
        for name, v0, skip in (("rand", z, None), ("noise0", xi[0], 0)):
            t1 = time.time()
            res["ritz_proj"][name] = ritz_projections(v0.to(dev), a.ch_k, skip)
            R = res["ritz_proj"][name]
            print(f"ritz_proj {name}: {len(R['theta'])} Ritz values in [{min(R['theta']):.3g}, {max(R['theta']):.3g}] ({time.time() - t1:.0f}s)", flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
        starts = []
    for name, v0 in starts:
        t1 = time.time()
        res["lanczos"][name] = lanczos(v0.to(dev), a.k)
        L = res["lanczos"][name]
        print(f"{name}: v^T {'H' if a.curvature == 'hessian' else 'G'} v {L['alpha'][0]:.4e}  ritz max {max(L['ritz']):.4e} min {min(L['ritz']):.4e}  "
              f"({time.time() - t1:.0f}s)", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    res["wall_s"] = time.time() - t0
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"TANGENT_NOISE_OK {a.out} wall {res['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
