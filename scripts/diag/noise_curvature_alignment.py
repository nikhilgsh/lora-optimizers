"""Does the minibatch-gradient noise covariance C track the Gauss-Newton curvature G, in LoRA factor space?

At one checkpoint, restricted to the factors (A_i, B_i) of the matrices of one transformer layer (all other adapters
merged into the base weights and frozen):

  x = (B^T G_W, G_W A^T)     factor gradient of the mean-token loss of one draw (accum x batch sequences)
  C = Cov_draws[x]           noise covariance at the production minibatch
  G = J_f^T G_W J_f          Gauss-Newton matrix of the mean masked-token cross entropy on fixed contexts, mapped to
                             factor space by J_f(dA, dB) = B dA + dB A (exact linear map of the factor tangent)

Directions (each unit norm in factor space):
  top_G  top-k Ritz vectors of G (Lanczos, nlalib.lanczos_full) on context set S_A
  top_C  top-k eigenvectors of C from draw set D1
  mean   the mean factor gradient over all draws
  rand   Gaussian directions
Each direction u is MEASURED on held-out data: g(u) = u^T G u on context set S_B, c(u) = u^T C u on draw set D2.
Reported: enrichment eg(u) = g(u) / mean_rand g and ec(u) = c(u) / mean_rand c (the random mean estimates tr/P),
the overlap ||U_C^T U_G||_F^2 / k of the two top-k subspaces, and the log-log slope of c on g over all directions.
If C tracks G (C proportional to G), top_G directions are enriched in noise by about as much as in curvature and
vice versa, and the slope is about 1.

Self-checks printed before the run: symmetry u.(Gv) = v.(Gu) and the JVP quad form u^T G u = u.(Gu).

Usage (GPU): python scripts/diag/noise_curvature_alignment.py --ckpt <ckpt_stepN dir> --layer 8 --out <json>
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from datasets import load_from_disk
from safetensors.torch import load_file
from torch.func import functional_call
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

from lora_playground.data import PackingCollator
from nlalib.lanczos import lanczos_full

MODULES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def load_adapter(ckpt, dev):
    """{module name: (B, A)} fp32 from a train.py checkpoint's PEFT adapter dir."""
    cfg = json.load(open(os.path.join(ckpt, "adapter", "adapter_config.json")))
    assert cfg["lora_alpha"] == cfg["r"], "merged weight assumes PEFT scale alpha/r = 1"
    sd = load_file(os.path.join(ckpt, "adapter", "adapter_model.safetensors"))
    out = {}
    for k in sd:
        if k.endswith("lora_A.weight"):
            name = k[len("base_model.model."):-len(".lora_A.weight")]
            out[name] = (sd[k.replace("lora_A", "lora_B")].to(dev, torch.float32), sd[k].to(dev, torch.float32))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--layer", type=int, default=8)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--n_draws", type=int, default=48, help="draws per set (D1 selects, D2 measures)")
    ap.add_argument("--n_ctx", type=int, default=16, help="sequences per GN context set (S_A selects, S_B measures)")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--lanczos", type=int, default=48)
    ap.add_argument("--n_rand", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:7.0f}s] {s}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules()); body = model.model
    fac = load_adapter(a.ckpt, dev)
    assert len(fac) == 112, len(fac)
    for n, (B, A) in fac.items():                       # merge every adapter; the selected ones become leaves below
        mods[n].weight.data += B @ A
    names = [f"model.layers.{a.layer}.{m}" for m in MODULES]
    shapes = [(fac[n][1].shape, fac[n][0].shape) for n in names]          # (A shape, B shape)
    sizes = [sa.numel() + sb.numel() for sa, sb in shapes]
    P = sum(sizes); r = fac[names[0]][1].shape[0]
    W = {n: mods[n].weight.data for n in names}
    key = {n: n[len("model."):] + ".weight" for n in names}
    log(f"layer {a.layer}: {len(names)} matrices, r {r}, factor dim P = {P/1e6:.2f}M")

    def to_factor(gW):          # J_f^T: dict of weight-space matrices -> flat factor vector
        parts = []
        for n in names:
            B, A = fac[n]
            parts += [(B.T @ gW[n]).flatten(), (gW[n] @ A.T).flatten()]
        return torch.cat(parts)

    def to_weight(v):           # J_f: flat factor vector -> dict of weight-space tangents B dA + dB A
        out, at = {}, 0
        for n, (sa, sb) in zip(names, shapes):
            B, A = fac[n]
            dA = v[at:at + sa.numel()].view(sa); at += sa.numel()
            dB = v[at:at + sb.numel()].view(sb); at += sb.numel()
            out[n] = B @ dA + dB @ A
        return out

    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    coll = PackingCollator(seq_length=a.seq, mask_dtype=torch.float32)

    def loader(seed, bs):
        return iter(DataLoader(ds, batch_size=bs, shuffle=True, generator=torch.Generator().manual_seed(seed),
                               drop_last=True, collate_fn=coll))

    def split(b):
        c = {k: v.to(dev) for k, v in b.items()}
        lb = c.pop("labels")[:, 1:]
        return c, lb, lb != -100

    def logits_fn(Wd, c, m):
        params = {key[n]: Wd[n] for n in names}
        with torch.autocast("cuda", dtype=torch.bfloat16), sdpa_kernel(SDPBackend.MATH):
            h = functional_call(body, params, args=(), kwargs=c).last_hidden_state[:, :-1]
            return model.lm_head(h[m]).float()

    # ---------------- noise draws: D1 (select), D2 (measure) ----------------
    it = loader(0, a.batch)

    def draw():
        leaves = {n: W[n].clone().requires_grad_(True) for n in names}
        bs = [next(it) for _ in range(a.accum)]
        tot = None; ntot = sum(int((b["labels"][:, 1:] != -100).sum()) for b in bs)
        for b in bs:
            for i in range(b["input_ids"].shape[0]):
                c, lb, m = split({k: v[i:i + 1] for k, v in b.items()})
                l = torch.nn.functional.cross_entropy(logits_fn(leaves, c, m), lb[m], reduction="sum") / ntot
                gs = torch.autograd.grad(l, [leaves[n] for n in names])
                tot = gs if tot is None else [x + y for x, y in zip(tot, gs)]
        return to_factor({n: g for n, g in zip(names, tot)})

    Z = torch.empty(2 * a.n_draws, P, device=dev)
    for d in range(2 * a.n_draws):
        Z[d] = draw()
        if d in (0, 2 * a.n_draws - 1) or (d + 1) % 16 == 0:
            log(f"draw {d + 1}/{2 * a.n_draws}")
    Z1, Z2 = Z[:a.n_draws], Z[a.n_draws:]
    gbar = Z.mean(0)
    Z1c = Z1 - Z1.mean(0); Z2c = Z2 - Z2.mean(0)
    K = (Z1c.double() @ Z1c.double().T)
    ev, evec = torch.linalg.eigh(K)
    top = torch.argsort(ev, descending=True)[:a.k]
    U_C = (Z1c.T.double() @ evec[:, top]) / ev[top].clamp_min(1e-300).sqrt()      # P x k, orthonormal
    U_C = U_C.float()

    def c_quad(u):              # held-out noise variance along u (unbiased, D2)
        s = (Z2c @ u).double()
        return (s.square().sum() / (a.n_draws - 1)).item()

    # ---------------- GN operator on fixed contexts ----------------
    def contexts(seed):
        it2 = loader(seed, 1)
        bs = [split(next(it2)) for _ in range(a.n_ctx)]
        return bs, sum(int(m.sum()) for _, _, m in bs)

    S_A, nA = contexts(1)
    S_B, nB = contexts(2)

    def hess_act(lg, dz):       # softmax Hessian action H_t dz per token
        p = torch.softmax(lg, -1)
        return p * dz - p * (p * dz).sum(-1, keepdim=True)

    def gn(v, S, ntok):         # G v in factor space
        dW = to_weight(v.float())
        acc = torch.zeros(P, device=dev, dtype=torch.float64)
        for c, lb, m in S:
            with torch.no_grad():
                lg, dz = torch.func.jvp(lambda Wd: logits_fn(Wd, c, m), (W,), (dW,))
                wout = hess_act(lg, dz) / ntok
                del lg, dz
            leaves = {n: W[n].clone().requires_grad_(True) for n in names}
            out = (logits_fn(leaves, c, m) * wout).sum()
            gs = torch.autograd.grad(out, [leaves[n] for n in names])
            acc += to_factor({n: g for n, g in zip(names, gs)}).double()
            del wout, out, gs
        return acc

    def g_quad(u, S=S_B, ntok=nB):  # u^T G u from the JVP alone
        dW = to_weight(u.float()); q = 0.0
        with torch.no_grad():
            for c, lb, m in S:
                lg, dz = torch.func.jvp(lambda Wd: logits_fn(Wd, c, m), (W,), (dW,))
                p = torch.softmax(lg, -1)
                q += ((p * dz * dz).sum(-1) - (p * dz).sum(-1).square()).double().sum().item()
                del lg, dz, p
        return q / ntok

    # self-checks on two random directions, context set S_A
    gen = torch.Generator(device=dev).manual_seed(123)
    u = torch.randn(P, device=dev, generator=gen); u /= u.norm()
    v = torch.randn(P, device=dev, generator=gen); v /= v.norm()
    Gu, Gv = gn(u, S_A, nA), gn(v, S_A, nA)
    sym = (torch.dot(v.double(), Gu) - torch.dot(u.double(), Gv)).abs().item() / max(abs(torch.dot(v.double(), Gu).item()), 1e-30)
    qf = g_quad(u, S_A, nA); qp = torch.dot(u.double(), Gu).item()
    log(f"self-check: symmetry rel err {sym:.2e}; quad form JVP {qf:.4e} vs product {qp:.4e} (rel {abs(qf - qp)/abs(qp):.2e})")
    assert abs(qf - qp) / abs(qp) < 5e-2, "GN product and JVP quad form disagree"

    t1 = time.time()
    lz = lanczos_full(lambda j, q: gn(q, S_A, nA), torch.randn(P, device=dev, generator=gen).double(), a.lanczos,
                      log=log, log_every=8)
    al, be = lz["alpha"], lz["beta"]
    T = np.diag(al) + np.diag(be[:len(al) - 1], 1) + np.diag(be[:len(al) - 1], -1)
    th, Y = np.linalg.eigh(T)
    order = np.argsort(th)[::-1][:a.k]
    Q = lz["Qg"].float()
    U_G = (Q.T @ torch.tensor(Y[:, order], device=dev, dtype=torch.float32))      # P x k
    res = np.abs(be[-1] * Y[-1, order]) if len(be) >= len(al) else np.zeros(len(order))
    log(f"lanczos {len(al)} steps in {time.time() - t1:.0f}s; top Ritz {th[order][:4]}; residual/theta {(res/th[order])[:4]}")

    # ---------------- held-out measurements ----------------
    R = torch.randn(a.n_rand, P, device=dev, generator=gen); R /= R.norm(dim=1, keepdim=True)
    rows = []
    def meas(kind, i, u):
        u = u / u.norm()
        rows.append(dict(kind=kind, i=i, g=g_quad(u), c=c_quad(u)))
    for i in range(a.n_rand): meas("rand", i, R[i])
    meas("mean", 0, gbar)
    for i in range(a.k): meas("top_G", i, U_G[:, i])
    for i in range(a.k): meas("top_C", i, U_C[:, i])
    log(f"measured {len(rows)} directions")

    g0 = np.mean([x["g"] for x in rows if x["kind"] == "rand"]); c0 = np.mean([x["c"] for x in rows if x["kind"] == "rand"])
    for x in rows:
        x["eg"] = x["g"] / g0; x["ec"] = x["c"] / c0
    Un = U_G / U_G.norm(dim=0, keepdim=True)
    overlap = ((U_C.T @ Un).square().sum() / a.k).item()
    sel = [x for x in rows if x["kind"] != "rand"]
    slope = np.polyfit(np.log([x["eg"] for x in sel]), np.log([x["ec"] for x in sel]), 1)[0]
    per_module = {}
    at = 0
    for n, s in zip(names, sizes):
        per_module[n.split(".")[-1]] = dict(top_G_mass=Un[at:at + s].square().sum(0).mean().item(),
                                            top_C_mass=U_C[at:at + s].square().sum(0).mean().item(),
                                            frac_params=s / P)
        at += s

    def summ(kind):
        xs = [x for x in rows if x["kind"] == kind]
        return dict(eg_median=float(np.median([x["eg"] for x in xs])), ec_median=float(np.median([x["ec"] for x in xs])))
    summary = {k: summ(k) for k in ("rand", "mean", "top_G", "top_C")}
    summary.update(overlap=overlap, overlap_random=a.k / P, loglog_slope_c_on_g=float(slope),
                   ritz_top=th[order].tolist(), ritz_res_rel=(res / th[order]).tolist())
    json.dump(dict(args=vars(a), P=P, n_tok_SA=nA, n_tok_SB=nB, self_check=dict(sym=sym, quad_jvp=qf, quad_prod=qp),
                   summary=summary, per_module=per_module, rows=rows), open(a.out, "w"), indent=1)
    for k in ("top_G", "top_C", "mean", "rand"):
        log(f"{k:6s} median curvature enrichment {summary[k]['eg_median']:.3g}  noise enrichment {summary[k]['ec_median']:.3g}")
    log(f"subspace overlap {overlap:.3g} (random {a.k / P:.1e}); log-log slope of noise on curvature {slope:.3f}")
    print(f"NOISE_CURV_OK {a.out} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
