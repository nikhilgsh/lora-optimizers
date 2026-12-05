"""Finite-sample estimators of the batch-level d-side second moment at a FROZEN checkpoint: what does using the
per-micro-batch / per-sequence gradient rows buy over the outer product of the batch sum?

PREDICTION (the coordinator's, written before running): the top-256 basis of the per-sequence estimator E2 at n batches
is as close to the population as E0's at 8-16 n batches on B sides; a smaller factor on A sides.

SETTING. One B16 step = B = 16 sequences in m = 4 micro-batches of 4. Unit gradients g_u (rows r x d: g_A, or g_Bᵀ; in
the units of the step gradient, Σ_{u in batch} g_u = G_b, the batch rows the optimizer's sketch sees, Z = G / √r).
Write v_u = m_u g_u (m_u units per batch) for the unit's own mean-loss gradient: E v = μ, Cov(v) = Σ_c / c for units of
c sequences (rows summed: Σ_c = E[(h - μ)ᵀ(h - μ)], h a single sequence's gradient), so
    T* = E[G_bᵀG_b] = μᵀμ + Σ_c / B           (mean part + covariance part; / r throughout).
Estimators from n batches (all unbiased for T* at frozen θ under i.i.d. sequences):
  E0   (1/n) Σ_b G_bᵀG_b = ḡᵀḡ + (1/n) Σ_b (G_b - ḡ)ᵀ(G_b - ḡ): the covariance part from the BETWEEN-batch scatter of
       n batch means (n - 1 degrees of freedom). E0ema: the same with weights ∝ b^j, b = 0.99², newest first.
  E1w  micro-batch units (m_u = 4), WITHIN-batch deviations only: Ŝ = m_u² / (n (m_u - 1)) Σ_b [Σ_u g_uᵀg_u - G_bᵀG_b / m_u]
       estimates Cov(v) with n (m_u - 1) degrees of freedom; Cov(v) / m_u = Σ_c / B and Cov(ḡ) = Ŝ / (n m_u), hence
           T̂ = ḡᵀḡ + (1 - 1/n) Ŝ / m_u.
       (Inside ONE batch the unbiased recombination G_bᵀG_b - Ŝ_b/m_u + Ŝ_b/m_u is E0 identically: the gain comes only
       from averaging the mean part as ḡᵀḡ over batches, with its Ŝ / (n m_u) bias removed.)
  E2w  the same with single-sequence units (m_u = 16): n (B - 1) degrees of freedom.
  E1p / E2p  pooled U-statistic over all n m_u units (dside_kl_fit.ustat_T with accum = m_u): n m_u - 1 degrees of
       freedom; uses between-batch scatter too (the form the truth generator itself uses with micro-batch units).
Per-sequence gradients here come from the generator's per-token hooks on lora_A / lora_B (x_t, e_t = ∂L/∂(A x_t);
z_t = A x_t, δ_t = ∂L/∂(B z_t)): g_A,s = Σ_{t in s} e_t x_tᵀ, g_B,s = Σ_{t in s} δ_t z_tᵀ, one extra (r x d) product per
sequence and side and no extra backward pass.

gen:    python scripts/diag/pop_truth_estimators.py gen --ckpt <ckpt_stepN> --out_dir <ceph dir> --n_draws 128
        writes chunk sums (8 batches each) of Σ G_bᵀG_b, Σ_u g_uᵀg_u (micro-batch and sequence units), Σ G_b per side.
        Also batch_rows.pt (every batch's rows G_b) and the E0 EMA at n = 64, 128 (meta.pt).
Scoring and the population split: scripts/diag/pop_truth_estimators_score.py.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import draw_loader, load_frozen, mm32  # noqa: E402
from metric_vs_truth import _NoStep  # noqa: E402

SIDES = "3.up_proj.B,3.gate_proj.B,3.q_proj.A,3.q_proj.B,3.v_proj.B"
CHUNK = 8
NS = (8, 16, 32, 64, 128)


def gen(a):
    from lora_playground.training_kernel import run_one_train_step

    t0 = time.time()
    dev = torch.device("cuda")
    want = [tuple(s.split(".")) for s in a.sides.split(",")]
    layers = sorted({int(w[0]) for w in want})
    fz = load_frozen(a.ckpt, layers, dev)
    ra, bare, model, opt, idx, names = (fz[k] for k in ("ra", "bare", "model", "opt", "idx", "names"))
    step_T = int(opt.pair_state[0]["step"])
    accum = ra.grad_accum_steps
    dl, start = draw_loader(ra, a.n_draws, a.data_offset)
    it = iter(dl)
    model.train()
    by_w = {id(m.weight): m for m in bare.modules() if isinstance(m, torch.nn.Linear)}
    sel = {}                                    # (pair, side) -> spec
    for L, mod, s in want:
        i = [i_ for i_ in idx if names[i_][:2] == (int(L), mod)]
        assert len(i) == 1, (L, mod)
        sel[(i[0], s)] = f"{L}.{mod}.{s}"
    acc, cur = {}, {}
    b_ema = float(ra.curvature_beta) ** int(ra.lowrank_sketch_stride)

    def zero(key, d, r):
        acc[key] = dict(A0=torch.zeros(d, d, device=dev), Hm=torch.zeros(d, d, device=dev),
                        Hs=torch.zeros(d, d, device=dev), S=torch.zeros(r, d, device=dev))

    ema = {}
    for (i, s) in sel:
        A, B = opt.pairs[i]
        r, d = A.shape[0], (A.shape[1] if s == "A" else B.shape[0])
        zero((i, s), d, r)
        ema[(i, s)] = torch.zeros(d, d, device=dev)
        cur[(i, s)] = dict(G=torch.zeros(r, d, device=dev), units=0)

    def fold(key, rows_seq):
        """rows_seq (n_seq, r, d): the per-sequence rows of one micro-batch."""
        c, ac = cur[key], acc[key]
        for g in rows_seq:
            ac["Hs"].add_(mm32(g.T, g))
        gm = rows_seq.sum(0)
        ac["Hm"].add_(mm32(gm.T, gm))
        c["G"].add_(gm)
        c["units"] += rows_seq.shape[0]

    handles = []
    for (i, s) in sel:
        mod_ = by_w[id(opt.pairs[i][0 if s == "A" else 1])]

        def fwd(m, inp, out, key=(i, s)):
            x = inp[0].detach()
            if out.requires_grad:
                def bwd(g, x=x, key=key):
                    g = g.detach()
                    rows = []
                    for q in range(x.shape[0]):
                        xs, gs = x[q].float(), g[q].float()
                        # A: e_sᵀ x_s (r x d_in); B: (δ_sᵀ z_s)ᵀ = z_sᵀ δ_s (r x d_out)
                        rows.append(mm32(gs.T, xs) if key[1] == "A" else mm32(xs.T, gs))
                    fold(key, torch.stack(rows))
                out.register_hook(bwd)
        handles.append(mod_.register_forward_hook(fwd))

    lora = [p for A, B in opt.pairs for p in (A, B)]
    nostep = _NoStep(lora)
    os.makedirs(a.out_dir, exist_ok=True)
    meta = dict(step=step_T, accum=accum, batch_size=ra.batch_size, lora_r=ra.lora_r, data_start=start, chunk=CHUNK,
                sides={f"{i}|{s}": v for (i, s), v in sel.items()}, b_ema=b_ema, gnorms=[], unit_relerr=None)
    ema_out, Gb = {}, {}
    for n in range(a.n_draws):
        _, _, it, _ = run_one_train_step(model, nostep, it, dl, grad_accum_steps=accum, max_grad_norm=None, device=dev)
        with torch.no_grad():
            meta["gnorms"].append(torch.linalg.vector_norm(
                torch.stack([torch.linalg.vector_norm(p.grad.float()) for p in lora])).item())
            for key, c in cur.items():
                i, s = key
                G = c["G"]
                assert c["units"] == accum * ra.batch_size, c["units"]
                if n == 0:          # the unit rows must sum to .grad
                    ref = opt.pairs[i][0].grad.float() if s == "A" else opt.pairs[i][1].grad.float().T
                    err = ((G - ref).norm() / ref.norm()).item()
                    meta["unit_relerr"] = max(meta["unit_relerr"] or 0.0, err)
                    assert err < 1e-3, (sel[key], err)
                GG = mm32(G.T, G)
                acc[key]["A0"].add_(GG)
                acc[key]["S"].add_(G)
                Gb.setdefault(sel[key], []).append(G.cpu().clone())      # the batch rows themselves (r x d)
                ema[key].mul_(b_ema).add_(GG, alpha=1.0 - b_ema)
                c["G"] = torch.zeros_like(G)
                c["units"] = 0
        if (n + 1) % CHUNK == 0:
            j = (n + 1) // CHUNK - 1
            torch.save({sel[k]: {x: v.cpu() for x, v in ac.items()} for k, ac in acc.items()},
                       os.path.join(a.out_dir, f"chunk{j:02d}.pt"))
            for key, ac in acc.items():
                for v in ac.values():
                    v.zero_()
            print(json.dumps({"event": "chunk", "n": n + 1, "gnorm": meta["gnorms"][-1],
                              "unit_relerr": meta["unit_relerr"], "sec": time.time() - t0}), flush=True)
        if (n + 1) in (64, 128):
            ema_out[n + 1] = {sel[k]: v.cpu().clone() for k, v in ema.items()}
    torch.save(dict(meta=meta, ema=ema_out), os.path.join(a.out_dir, "meta.pt"))
    torch.save({k: torch.stack(v) for k, v in Gb.items()}, os.path.join(a.out_dir, "batch_rows.pt"))
    print(json.dumps({"event": "saved", "dir": a.out_dir, "chunks": a.n_draws // CHUNK, "sec": time.time() - t0}),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--ckpt", required=True)
    g.add_argument("--out_dir", required=True)
    g.add_argument("--sides", default=SIDES)
    g.add_argument("--n_draws", type=int, default=128)
    g.add_argument("--data_offset", type=int, default=320_000)
    a = ap.parse_args()
    gen(a)


if __name__ == "__main__":
    main()
