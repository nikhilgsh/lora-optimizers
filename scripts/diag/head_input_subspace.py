"""Do different attention heads' full-weight gradients want different INPUT subspaces (is LoRA's shared A a bottleneck)?

SETUP. For a projection W (d_out x d_in, d_out = n_heads x head_dim) hook the module input x_t and the output gradient
e_t = ∂L/∂(W x_t + LoRA(x_t)) (same for base and adapter). Head h's full-weight microbatch gradient is
    G_{h,i} = Σ_{t in microbatch i} e_{t,h} x_tᵀ          (head_dim x d_in)
and the B128 per-head input second moment is
    Q_h = E[G_hᵀ G_h],  G_h = Σ_{i=1..accum} G_{h,i}       (one B128 optimizer-step gradient)
estimated from M fresh microbatches by the same U-statistic as dside_kl_fit.ustat_T (accum E[G_iᵀG_i] +
accum(accum-1) E[G_iᵀG_j]_(i≠j)). Split halves = even / odd microbatches (Q_h^0, Q_h^1). U_h^(k) = top-k eigvecs.

QUANTITIES per (layer, module), k ∈ {8, 16, 64} (random baseline of every overlap: k / d_in):
  split_k   same-head split-half overlap  mean_h  subspace_overlap(U_h^0, U_h^1)            (noise ceiling)
  cross_k   cross-head overlap at the same noise level  mean_{h≠h'} subspace_overlap(U_h^0, U_h'^1)
  rho_k     cross_k / split_k  (1: heads want the same top-k inputs as far as the data can tell)
  erank     effective rank (nlalib.spd.effective_rank) of each Q_h (mean over heads) and of Σ_h Q_h (the union)
  capA      tr(P_A Q_h)/tr(Q_h), P_A = projector on the row span of the checkpoint's lora_A (r rows; random r/d_in)
  own_k     the same capture by head h's own top-k subspace, cross-validated (U from one half scored on the other
            half's Q, averaged both ways): k = r/H (the parameter-matched per-head rank), 16, r
  uni_r     capture by the top-r eigvecs of Σ_h Q_h (the best shared r-dim input space for total energy), cross-validated
The hooks are checked once: lora_B.grad must equal scaling · (Σ_i G_i) Aᵀ (relative error < 1e-3).

Usage (GPU): python scripts/diag/head_input_subspace.py --ckpt <ckpt_stepN> --acc_out <ceph .pt> --out <json>
             python scripts/diag/head_input_subspace.py --acc_in <ceph .pt> --out <json>        (rescore)
             python scripts/diag/head_input_subspace.py --summarize results/head_input_subspace
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import mm32, ustat_T  # noqa: E402
from metric_vs_truth import _NoStep, run_args  # noqa: E402

from nlalib.spd import effective_rank  # noqa: E402
from nlalib.subspace import energy_capture, offdiag_mean, pairwise_overlap  # noqa: E402

KS = (8, 16, 64)
MODS = ("q_proj", "k_proj", "v_proj")

# Verdict thresholds (fixed before the run).
SAME_RHO, SAME_CAP = 0.8, 0.8          # not a bottleneck: rho_16 >= 0.8 and capA >= 0.8 own_r
BOT_RHO, BOT_ERANK, BOT_CAP = 0.5, 3.0, 0.6   # bottleneck: rho_16 <= 0.5, erank(ΣQ)/mean erank(Q_h) >= 3, capA <= 0.6 own_r


# ── scoring (CPU-testable) ─────────────────────────────────────────────────────

def eig_desc(Q):
    lam, V = torch.linalg.eigh(0.5 * (Q + Q.mT))
    return lam.flip(-1), V.flip(-1)


def score_module(Q, Q0, Q1, A, r):
    """Q, Q0, Q1: (H, d, d) float64 per-head second moments (all data / even / odd halves); A: (r, d) lora_A rows."""
    H, d, _ = Q.shape
    lam, _ = eig_desc(Q)
    _, V0 = eig_desc(Q0)
    _, V1 = eig_desc(Q1)
    out = dict(H=H, d=d, r=r)
    for k in KS:
        P = pairwise_overlap(V0[..., :k], V1[..., :k])
        split = P.diagonal().mean().item()
        cross = 0.5 * (offdiag_mean(P) + offdiag_mean(P.T))
        out[f"split_{k}"], out[f"cross_{k}"], out[f"rho_{k}"] = split, cross, cross / split
        out[f"rand_{k}"] = k / d
    out["erank_head"] = effective_rank(lam).mean().item()
    lu, _ = eig_desc(Q.sum(0))
    out["erank_union"] = effective_rank(lu).item()
    out["erank_ratio"] = out["erank_union"] / out["erank_head"]
    UA = torch.linalg.qr(A.double().T)[0]                                  # (d, r) orthonormal row span of A
    out["capA_head"] = energy_capture(Q, UA).tolist()
    out["capA"] = sum(out["capA_head"]) / H
    out["capA_rand"] = r / d
    kh = max(1, r // H)
    for name, k in ((f"own{kh}", kh), ("own16", 16), (f"own{r}", r)):
        xv = 0.5 * (energy_capture(Q1, V0[..., :k]) + energy_capture(Q0, V1[..., :k]))
        out[name + "_head"] = xv.tolist()
        out[name] = xv.mean().item()
        out[name + "_insample"] = (lam[:, :k].sum(-1) / lam.sum(-1)).mean().item()
    _, W0 = eig_desc(Q0.sum(0))
    _, W1 = eig_desc(Q1.sum(0))
    out[f"uni{r}"] = (0.5 * (energy_capture(Q1, W0[:, :r]) + energy_capture(Q0, W1[:, :r]))).mean().item()
    out["own_r_key"], out["own_kh_key"], out["uni_key"] = f"own{r}", f"own{kh}", f"uni{r}"
    return out


def verdict(row):
    """'shared' (no bottleneck), 'bottleneck', or 'mixed' from the thresholds above."""
    capr = row["capA"] / row[row["own_r_key"]]
    if row["rho_16"] >= SAME_RHO and capr >= SAME_CAP:
        return "shared"
    if row["rho_16"] <= BOT_RHO and row["erank_ratio"] >= BOT_ERANK and capr <= BOT_CAP:
        return "bottleneck"
    return "mixed"


# ── GPU pass ───────────────────────────────────────────────────────────────────

def gpu_pass(a, t0):
    from datasets import load_from_disk
    from torch.utils.data import DataLoader

    from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
    from lora_playground.data import PackingCollator
    from lora_playground.train import build_model, build_optimizer_from_args, resolve_effective_optimizer
    from lora_playground.training_kernel import run_one_train_step

    dev = torch.device("cuda")
    ra, cmd = run_args(a.ckpt)
    peft, _, svd_rank = build_model(ra, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare, model = peft.bare_model, peft.train_model
    eff, _ = resolve_effective_optimizer(ra)
    opt, _ = build_optimizer_from_args(ra, bare, eff, peft.dense_targets, svd_rank)
    ck = read_checkpoint(a.ckpt)
    apply_checkpoint(ck, bare_model=bare, optimizer=opt)
    step_T = int(opt.pair_state[0]["step"])
    del ck, opt
    cfg = bare.config if hasattr(bare, "config") else bare.base_model.model.config
    n_q, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_q
    heads = {"q_proj": n_q, "k_proj": n_kv, "v_proj": n_kv}

    layers = [int(x) for x in a.layers.split(",")]
    mods = {}
    for name, m in bare.named_modules():
        mt = re.search(r"layers\.(\d+)\.self_attn\.(\w_proj)$", name)
        if mt and int(mt.group(1)) in layers and mt.group(2) in MODS and hasattr(m, "lora_A"):
            mods[(int(mt.group(1)), mt.group(2))] = m
    assert len(mods) == 3 * len(layers), sorted(mods)
    for (L, mn), m in mods.items():
        assert m.base_layer.weight.shape[0] == heads[mn] * hd, (mn, m.base_layer.weight.shape, heads[mn], hd)
    print(json.dumps({"event": "loaded", "step": step_T, "n_q": n_q, "n_kv": n_kv, "head_dim": hd,
                      "sec": time.time() - t0}), flush=True)

    accum, rows_per = ra.grad_accum_steps, ra.batch_size * ra.grad_accum_steps
    ds = load_from_disk(os.path.join(ra.data_dir, "train"))
    n_rows = a.n_draws * rows_per
    start = min(a.data_offset, len(ds) - n_rows)
    ds = ds.select(range(start, start + n_rows))
    dl = DataLoader(ds, batch_size=ra.batch_size, shuffle=False, num_workers=2, drop_last=True,
                    collate_fn=PackingCollator(seq_length=ra.max_seq_length, mask_dtype=torch.bfloat16))
    it = iter(dl)
    model.train()

    acc, nmb, ntok = {}, {}, {}
    for (L, mn), m in mods.items():
        d, H = m.base_layer.weight.shape[1], heads[mn]
        for h in (0, 1):
            acc[(L, mn, f"H{h}")] = torch.zeros(H, d, d, device=dev)
            acc[(L, mn, f"S{h}")] = torch.zeros(H, hd, d, device=dev)
        nmb[(L, mn)] = ntok[(L, mn)] = 0
    handles = []
    for key, m in mods.items():
        H = heads[key[1]]

        def fwd(mod, inp, out, key=key, H=H):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            ntok[key] += x.shape[0]
            if out.requires_grad:
                def bwd(g, x=x, key=key, H=H):
                    e = g.detach().reshape(-1, g.shape[-1]).float()
                    G = mm32(e.T, x).view(H, hd, -1)                        # (H, head_dim, d_in)
                    p = nmb[key] % 2
                    nmb[key] += 1
                    acc[key + (f"H{p}",)].add_(mm32(G.mT, G))
                    acc[key + (f"S{p}",)].add_(G)
                out.register_hook(bwd)
        handles.append(m.register_forward_hook(fwd))

    lora = [p for n, p in bare.named_parameters() if "lora_" in n and p.requires_grad]
    nostep = _NoStep(lora)
    hook_relerr = None
    for n in range(a.n_draws):
        _, _, it, _ = run_one_train_step(model, nostep, it, dl, grad_accum_steps=accum, max_grad_norm=None,
                                         device=dev)
        if n == 0:      # lora_B.grad = scaling · (Σ_i G_i) Aᵀ must hold for the hooked G
            errs = []
            with torch.no_grad():
                for (L, mn), m in mods.items():
                    Gs = (acc[(L, mn, "S0")] + acc[(L, mn, "S1")]).reshape(-1, m.base_layer.weight.shape[1])
                    A, B = m.lora_A["default"].weight.float(), m.lora_B["default"].weight
                    pred = m.scaling["default"] * mm32(Gs, A.T)
                    errs.append(((pred - B.grad.float()).norm() / B.grad.float().norm()).item())
            hook_relerr = max(errs)
            assert hook_relerr < 1e-3, errs
        if n == 0 or (n + 1) % 4 == 0:
            print(json.dumps({"event": "draw", "n": n + 1, "hook_relerr": hook_relerr, "sec": time.time() - t0}),
                  flush=True)
    for hd_ in handles:
        hd_.remove()
    assert len(set(nmb.values())) == 1 and len(set(ntok.values())) == 1, (nmb, ntok)
    M = nmb[next(iter(nmb))]
    meta = dict(step=step_T, ckpt=a.ckpt, N=a.n_draws, M=M, accum=accum, rows_per_draw=rows_per, data_start=start,
                tokens_per_module=ntok[next(iter(ntok))], hook_relerr=hook_relerr, command=cmd, lora_r=ra.lora_r,
                n_q=n_q, n_kv=n_kv, head_dim=hd)
    pay = dict(meta=meta, acc={f"{L}|{mn}|{k}": v.cpu() for (L, mn, k), v in acc.items()},
               A={f"{L}|{mn}": m.lora_A["default"].weight.detach().float().cpu() for (L, mn), m in mods.items()})
    if a.acc_out:
        os.makedirs(os.path.dirname(a.acc_out), exist_ok=True)
        torch.save(pay, a.acc_out)
    return pay


def score(pay, a, t0):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = pay["meta"]
    M, accum, r = meta["M"], meta["accum"], meta["lora_r"]
    m0, m1 = (M + 1) // 2, M // 2
    rows = []
    for key in sorted(pay["A"], key=lambda s: (int(s.split("|")[0]), MODS.index(s.split("|")[1]))):
        L, mn = key.split("|")
        g = lambda k: pay["acc"][f"{key}|{k}"].to(dev).double()
        H0, H1, S0, S1 = g("H0"), g("H1"), g("S0"), g("S1")
        Q0, Q1 = ustat_T(H0, S0, m0, accum, 1), ustat_T(H1, S1, m1, accum, 1)
        Q = ustat_T(H0 + H1, S0 + S1, M, accum, 1)
        del H0, H1
        row = dict(layer=int(L), module=mn, step=meta["step"], M=M, **score_module(Q, Q0, Q1, pay["A"][key].to(dev), r))
        row["verdict"] = verdict(row)
        rows.append(row)
        print(json.dumps({"event": "scored", "layer": L, "module": mn, "rho_16": row["rho_16"], "capA": row["capA"],
                          "sec": time.time() - t0}), flush=True)
        del Q, Q0, Q1
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(meta=meta, rows=rows), open(a.out, "w"), indent=1)


def summarize(d):
    R = sorted((json.load(open(f)) for f in glob.glob(os.path.join(d, "step*.json"))), key=lambda x: x["meta"]["step"])
    L = ["DEFINITIONS. G_h = Σ_t e_{t,h} x_tᵀ: head h's full-weight gradient (e = ∂L/∂(proj output), x = proj input); "
         "Q_h = E[G_hᵀG_h] over B128 steps (U-statistic over M microbatches). U_h^k = top-k eigvecs; halves = even/odd "
         "microbatches. split_k = mean_h ov(U_h^0,U_h^1); cross_k = mean_{h≠h'} ov(U_h^0,U_h'^1); ov = mean cos² of "
         "principal angles (random k/2048); rho = cross/split. erank_h = mean_h erank(Q_h), erank_U = erank(Σ_h Q_h). "
         "capA = mean_h tr(P_A Q_h)/tr(Q_h), P_A = projector on span(lora_A rows), r = 256 (random 0.125). "
         "own_k = mean_h capture of Q_h by head h's own top-k (cross-validated across halves); k = r/H is the "
         "parameter-matched per-head rank (8 for q, 32 for k/v); uni256 = capture by the top-256 of Σ_h Q_h "
         "(best shared 256-dim input space, cross-validated).",
         f"VERDICT RULE (fixed before the run): 'shared' (no bottleneck) if rho_16 >= {SAME_RHO} and capA/own256 >= "
         f"{SAME_CAP}; 'bottleneck' if rho_16 <= {BOT_RHO} and erank_U/erank_h >= {BOT_ERANK} and capA/own256 <= "
         f"{BOT_CAP}; else 'mixed'.", ""]
    for x in R:
        mt = x["meta"]
        L.append(f"step {mt['step']}  ckpt {mt['ckpt']}  M={mt['M']} microbatches ({mt['N']} B128 draws, "
                 f"{mt['tokens_per_module']} tokens), hook relerr {mt['hook_relerr']:.1e}, heads q={mt['n_q']} "
                 f"kv={mt['n_kv']} x {mt['head_dim']}")
        L.append(f"{'L':>3} {'mod':>3} {'H':>3} | " + " ".join(f"{'split/cross/rho '+str(k):>22}" for k in KS)
                 + f" | {'erank_h':>7} {'erank_U':>7} {'U/h':>5} | {'capA':>5} {'own_kh':>6} {'own16':>5} "
                 f"{'own256':>6} {'uni256':>6} {'capA/own256':>11} | verdict")
        for w in x["rows"]:
            L.append(f"{w['layer']:>3} {w['module'][0]:>3} {w['H']:>3} | "
                     + " ".join(f"{w[f'split_{k}']:6.3f}/{w[f'cross_{k}']:6.3f}/{w[f'rho_{k}']:5.2f}   " for k in KS)
                     + f" | {w['erank_head']:7.1f} {w['erank_union']:7.1f} {w['erank_ratio']:5.2f} | "
                       f"{w['capA']:5.3f} {w[w['own_kh_key']]:6.3f} {w['own16']:5.3f} {w[w['own_r_key']]:6.3f} "
                       f"{w[w['uni_key']]:6.3f} {w['capA'] / w[w['own_r_key']]:11.3f} | {w['verdict']}")
        L.append("")
    notes = os.path.join(d, "notes.txt")
    if os.path.exists(notes):
        L += ["NOTES", open(notes).read()]
    open(os.path.join(d, "summary.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--layers", default="3,11")
    ap.add_argument("--n_draws", type=int, default=32)
    ap.add_argument("--data_offset", type=int, default=300_000)
    ap.add_argument("--acc_out", default="")
    ap.add_argument("--acc_in", default="")
    ap.add_argument("--out")
    ap.add_argument("--no_score", action="store_true")
    ap.add_argument("--summarize", default="")
    a = ap.parse_args()
    if a.summarize:
        return summarize(a.summarize)
    t0 = time.time()
    pay = torch.load(a.acc_in, weights_only=False, mmap=True) if a.acc_in else gpu_pass(a, t0)
    if not a.no_score:
        score(pay, a, t0)


if __name__ == "__main__":
    main()
