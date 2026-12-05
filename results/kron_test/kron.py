"""Is the minibatch noise of a LoRA factor gradient Kronecker-separable?  (A1) of docs/notes/polar_step_flow.md §2.

State: lin_cand_lr0.12 ckpt250 (llama32 openmath r256 B16), merged W = W0 + B A (alpha/r = 1), as results/kp_test/kp.py.
Samples: g_b = the B16 factor gradient (4 microbatches x 4 seqs x 2048, token-mean CE / accum, bf16 autocast forward over
fp32 weights) of batch b = 0..191 of kp.py's seed-3 loader (b < 128: test samples, n = 128; b >= 128: basis) (disjoint batches; disjoint from the seed-1/2 shares).
Sides (rows, r x d): A side = rows of g_A = Bᵀ g_W (r x d_in); B side = rows of g_Bᵀ = A g_Wᵀ (r x d_out).
ζ_b = g_b - ḡ, ḡ = mean_b g_b. Every second moment below uses 1/(n-1).

Kronecker model (A1):  E[ζ_ij ζ_kl] = K_r[i,k] K_d[j,l].
  C_r := E[ζ ζᵀ] (r x r, unnormalized)  = K_r tr K_d;   C_d := E[ζᵀ ζ] (d x d, unnormalized) = K_d tr K_r.
  Probe ratio  ρ̃(v,u) := E[(vᵀζu)²] · tr C_r / [(vᵀC_r v)(uᵀC_d u)]   (unit v, u).  Kronecker ⇒ ρ̃ ≡ 1 for every pair.
  (Normalised C_d as in jfun.moments, C_d/tr C_r, gives ρ̃ = E[(vᵀζu)²] / [(vᵀC_r v)(uᵀ C_d_norm u)].)

Test 2 (probes). Pairs: (a) 200 iid Gaussian (v, u); (b) the top-5 and bottom-5 eigenvectors of C_r crossed with the
  top-5 and bottom-5 of C_d (100 pairs). The eigenvectors come from held-out batches n_test..n_noise-1 of the same
  loader at the same state (64 B16 batches): fixed directions independent of the test samples (no selection bias).
  (The shares bar250_s1+s2 exist only for 3 of the 5 sides and sit at w̄ of steps 251-290; they are a cosine
  cross-check of C_r, C_d only.) A second set "insample" uses
  the eigenvectors of the test samples' own C_r, C_d (selection-biased; the null replays the same selection).
  Spread statistic: CV = std/mean of ρ̃ over pairs, min/max. Sampling error: batch bootstrap (B = 400, multinomial
  weights over b, ζ kept centred at the full-sample ḡ), per-pair SE; CV_boot = RMS_pairs(SE/ρ̃) is the CV that pure
  sampling noise would produce.
Test 3 (rearrangement, Van Loan-Pitsianis). P_b = V16ᵀ ζ_b U32 (top-16 C_r eigvecs x top-32 C_d eigvecs, held-out basis),
  vec = 512-dim. Σ = sample covariance (rank ≤ n-1) and Σ_LW = Ledoit-Wolf shrinkage toward (tr Σ/512) I.
  R(Σ)[(i,k),(j,l)] = Σ[(i,j),(k,l)] (16² x 32²); capture = σ1(R)² / ‖R‖_F² (squared-Frobenius fraction of the best
  Kronecker product K_r ⊗ K_d; 1 for exact Kronecker).
Null (test 4): n_null replicates of ζ_sim,b = K_r^1/2 Z_b K_d^1/2 (Z iid N(0,1) r x d), K_r = Ĉ_r, K_d = Ĉ_d / tr Ĉ_r
  from the real samples, same n, re-centred at their own mean; tests 2-3 rerun on each (false-alarm level).
Positive control (detector check): null samples plus a coherent rank-1 term ε_b c v1 u1ᵀ (v1, u1 = top held-out eigvecs,
  ε_b iid N(0,1), c² = (v1ᵀK_r v1)(u1ᵀK_d u1): doubles the top x top variance) -- the failure the prediction names.

run (local A6000 or any >= 40 GB GPU; ~2.5 s per B16 batch on A6000 for 5 sides):
  source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
  python results/kron_test/kron.py collect --n_noise 192 > results/kron_test/collect.log 2>&1
  python results/kron_test/kron.py analyze > results/kron_test/analyze.log 2>&1      # writes results/kron_test/kron.json
Per-batch gradients: /mnt/ceph/users/nghosh/kron_test/<side>.pt  ({"g": (n, r, d) fp32, ...}).
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as Fn

ROOT = "/mnt/home/nghosh/lora"
# results dirs are not packages (bootstrap): jfun.moments (share moment estimator), jfun_accum.adapter_factors
sys.path.insert(0, os.path.join(ROOT, "results/t_vs_gn"))

RUN = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12"
CKPT, SHARES = f"{RUN}/ckpt250", [f"{RUN}/bar250_s1", f"{RUN}/bar250_s2"]
OUT = "/mnt/ceph/users/nghosh/kron_test"
SIDES = [(3, "q_proj", "A"), (3, "v_proj", "B"), (8, "v_proj", "B"), (3, "down_proj", "A"), (8, "o_proj", "B")]
f64 = torch.float64


def sname(L, m, s):
    return f"L{L}_{m}_{s}"


def mod_name(L, m):
    return f"model.layers.{L}.{'mlp' if m in ('gate_proj', 'up_proj', 'down_proj') else 'self_attn'}.{m}"


# ── collect ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def collect(a):
    from datasets import load_from_disk
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM
    from lora_playground.checkpoint import read_checkpoint
    from lora_playground.data import PackingCollator
    from jfun_accum import adapter_factors
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda"); t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    mods_needed = sorted({mod_name(L, m) for L, m, _ in SIDES})
    ck = read_checkpoint(CKPT, adapter_in_memory=True)
    fac = adapter_factors(ck["adapter"], names=set(mods_needed))
    assert set(fac) == set(mods_needed), (sorted(fac), mods_needed)
    fac = {n: (fac[n][0].to(dev), fac[n][1].to(dev)) for n in fac}
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    # ckpt250 holds only the adapter; W0 + B A for the 5 modules carrying a side is all we need, but the other 107
    # adapted modules change the forward: merge every adapter in the checkpoint.
    allfac = adapter_factors(ck["adapter"])
    assert len(allfac) == 112, len(allfac)
    with torch.no_grad():
        for n, (B, A) in allfac.items():
            mods[n].weight.data.add_(B.to(dev) @ A.to(dev))
    for n in mods_needed:
        mods[n].weight.requires_grad_(True)
    ds = load_from_disk(os.path.join(a.data_dir, "train"))
    it = iter(DataLoader(ds, batch_size=a.batch, shuffle=True, generator=torch.Generator().manual_seed(3),
                         drop_last=True, collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32)))
    print(f"model + data loaded {time.time() - t0:.0f}s", flush=True)

    store = {sname(*s): [] for s in SIDES}
    for b in range(a.n_noise):
        tb = time.time()
        for n in mods_needed:
            mods[n].weight.grad = None
        Ls = 0.0
        for _ in range(a.accum):
            c = {k: v.to(dev) for k, v in next(it).items()}
            labels = c.pop("labels")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.model(input_ids=c["input_ids"], attention_mask=c.get("attention_mask"),
                                **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")}
                                ).last_hidden_state[:, :-1]
            lb = labels[:, 1:]; m = lb != -100
            logits = model.lm_head(h[m].float()).float()
            loss = Fn.cross_entropy(logits, lb[m], reduction="sum") / (m.sum() * a.accum)
            loss.backward()
            Ls += loss.item()
            del logits, h, loss
        with torch.no_grad():
            for L, mname, s in SIDES:
                n = mod_name(L, mname); B, A = fac[n]; gW = mods[n].weight.grad
                rows = B.T @ gW if s == "A" else A @ gW.T          # (r, d_in) or (r, d_out)
                store[sname(L, mname, s)].append(rows.float().cpu())
        print(f"b {b} loss {Ls:.5f} {time.time() - tb:.1f}s total {time.time() - t0:.0f}s", flush=True)
    for k, v in store.items():
        g = torch.stack(v)
        torch.save({"g": g, "n": a.n_noise, "ckpt": CKPT, "loader_seed": 3, "batch": a.batch, "accum": a.accum},
                   f"{OUT}/{k}.pt")
        print(f"saved {k} {tuple(g.shape)}", flush=True)
    print("COLLECT_OK", a.n_noise, flush=True)


# ── analysis helpers ────────────────────────────────────────────────────────────────────────────────────────────────
def eigh_desc(M):
    e, V = torch.linalg.eigh(M)
    return e.flip(0), V.flip(1)


def psd_sqrt(M):
    e, V = torch.linalg.eigh(M)
    return (V * e.clamp_min(0).sqrt()) @ V.T


def moments(Z):
    """Z (n, r, d) centred. C_r (r x r), C_d (d x d), unnormalized, 1/(n-1)."""
    n = Z.shape[0]
    Cr = torch.einsum("bij,bkj->ik", Z, Z) / (n - 1)
    Cd = torch.einsum("bji,bjk->ik", Z, Z) / (n - 1)
    return Cr, Cd


def probe_stats(Z, Vp, Up, W):
    """ρ̃ per pair (v = Vp[:, p], u = Up[:, p]) and its bootstrap. W: (B, n) multinomial bootstrap weights (rows sum n).
    Per-batch: x_b = (vᵀζ_b u)², a_b = ‖vᵀζ_b‖², c_b = ‖ζ_b u‖², t_b = ‖ζ_b‖²; ρ̃ = x̄ t̄ / (ā c̄)."""
    vZ = torch.einsum("rp,brd->bpd", Vp, Z)            # (n, P, d)
    Zu = torch.einsum("brd,dp->bpr", Z, Up)            # (n, P, r)
    x = torch.einsum("bpd,dp->bp", vZ, Up) ** 2
    av = (vZ ** 2).sum(-1); cu = (Zu ** 2).sum(-1)
    t = (Z ** 2).sum((1, 2))
    del vZ, Zu
    rho = x.mean(0) * t.mean() / (av.mean(0) * cu.mean(0))
    Wn = W / W.shape[1]
    rb = (Wn @ x) * (Wn @ t)[:, None] / ((Wn @ av) * (Wn @ cu))
    return rho, rb


def spread(rho, rb=None):
    out = {"mean": rho.mean().item(), "cv": (rho.std() / rho.mean()).item(), "min": rho.min().item(),
           "max": rho.max().item()}
    if rb is not None:
        se = rb.std(0)
        out["cv_boot"] = (se / rho).pow(2).mean().sqrt().item()
        # excess dispersion: observed variance over pairs minus mean bootstrap variance, relative to mean²
        out["excess_cv"] = math.sqrt(max(rho.var().item() - se.pow(2).mean().item(), 0.0)) / rho.mean().item()
    return out


def lw_shrink(X):
    """Ledoit-Wolf (2004) shrinkage of the sample covariance of rows X (n, p), centred, toward μ I."""
    n, p = X.shape
    S = X.T @ X / n
    mu = S.trace() / p
    d2 = ((S - mu * torch.eye(p, dtype=X.dtype, device=X.device)) ** 2).sum()
    b2 = sum(((torch.outer(x, x) - S) ** 2).sum() for x in X) / n ** 2
    b2 = torch.minimum(b2, d2)
    lam = (b2 / d2).item()
    return lam * mu * torch.eye(p, dtype=X.dtype, device=X.device) + (1 - lam) * S, lam


def kron_capture(Sig, p, q):
    """Σ is (pq x pq) indexed [(i,j),(k,l)] with vec index i*q + j. R[(i,k),(j,l)]. Returns σ1²/‖R‖_F²."""
    R = Sig.reshape(p, q, p, q).permute(0, 2, 1, 3).reshape(p * p, q * q)
    s = torch.linalg.svdvals(R)
    return (s[0] ** 2 / (s ** 2).sum()).item()


def rearr(Z, V16, U32):
    P = torch.einsum("ri,brd,dj->bij", V16, Z, U32)   # (n, 16, 32)
    X = P.reshape(P.shape[0], -1)
    X = X - X.mean(0)
    n = X.shape[0]
    S = X.T @ X / (n - 1)
    Slw, lam = lw_shrink(X)
    return {"capture_sample": kron_capture(S, 16, 32), "capture_lw": kron_capture(Slw, 16, 32), "lw_lambda": lam}


def run_tests(Z, probes, V16, U32, W):
    """All probe sets + rearrangement on one sample set Z (n, r, d), centred."""
    out = {}
    for k, (Vp, Up) in probes.items():
        if Vp is None:      # in-sample eigvecs, recomputed on Z itself
            Cr, Cd = moments(Z)
            _, Vr = eigh_desc(Cr); _, Vd = eigh_desc(Cd)      # fp32: only extreme eigvecs, repeated per replicate
            Vp, Up = cross(Vr.float(), Vd.float())
        rho, rb = probe_stats(Z, Vp, Up, W)
        out[k] = {"rho": rho.cpu(), "rb": rb.cpu() if rb is not None else None}
    out["rearr"] = rearr(Z, V16, U32)
    return out


def cross(Vr, Vd, k=5):
    """top-k and bottom-k of each crossed: 4k² pairs, order (row block, col block) = TT, TB, BT, BB."""
    rs = torch.cat([Vr[:, :k], Vr[:, -k:]], 1); cs = torch.cat([Vd[:, :k], Vd[:, -k:]], 1)
    Vp = rs.repeat_interleave(2 * k, 1); Up = cs.repeat(1, 2 * k)
    return Vp, Up


def blocks(rho, k=5):
    """mean ρ̃ over the four (row, col) blocks TT, TB, BT, BB of cross()."""
    R = rho.reshape(2 * k, 2 * k)
    return {"TT": R[:k, :k].mean().item(), "TB": R[:k, k:].mean().item(), "BT": R[k:, :k].mean().item(),
            "BB": R[k:, k:].mean().item(), "top1xtop1": R[0, 0].item()}


def analyze(a):
    import jfun
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    gen = torch.Generator(device=dev).manual_seed(0)
    res = {}
    for L, mname, s in SIDES:
        k = sname(L, mname, s); ts = time.time()
        G = torch.load(f"{OUT}/{k}.pt")["g"]
        assert G.shape[0] >= a.n_test + 2, (G.shape, a.n_test)
        Gb = G[a.n_test:].to(dev).double()               # held-out basis batches
        G = G[:a.n_test].to(dev)
        n, r, d = G.shape
        Z = G - G.mean(0)
        del G
        Zb = Gb - Gb.mean(0)
        Cr_b, Cd_b = moments(Zb)
        nb = Zb.shape[0]
        del Gb, Zb
        Cr, Cd = moments(Z)
        trC = Cr.trace().item()
        # share basis (independent data): jfun.moments, C_d normalised by tr C_r
        parts = []
        for sh in (SHARES if os.path.exists(f"{SHARES[0]}/{k}.pt") else []):     # results/msign_lin/check.py's conversion of the share accumulators to jfun.moments parts
            o = torch.load(f"{sh}/{k}.pt", weights_only=False, map_location=dev); nh = o["n_half"]
            parts.append({"n": sum(nh), "sG": o["zsum_emp"].to(f64) * r ** 0.5, "sGG": o["rrsum_emp"].to(f64) * r,
                          "sGtG": (o["emp_h0"].to(f64) * nh[0] + o["emp_h1"].to(f64) * nh[1]) * r})
            del o
        cos = lambda X, Y: ((X * Y).sum() / (X.norm() * Y.norm())).item()
        sanity = {"n_basis": nb, "cos_Cr_vs_basis": cos(Cr.double(), Cr_b), "cos_Cd_vs_basis": cos(Cd.double(), Cd_b)}
        if parts:
            _, Cr_sh, Cd_sh, n_sh = jfun.moments(parts, r)
            sanity.update({"cos_Cr_vs_share": cos(Cr.double(), Cr_sh), "cos_Cd_vs_share": cos(Cd.double(), Cd_sh),
                           "n_share": int(n_sh)})
            del Cr_sh, Cd_sh
        del parts
        _, Vr_sh = eigh_desc(Cr_b.float()); _, Vd_sh = eigh_desc(Cd_b.float())       # probe basis: held-out batches
        Vr_sh, Vd_sh = Vr_sh.float(), Vd_sh.float()
        del Cr_b, Cd_b
        # probe sets
        g = torch.Generator(device=dev).manual_seed(1)
        Vg = torch.randn(r, 200, generator=g, device=dev); Vg /= Vg.norm(dim=0)
        Ug = torch.randn(d, 200, generator=g, device=dev); Ug /= Ug.norm(dim=0)
        probes = {"gauss": (Vg, Ug), "eig_heldout": cross(Vr_sh, Vd_sh), "eig_insample": (None, None)}
        V16, U32 = Vr_sh[:, :16].contiguous(), Vd_sh[:, :32].contiguous()
        W = torch.distributions.Multinomial(n, probs=torch.full((n,), 1.0 / n, device=dev)).sample((a.n_boot,))
        real = run_tests(Z, probes, V16, U32, W)
        # null: Kronecker-Gaussian with K_r = Ĉ_r, K_d = Ĉ_d / tr Ĉ_r
        Kr_h = psd_sqrt(Cr.double()).float(); Kd_h = psd_sqrt(Cd.double() / trC).float()
        null = []
        for i in range(a.n_null):
            Zs = torch.randn(n, r, d, generator=gen, device=dev)
            Zs = Kr_h @ Zs @ Kd_h
            Zs -= Zs.mean(0)
            null.append(run_tests_nob(Zs, probes, V16, U32))
            del Zs
        # positive control: null + coherent rank-1 top x top term
        v1, u1 = Vr_sh[:, 0], Vd_sh[:, 0]
        c = math.sqrt((v1 @ Cr @ v1).item() * (u1 @ Cd @ u1).item() / trC)
        pos = []
        for i in range(a.n_pos):
            Zs = Kr_h @ torch.randn(n, r, d, generator=gen, device=dev) @ Kd_h
            Zs += torch.randn(n, 1, 1, generator=gen, device=dev) * c * torch.outer(v1, u1)
            Zs -= Zs.mean(0)
            pos.append(run_tests_nob(Zs, probes, V16, U32))
            del Zs
        del Z
        res[k] = summarize(real, null, pos, sanity, n, r, d, trC)
        print(f"{k} done {time.time() - ts:.0f}s", flush=True)
        print(json.dumps(res[k], indent=1), flush=True)
    with open(os.path.join(ROOT, "results/kron_test/kron.json"), "w") as f:
        json.dump(res, f, indent=1)
    print_table(res)
    print("ANALYZE_OK", len(res), flush=True)


def run_tests_nob(Z, probes, V16, U32):
    out = {}
    for k, (Vp, Up) in probes.items():
        if Vp is None:
            Cr, Cd = moments(Z)
            _, Vr = eigh_desc(Cr); _, Vd = eigh_desc(Cd)      # fp32: only extreme eigvecs, repeated per replicate
            Vp, Up = cross(Vr.float(), Vd.float())
        rho, _ = probe_stats(Z, Vp, Up, torch.ones(1, Z.shape[0], device=Z.device))
        out[k] = {"rho": rho.cpu(), "rb": None}
    out["rearr"] = rearr(Z, V16, U32)
    return out


def summarize(real, null, pos, sanity, n, r, d, trC):
    out = {"n": n, "r": r, "d": d, "trCr": trC, "sanity": sanity}
    for k in ("gauss", "eig_heldout", "eig_insample"):
        o = {"real": spread(real[k]["rho"], real[k]["rb"])}
        ncv = torch.tensor([spread(x[k]["rho"])["cv"] for x in null])
        o["null_cv_mean"] = ncv.mean().item(); o["null_cv_p95"] = torch.quantile(ncv, 0.95).item()
        o["null_mean_mean"] = sum(spread(x[k]["rho"])["mean"] for x in null) / len(null)
        o["pos_cv_mean"] = sum(spread(x[k]["rho"])["cv"] for x in pos) / len(pos)
        o["cv_ratio_real_over_null"] = o["real"]["cv"] / o["null_cv_mean"]
        if k != "gauss":
            o["blocks_real"] = blocks(real[k]["rho"])
            o["blocks_null"] = {b: sum(blocks(x[k]["rho"])[b] for x in null) / len(null)
                                for b in ("TT", "TB", "BT", "BB", "top1xtop1")}
            o["blocks_pos"] = {b: sum(blocks(x[k]["rho"])[b] for x in pos) / len(pos)
                               for b in ("TT", "TB", "BT", "BB", "top1xtop1")}
            rb = real[k]["rb"]
            o["blocks_real_se"] = {b: torch.tensor([blocks(row)[b] for row in rb]).std().item()
                                   for b in ("TT", "TB", "BT", "BB", "top1xtop1")}
        out[k] = o
    out["rearr"] = {"real": real["rearr"]}
    for key in ("capture_sample", "capture_lw"):
        v = torch.tensor([x["rearr"][key] for x in null])
        out["rearr"][f"null_{key}_mean"] = v.mean().item(); out["rearr"][f"null_{key}_p05"] = torch.quantile(v, 0.05).item()
        out["rearr"][f"pos_{key}_mean"] = sum(x["rearr"][key] for x in pos) / len(pos)
    return out


def print_table(res):
    print("\nside | probe set | ρ̃ mean | CV real | CV boot | CV null (p95) | CV pos | CV real/null | min..max")
    for k, o in res.items():
        for ps in ("gauss", "eig_heldout", "eig_insample"):
            p = o[ps]
            print(f"{k} | {ps} | {p['real']['mean']:.3f} | {p['real']['cv']:.3f} | {p['real']['cv_boot']:.3f} | "
                  f"{p['null_cv_mean']:.3f} ({p['null_cv_p95']:.3f}) | {p['pos_cv_mean']:.3f} | "
                  f"{p['cv_ratio_real_over_null']:.2f} | {p['real']['min']:.3f}..{p['real']['max']:.3f}")
    print("\nside | block | real ± boot SE | null | pos   (eig_heldout probes)")
    for k, o in res.items():
        p = o["eig_heldout"]
        for b in ("TT", "TB", "BT", "BB", "top1xtop1"):
            print(f"{k} | {b} | {p['blocks_real'][b]:.3f} ± {p['blocks_real_se'][b]:.3f} | {p['blocks_null'][b]:.3f} | "
                  f"{p['blocks_pos'][b]:.3f}")
    print("\nside | capture sample: real / null mean (p05) / pos | capture LW: real / null mean (p05) / pos | λ_LW")
    for k, o in res.items():
        R = o["rearr"]
        print(f"{k} | {R['real']['capture_sample']:.4f} / {R['null_capture_sample_mean']:.4f} "
              f"({R['null_capture_sample_p05']:.4f}) / {R['pos_capture_sample_mean']:.4f} | "
              f"{R['real']['capture_lw']:.4f} / {R['null_capture_lw_mean']:.4f} ({R['null_capture_lw_p05']:.4f}) / "
              f"{R['pos_capture_lw_mean']:.4f} | {R['real']['lw_lambda']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "analyze"])
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default=os.path.join(ROOT, "data/openmath_instruct_2_2m_packed_seq2048_llama32"))
    ap.add_argument("--seq", type=int, default=2048); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4); ap.add_argument("--n_noise", type=int, default=192)
    ap.add_argument("--n_boot", type=int, default=400); ap.add_argument("--n_null", type=int, default=20)
    ap.add_argument("--n_pos", type=int, default=5)
    ap.add_argument("--n_test", type=int, default=128, help="first n_test batches = test samples; the rest = basis")
    a = ap.parse_args()
    collect(a) if a.cmd == "collect" else analyze(a)


if __name__ == "__main__":
    main()
