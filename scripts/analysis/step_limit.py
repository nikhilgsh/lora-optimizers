"""Does one matrix set the shared step size of a per-matrix-normalized optimizer (PoLoRA, kl-diag-polar-lora)?

Per adapted matrix W_i and packed sequence s (seq 2048, same data, order and forward as scf_iv.py), two per-sequence
gradients of the sequence's MEAN token loss are formed by backprop through the hooked module:
    G^C_s  with the true targets            (mean gbar_i, noise covariance C_i)
    G^H_s  with targets drawn from the model (E_s E_y G^H G^H^T = Fisher H_i; its mean over y is zero)
Every quantity is estimated from inner products between DIFFERENT sequences (a ring buffer of the previous K=2 true
gradients), so nothing is biased by a sequence pairing with itself:
    m_i = |gbar|^2          = E <G^C_s, G^C_s'>
    n_i = tr C              = E |G^C_s|^2 - m_i
    h_i = tr H              = E |G^H_s|^2
    q_i = gbar^T H gbar     = E <G^H_s, G^C_s'> <G^H_s, G^C_s''>          (full weight space)
    f_i = tr(H C)           = E <G^H_s, G^C_s'>^2 - q_i                    (full weight space)
    q_out, f_out            = the same with the output-side H_i = E G^H G^H^T and C_i (d_out x d_out), i.e.
                              f_out = E <G^H G^H^T, G^C_s' G^C_s'^T> - q_out,  q_out = E <G^H G^H^T, G^C_s' G^C_s''^T>
Accumulation runs in chunks of sequences (each chunk writes <acc_dir>/<state>_<start>.pt with per-sequence scalars), so a
state can be split across short calls; --analyze combines the chunks and evaluates the step model (see step_model()).
Usage:
    python scripts/analysis/step_limit.py --state base --start 0 --stop 256 --acc_dir <dir>
    python scripts/analysis/step_limit.py --analyze --acc_dir <dir> --out results/noise_spectrum/step_limit.json
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling scripts, not a package: reuse their reader
from projected_snr import load_factors  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPECTRA = [os.path.join(ROOT, "results/noise_spectrum", f) for f in ("base_spectra_L0-7.json", "base_spectra_L8-15.json")]
ADAPTER = "/mnt/ceph/users/nghosh/lora_ckpt/e12_frob_ema/r256_S0.036_b0.99.safetensors"   # as scf_iv.json
STATES = {"base": "none", "r256": ADAPTER}
N_TOP, N_RAND, RAND_SEED = 20, 10, 0
SANITY = ["model.layers.0.mlp.down_proj", "model.layers.1.mlp.down_proj", "model.layers.10.mlp.down_proj"]
L1 = "model.layers.1.mlp.down_proj"
K = 2
# training config of the r256 adapter (.tmp_launch/llama_drain.sh, e12 grid): 4 x 4 sequences, beta1 0.9
BATCH_SEQ, BETA1 = 16, 0.9
FIELDS = ("e", "hh", "c1", "c2", "x1", "x2", "fo1", "fo2", "qo")


def subset():
    """Top N_TOP matrices by base tr C, N_RAND random others (stratum for extrapolation), the median-trC o_proj and the
    sanity down_projs. Returns (names, strata) with strata[name] in {'top', 'rand', 'extra'} and the stratum sizes."""
    rows = []
    for f in SPECTRA:
        rows += json.load(open(f))["rows"]
    rows.sort(key=lambda r: -r["trC"])
    names = [r["name"] for r in rows]
    top = names[:N_TOP]
    rest = names[N_TOP:]
    rand = random.Random(RAND_SEED).sample(rest, N_RAND)
    o = sorted([r for r in rows if r["name"].endswith("o_proj")], key=lambda r: r["trC"])
    med_o = o[len(o) // 2]["name"]
    extra = [n for n in SANITY + [med_o] if n not in top and n not in rand]
    strata = {**{n: "top" for n in top}, **{n: "rand" for n in rand}, **{n: "extra" for n in extra}}
    return top + rand + extra, strata, len(rest), med_o


def accumulate(a):
    from datasets import load_from_disk
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM

    from lora_playground.data import PackingCollator

    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda"); t0 = time.time()
    torch.manual_seed(1000 + a.start)
    names, _, _, _ = subset()
    # bf16 weights (the checkpoint's own dtype; scf_iv.py's autocast forward cast them to bf16 too), the adapter merged
    # in fp32 then rounded once, and an fp32 copy of the lm_head for the logits (as scf_iv.py)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    path = STATES[a.state]
    if path != "none":
        fac = load_factors(path, dev)
        for n in fac:
            mods[n].weight.data.copy_((mods[n].weight.data.float() + fac[n][0] @ fac[n][1]).to(torch.bfloat16))
        del fac
    w_lm = model.lm_head.weight.data.float()
    ds = load_from_disk(os.path.join(ROOT, a.data_dir, "train"))
    dl = DataLoader(ds, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(1), drop_last=True,
                    collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.bfloat16))
    gram = {n: mods[n].weight.shape[0] <= mods[n].weight.shape[1] for n in names}   # output-side via d_out x d_out grams
    buf = {n: [] for n in names}       # previous true gradients, newest first (bf16)
    gbuf = {n: [] for n in names}      # their output-side grams (gram mode), newest first
    cross = {n: None for n in names}   # G_{s-1} G_{s-2}^T (gram mode)
    cur = {}
    st = {"kind": None, "ntok": 1, "rec": None}
    cache = {}

    def nanv():
        return float("nan")

    def on_grad(n):
        def hook(d):
            G = d.detach()[0].float().T @ cache[n].float()
            G /= st["ntok"]
            r = st["rec"][n]
            if st["kind"] == "C":
                r["e"] = (G * G).sum().item()
                for k, Gp in enumerate(buf[n]):
                    r[f"c{k + 1}"] = (G * Gp.float()).sum().item()
                cur[n] = G.to(torch.bfloat16)
            else:
                r["hh"] = (G * G).sum().item()
                for k, Gp in enumerate(buf[n]):
                    r[f"x{k + 1}"] = (G * Gp.float()).sum().item()
                if gram[n]:
                    GH = G @ G.T
                    for k, Gm in enumerate(gbuf[n]):
                        r[f"fo{k + 1}"] = (GH * Gm).sum().item()
                    if cross[n] is not None:
                        r["qo"] = (GH * cross[n]).sum().item()
                else:
                    P = [G.T @ Gp.float() for Gp in buf[n]]
                    for k, Pk in enumerate(P):
                        r[f"fo{k + 1}"] = Pk.square().sum().item()
                    if len(P) == 2:
                        r["qo"] = (P[0] * P[1]).sum().item()
        return hook

    def fwd_hook(n):
        def h(mod, inp, out):
            cache[n] = inp[0].detach()[0]
            out.register_hook(on_grad(n))
        return h

    handles = [mods[n].register_forward_hook(fwd_hook(n)) for n in names]
    recs = []
    it = iter(dl)
    for _ in range(a.start):
        next(it)
    for s in range(a.start, a.stop):
        b = next(it)
        c = {k: v.to(dev) for k, v in b.items()}
        labels = c.pop("labels")
        emb = model.get_input_embeddings()(c["input_ids"]).detach().requires_grad_(True)
        hdn = model.model(inputs_embeds=emb, attention_mask=c.get("attention_mask"),
                          **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")}).last_hidden_state[:, :-1]
        lb = labels[:, 1:]; m = lb != -100
        logits = hdn[m].float() @ w_lm.T
        with torch.no_grad():
            pr = logits.softmax(-1); y = lb[m]
            loss = -pr.gather(1, y[:, None])[:, 0].clamp_min(1e-30).log().mean().item()
            ys = [("C", y), ("H", torch.multinomial(pr, 1)[:, 0])]
        st["ntok"] = y.numel()
        st["rec"] = {n: {f: float("nan") for f in FIELDS} for n in names}
        for j, (kind, yy) in enumerate(ys):
            st["kind"] = kind
            g = pr.clone(); g.scatter_add_(1, yy[:, None], -torch.ones_like(g[:, :1]))
            logits.backward(gradient=g, retain_graph=j == 0)
            del g
        del logits, pr, hdn, emb
        cache.clear()
        for n in names:   # push the current true gradient into the ring buffer
            G = cur.pop(n).float()
            if gram[n]:
                Gm = G @ G.T
                cross[n] = G @ buf[n][0].float().T if buf[n] else None
                gbuf[n] = ([Gm] + gbuf[n])[:K]
            buf[n] = ([G.to(torch.bfloat16)] + buf[n])[:K]
        recs.append({"s": s, "loss": loss, "ntok": st["ntok"], "m": st["rec"]})
        if (s + 1 - a.start) % 16 == 0 or s == a.start + 1:
            print(f"{a.state} seq {s + 1} {time.time() - t0:.0f}s loss {loss:.4f} "
                  f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB", flush=True)
    for hd in handles:
        hd.remove()
    os.makedirs(a.acc_dir, exist_ok=True)
    torch.save({"state": a.state, "path": path, "names": names, "start": a.start, "stop": a.stop, "recs": recs},
               os.path.join(a.acc_dir, f"{a.state}_{a.start:05d}.pt"))
    print("STEP_LIMIT_CHUNK_OK", a.state, a.start, a.stop, f"wall {time.time() - t0:.0f}s", flush=True)


def estimates(recs, n):
    """Per-matrix estimators from per-sequence records (cross-sequence pairs only)."""
    def col(f):
        return np.array([r["m"][n][f] for r in recs])
    e, hh = col("e"), col("hh")
    c = np.concatenate([col("c1"), col("c2")]); x1, x2 = col("x1"), col("x2")
    fo = np.concatenate([col("fo1"), col("fo2")]); qo = col("qo")
    m = np.nanmean(c)
    q = np.nanmean(x1 * x2)
    qo_ = np.nanmean(qo)
    return dict(m=m, n=np.nanmean(e) - m, h=np.nanmean(hh), q=q, f=np.nanmean(np.concatenate([x1, x2]) ** 2) - q,
                q_out=qo_, f_out=np.nanmean(fo) - qo_)


def step_model(est, w, kappa, use="full", d_in=None):
    """One-step quadratic model of a per-matrix-normalized step (derivation in the module-level DERIVATION string).
    est[n]: estimates; w[n]: population weight (1 for top/extra-in-population, stratum expansion for random)."""
    a, b, fl, Nst = {}, {}, {}, {}
    for n, e in est.items():
        m = max(e["m"], 0.0)   # an unresolved (negative) mean energy is treated as zero signal
        nu = math.sqrt(m + kappa * e["n"])
        if use == "full":
            q, f = e["q"], e["f"]
        else:   # output-side with an isotropic input factor: H_full ~ I (x) H_out / d_in, same for C
            q, f = e["q_out"] / d_in[n], e["f_out"] / d_in[n]
        q = max(q, 0.0)
        a[n] = m / nu
        b[n] = (q + kappa * f) / nu ** 2
        fl[n] = kappa * f / nu ** 2
        Nst[n] = kappa * e["n"] / nu
    W = lambda d: sum(w[n] * d[n] for n in d)
    s_sh = W(a) / W(b)
    G_sh = W(a) ** 2 / (2 * W(b))
    G_pm = W({n: a[n] ** 2 / b[n] for n in a}) / 2
    F_sh = s_sh ** 2 / 2 * W(fl)
    rest = [n for n in a if n != L1]
    Wr = lambda d: sum(w[n] * d[n] for n in rest)
    G_l1 = a[L1] ** 2 / (2 * b[L1]) + Wr(a) ** 2 / (2 * Wr(b))
    return dict(s_star={n: a[n] / b[n] for n in a}, s_shared=s_sh, ratio={n: a[n] / b[n] / s_sh for n in a},
                G_shared=G_sh, G_per_matrix=G_pm, G_l1_only=G_l1, F_shared=F_sh,
                gain_pm_over_F=(G_pm - G_sh) / F_sh, gain_pm_over_G=(G_pm - G_sh) / G_sh,
                gain_l1_over_F=(G_l1 - G_sh) / F_sh, gain_l1_over_G=(G_l1 - G_sh) / G_sh,
                floor_share={n: w[n] * fl[n] / W(fl) for n in fl}, lemma2_floor_share={n: w[n] * Nst[n] / W(Nst) for n in Nst},
                signal_share={n: w[n] * a[n] / W(a) for n in a},
                noise_frac_of_curv={n: kappa * (est[n]["f"] if use == "full" else est[n]["f_out"] / d_in[n])
                                    / ((est[n]["q"] + kappa * est[n]["f"]) if use == "full"
                                       else (est[n]["q_out"] + kappa * est[n]["f_out"]) / d_in[n]) for n in est})


def floor_model(est, w, kappa, k_exp):
    """Stationary-floor alternative (sstar.md eq. (1) per matrix, Lemma 2 floor, Lemma 3 mean path):
    L_i(s) = A_i s^-k + (s/4) N_i, with A_i proportional to the step signal a_i = m_i/nu_i (Lemma 3, a shared
    conversion rate) and N_i = tr(J_i kappa C_i) = kappa n_i/nu_i (J_i = I/nu_i). Optimum s_i* = (4 k A_i/N_i)^(1/(k+1)),
    so s_i*/s* = ((a_i/N_i)/(sum a/sum N))^(1/(k+1)) = (SNR_i/SNR_pool)^(1/(k+1)); curvature does not enter."""
    a, N = {}, {}
    for n, e in est.items():
        m = max(e["m"], 0.0)
        nu = math.sqrt(m + kappa * e["n"])
        a[n], N[n] = m / nu, kappa * e["n"] / nu
    W = lambda d: sum(w[n] * d[n] for n in d)
    loss = lambda A, Nn, s: A * s ** -k_exp + s * Nn / 4
    sopt = lambda A, Nn: (4 * k_exp * A / Nn) ** (1 / (k_exp + 1))
    s_sh = sopt(W(a), W(N))
    L_sh = loss(W(a), W(N), s_sh)
    L_pm = W({n: loss(a[n], N[n], sopt(a[n], N[n])) if a[n] > 0 else 0.0 for n in a})
    rest = [n for n in a if n != L1]
    Ar, Nr = sum(w[n] * a[n] for n in rest), sum(w[n] * N[n] for n in rest)
    L_l1 = loss(a[L1], N[L1], sopt(a[L1], N[L1])) + loss(Ar, Nr, sopt(Ar, Nr))
    F_sh = s_sh * W(N) / 4
    return dict(k_exp=k_exp, ratio={n: sopt(a[n], N[n]) / s_sh if a[n] > 0 else 0.0 for n in a},
                gain_pm_over_F=(L_sh - L_pm) / F_sh, gain_l1_over_F=(L_sh - L_l1) / F_sh,
                floor_share={n: w[n] * N[n] / W(N) for n in N}, signal_share={n: w[n] * a[n] / W(a) for n in a})


DERIVATION = (
    "Per matrix i the step is dW_i = -s_i d_i with |d_i|_F = 1 (PoLoRA normalizes every pair; shared S means s_i = S). "
    "Stand-in step map d_i = z_i/nu_i, z_i the Nesterov input with mean gbar_i and noise covariance kappa*C_i, "
    "kappa = (beta^4 (1-beta)/(1+beta) + c_beta^2)/B (beta=0.9, c_beta=(1-beta)(1+beta), B=16 sequences), "
    "nu_i^2 = m_i + kappa n_i (expected |z_i|^2). Local quadratic model, Hessian blocks between matrices dropped: "
    "E dL_i(s) = -s a_i + (s^2/2) b_i, a_i = m_i/nu_i (signal along the step), b_i = (q_i + kappa f_i)/nu_i^2 "
    "(curvature along the mean direction plus the noise penalty 1/2<H,Sigma> with one-step Sigma = s^2 kappa C/nu^2). "
    "Per-matrix optimum s_i* = a_i/b_i = nu_i m_i/(q_i + kappa f_i); shared s* = sum a/sum b. "
    "Gain of per-matrix over shared = sum a_i^2/(2 b_i) - (sum a)^2/(2 sum b) >= 0 (Cauchy-Schwarz), reported as a "
    "fraction of the noise term at the shared optimum, F = (s*^2/2) sum kappa f_i/nu_i^2. One-step (greedy) model: "
    "only ratios s_i*/s* and relative gains are used. lemma2_floor_share is the stationary-floor alternative "
    "F_i = (s/4) tr(J_i C_i) with J_i = I/nu_i (curvature-free, Lemma 2).")


def analyze(a):
    names, strata, n_rest, med_o = subset()
    out = {"derivation": DERIVATION, "subset": {"names": names, "strata": strata, "n_rest_population": n_rest,
                                                "median_o_proj": med_o, "n_top": N_TOP, "n_rand": N_RAND},
           "config": {"batch_seq": BATCH_SEQ, "beta1": BETA1, "adapter": ADAPTER}, "states": {}}
    cb = (1 - BETA1) * (1 + BETA1)
    kappa = (BETA1 ** 4 * (1 - BETA1) / (1 + BETA1) + cb ** 2) / BATCH_SEQ
    out["config"]["kappa"] = kappa
    # population weights: top and extra are themselves; random stratum expands to the n_rest non-top matrices
    # (extra matrices outside top are members of the rest stratum, so they carry weight 0 in population sums)
    w = {n: 1.0 if strata[n] == "top" else (n_rest / N_RAND if strata[n] == "rand" else 0.0) for n in names}
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained("meta-llama/Llama-3.2-1B")
    d_in = {n: cfg.intermediate_size if n.endswith("down_proj") else cfg.hidden_size for n in names}
    for state in STATES:
        files = sorted(glob.glob(os.path.join(a.acc_dir, f"{state}_*.pt")))
        if not files:
            continue
        recs = []
        for f in files:
            d = torch.load(f, weights_only=False)
            assert d["names"] == names, f
            recs += d["recs"]
        est = {n: estimates(recs, n) for n in names}
        # block-jackknife SE (8 contiguous blocks) for the per-matrix estimates and the key ratios
        nb = 8
        blocks = np.array_split(np.arange(len(recs)), nb)
        jk = []
        for bi in range(nb):
            keep = [recs[i] for j, bl in enumerate(blocks) if j != bi for i in bl]
            jk.append({n: estimates(keep, n) for n in names})
        def se(fn):
            v = np.array([fn(e) for e in jk]); return float(np.sqrt((nb - 1) / nb * ((v - v.mean()) ** 2).sum()))
        tot = lambda e, k: sum(w[n] * e[n][k] for n in names)
        shares = {k: {n: w_share for n, w_share in ((n, est[n][k] / tot(est, k)) for n in names)}
                  for k in ("m", "n", "f", "h", "q", "f_out")}
        model_full = step_model(est, w, kappa, "full")
        model_out = step_model(est, w, kappa, "out", d_in)
        floor_k = {k: floor_model(est, w, kappa, k) for k in (0.5, 1.0)}
        rand = [n for n in names if strata[n] == "rand"]
        med = lambda d: float(np.median([d[n] for n in rand]))
        key = {
            "L1_share_m": shares["m"][L1], "L1_share_n": shares["n"][L1], "L1_share_f": shares["f"][L1],
            "L1_share_h": shares["h"][L1], "L1_share_f_out": shares["f_out"][L1],
            "L1_share_m_se": se(lambda e: e[L1]["m"] / tot(e, "m")),
            "L1_share_f_se": se(lambda e: e[L1]["f"] / tot(e, "f")),
            "L1_share_n_se": se(lambda e: e[L1]["n"] / tot(e, "n")),
            "median_rand_share_m": med(shares["m"]), "median_rand_share_n": med(shares["n"]),
            "median_rand_share_f": med(shares["f"]),
            # H here is E_y[G G^T] of the per-sequence MEAN-token gradient = (token Fisher)/ntok, so the curvature of
            # the training loss is ntok * H; ratios and gain fractions are unchanged, the absolute one-step optimum is
            # s_shared / ntok (compare with the trained merged step S = 0.036)
            "s_shared_onestep_abs": model_full["s_shared"] / float(np.mean([r["ntok"] for r in recs])),
            "ratio_L1_full": model_full["ratio"][L1],
            "ratio_L1_full_se": se(lambda e: step_model(e, w, kappa, "full")["ratio"][L1]),
            "ratio_median_rand_full": med(model_full["ratio"]),
            "ratio_L1_out": model_out["ratio"][L1], "ratio_median_rand_out": med(model_out["ratio"]),
            "gain_pm_over_F_full": model_full["gain_pm_over_F"], "gain_pm_over_G_full": model_full["gain_pm_over_G"],
            "gain_l1_over_F_full": model_full["gain_l1_over_F"], "gain_l1_over_G_full": model_full["gain_l1_over_G"],
            "gain_pm_over_F_full_se": se(lambda e: step_model(e, w, kappa, "full")["gain_pm_over_F"]),
            "gain_pm_over_F_out": model_out["gain_pm_over_F"], "gain_l1_over_F_out": model_out["gain_l1_over_F"],
            "L1_floor_share_full": model_full["floor_share"][L1], "L1_lemma2_floor_share": model_full["lemma2_floor_share"][L1],
            "L1_signal_share_step": model_full["signal_share"][L1],
            "L1_noise_frac_of_curv": model_full["noise_frac_of_curv"][L1],
            "median_noise_frac_of_curv": med(model_full["noise_frac_of_curv"]),
            **{f"floorB_k{k}_{q}": v for k, fm in floor_k.items() for q, v in
               (("ratio_L1", fm["ratio"][L1]), ("ratio_median_rand", med(fm["ratio"])),
                ("gain_pm_over_F", fm["gain_pm_over_F"]), ("gain_l1_over_F", fm["gain_l1_over_F"]),
                ("L1_floor_share", fm["floor_share"][L1]), ("L1_signal_share", fm["signal_share"][L1]))},
            "floorB_k1_ratio_L1_se": se(lambda e: floor_model(e, w, kappa, 1.0)["ratio"][L1]),
            "floorB_k1_gain_pm_over_F_se": se(lambda e: floor_model(e, w, kappa, 1.0)["gain_pm_over_F"]),
        }
        sanity = {n: {"strata": strata[n], **{k: est[n][k] for k in est[n]},
                      **{f"share_{k}": shares[k][n] for k in shares},
                      "ratio_full": model_full["ratio"][n], "ratio_out": model_out["ratio"][n]}
                  for n in SANITY + [med_o]}
        out["states"][state] = {"n_seq": len(recs), "mean_loss": float(np.mean([r["loss"] for r in recs])),
                                "key": key, "sanity": sanity, "per_matrix": {n: {k: float(v) for k, v in est[n].items()}
                                                                             for n in names},
                                "shares": shares, "model_full": model_full, "model_out": model_out,
                                "floor_model": {str(k): v for k, v in floor_k.items()}}
        print(f"== {state} n_seq {len(recs)} loss {out['states'][state]['mean_loss']:.4f}")
        for k, v in key.items():
            print(f"  {k:28s} {v:.4g}")
        for n, r in sanity.items():
            print(f"  {n:34s} m {r['share_m']:.4f} n {r['share_n']:.4f} f {r['share_f']:.4f} ratio {r['ratio_full']:.3f}")
    json.dump(out, open(a.out, "w"), default=float)
    print("STEP_LIMIT_OK", a.out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", choices=list(STATES))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=512)
    ap.add_argument("--acc_dir", required=True)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/noise_spectrum/step_limit.json"))
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default="data/openmath_instruct_2_2m_packed_seq2048_llama32")
    ap.add_argument("--seq", type=int, default=2048)
    a = ap.parse_args()
    analyze(a) if a.analyze else accumulate(a)


if __name__ == "__main__":
    main()
