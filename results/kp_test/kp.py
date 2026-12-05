"""Does the linear-preconditioner model predict the curvature-cost ratio of the candidate vs its ℓ := 1 variant?

State w: lin_cand_lr0.12 ckpt250 (llama32 openmath r256 B16), all 112 LoRA pairs, alpha/r = 1 (merged W0 + B A).
L(w), g(w): results/step_decomp/decomp.py's loss and factor-space gradient on the SAME fixed 50-batch set (seed 1,
4 microbatches x 4 sequences, token-mean CE / accum, bf16 autocast forward over fp32 weights, CE in fp32).

Noise samples: g_b = the B16 gradient (one batch = 4 microbatches) of batch b of a seed-3 loader, b = 0..47 (disjoint
from the eval set (seed 1) and from the shares (seeds 1, 2)); ḡ = mean_b g_b, ζ_b = g_b - ḡ. Split halves ḡ1 (even b),
ḡ2 (odd b).

Per side (A: rows of A, r x d_in; B: rows of Bᵀ, r x d_out), rule P = (Cr^-1/2, S) with Y = S Sᵀ, S = diag(Dinv) X,
X = I + U (λ^-1/2 - 1) Uᵀ (results/common/states.py: the applied d-side metric):
  cand        states.side(ck, idx, s, "cand"): the tracker's U, λ = K / ℓ, Dinv = _rdinv(q).
  l1          the same with λ = K (ℓ := 1; results/msign_lin/rowside_rules.py).
  polonlike   level 1, U, K = exact top-k (k = 256) eigenpairs of the q-whitened T = c Dc^-1/2 M Dc^-1/2,
              M = ΣGᵀG / n (raw second moment of the gradient rows, shares bar250_s1 + s2, 100 batches),
              Dc = q + δ q_max (the tracker's whitening), c = ((d-k) ℓ + ΣK) / tr(Dc^-1/2 M Dc^-1/2) puts T in the
              tracker's units (its trace-conserving model trace). Same Dinv. Sides without shares: the l1 metric.
  Cr^-1/2     from jfun.moments on bar250_s1/2 (centered r x r noise covariance), identity on sides without shares.
Steps (per side, before the pair magnitude):
  lin    W_b = Cr^-1/2 ζ_b Y
  polar  W_b = msign(ζ_b S) Sᵀ (= msign(ζ_b Y^1/2) Y^1/2; exact msign via the r x r Gram, no Cr)
  Pair magnitude: optim.merged_fro_step (the run's cw_merged_fro): unit-Frobenius W_A, W_B, one s per pair with
  ‖B dA + dB A‖_F = lr η(250), lr = 0.12, η(250) = 1 - 250/9000 (hold_power, hold_frac 0, decay_power 1). Δ_b = the
  returned (ΔA, ΔB).
Curvature cost per Δ_b:
  (a) exact  ⟨g(w + Δ_b) - g(w), Δ_b⟩ (one gradient pass at w + Δ_b; step_decomp's q)
  (b) GN     Σ_tokens ω_t δz_tᵀ (diag p_t - p_t p_tᵀ) δz_t, δz = J Δ_b = (z(w + Δ_b) - z(w - Δ_b)) / 2 (central
             difference: exact for the linear term, error O(Δ³)), p_t = softmax at the midpoint logits (z(w) + O(Δ²)),
             ω_t = 1 / (n_tok(microbatch) accum n_batches), the loss's own token weights. lm_head is not adapted, so
             δz = lm_head(δh) from the final hidden states.
Progress (unpredicted extra): pr(P) = Σ_sides c̄_side · ½(⟨ḡ2, W(ḡ1)⟩ + ⟨ḡ1, W(ḡ2)⟩), W(x) = Cr^-1/2 x Y, c̄_side =
  mean_b s_b / ‖W_side(ζ_b)‖_F: the linear model of the step Δ = -c P (ḡ + ζ) with the noise-set magnitude, so pr is
  its first-order loss decrease (split halves: no noise bias).

  linR (added): W_b = R̄^-1/2 ζ_b Y, R̄ = sample covariance of the rows in the metric, mean_b g_b Y g_bᵀ - ḡ Y ḡᵀ over
  all 48 noise samples, per side and rule (Prop 2's deterministic Gram in the noise-dominated regime; all 224 sides).

run (4 GPUs of ONE allocation, launched with `srun --jobid=<id> --overlap --gres=gpu:4` so the GPUs are the job's own;
a plain ssh to the node can land in another job's cgroup and GPU). The eval set was cut to 10 batches (one gradient
pass = 19 s instead of 94 s at 50 batches; paired across rules, so ratios are unaffected by the set's own noise):
  python results/kp_test/kp.py prep                       # writes PREP (shares -> per-side rule factors), GPU 0
  for i in 0 1 2 3: CUDA_VISIBLE_DEVICES=$i python results/kp_test/kp.py run --rank $i --nrank 4 --n_batches 10 \\
        --max_samples 8 --out results/kp_test/shard$i.pt            # lin + polar, 32 samples
  for i in 0 1 2 3: CUDA_VISIBLE_DEVICES=$i python results/kp_test/kp.py run --rank $i --nrank 4 --n_batches 10 \\
        --max_samples 4 --kinds linR --out results/kp_test/shardR$i.pt   # linR, 16 samples
  python results/kp_test/kp.py analyze                    # summary.json + table (analyze.log)
  GN precision check: run --gn_check 16 (bf16 autocast vs fp32 forward, scale 1 vs 0.5; gncheck.log).
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time

import torch
import torch.nn.functional as Fn

ROOT = "/mnt/home/nghosh/lora"
# results dirs are not packages (bootstrap): states (applied metrics), jfun (moment estimator), jfun_accum (adapter)
sys.path.insert(0, os.path.join(ROOT, "results/common"))
sys.path.insert(0, os.path.join(ROOT, "results/t_vs_gn"))

RUN = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12"
CKPT, SHARES = f"{RUN}/ckpt250", [f"{RUN}/bar250_s1", f"{RUN}/bar250_s2"]
PREP = "/mnt/ceph/users/nghosh/kp_test/prep.pt"
OUTDIR = os.path.join(ROOT, "results/kp_test")
RULES = ("cand", "l1", "polonlike")
LR, MAX_STEPS, STEP = 0.12, 9000, 250
f64 = torch.float64


def eta():
    return 1.0 - STEP / MAX_STEPS


# ── prep ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def prep():
    import jfun
    from states import Checkpoint, pair_index, side, X_of
    dev = torch.device("cuda")
    ck = Checkpoint(CKPT)
    assert ck.step == STEP and not ck.main_diag
    out = {"sides": {}, "delta": ck.delta}
    shares = {}
    for p in sorted(glob.glob(os.path.join(SHARES[0], "L*.pt"))):
        stem = os.path.basename(p)[:-3]
        shares[stem] = p
    t0 = time.time()
    for idx in range(112):
        for s in ("A", "B"):
            f = side(ck, idx, s, "cand", dev=dev, dtype=torch.float32)
            assert f["rule"] == "cand"
            e = {"Dinv": f["Dinv"].cpu(), "U": f["U"].cpu(), "lam_cand": f["lam"].cpu(), "lam_l1": f["K"].cpu(),
                 "l": f["l"].item(), "K": f["K"].cpu()}
            out["sides"][(idx, s)] = e
    # low-rank application == states.X_of on one side (fp64)
    f = side(ck, 0, "A", "cand", dev=dev)
    X = X_of(f)
    v = torch.randn(3, X.shape[0], dtype=f64, device=dev)
    vX = v + ((v @ f["U"]) * (f["lam"].rsqrt() - 1)) @ f["U"].T
    out["X_check_relerr"] = ((vX - v @ X).norm() / (v @ X).norm()).item()
    print(f"X low-rank check rel err {out['X_check_relerr']:.2e}", flush=True)
    for stem, p in shares.items():
        parts = []
        for d_ in SHARES:
            o = torch.load(os.path.join(d_, stem + ".pt"), weights_only=False, map_location=dev)
            r = o["zsum_emp"].shape[0]; nh = o["n_half"]
            parts.append({"n": sum(nh), "sG": o["zsum_emp"].to(f64) * r ** 0.5, "sGG": o["rrsum_emp"].to(f64) * r,
                          "sGtG": (o["emp_h0"].to(f64) * nh[0] + o["emp_h1"].to(f64) * nh[1]) * r})
            name, s = o["name"], o["side"]
            del o
        G, Cr, Cd, n = jfun.moments(parts, r)
        M = sum(p_["sGtG"] for p_ in parts) / n                # raw E[GᵀG] (d x d)
        del parts
        idx = pair_index(name)
        e = out["sides"][(idx, s)]
        e["Cr_isqrt"] = jfun.psd_sqrt_inv(Cr).float().cpu()
        st = ck.ps[idx]
        q = st["Q" if s == "A" else "P"].to(dev, f64)
        Dc = q + ck.delta * q.max()
        Th = M / Dc.sqrt()[:, None] / Dc.sqrt()[None, :]
        del M
        k = e["K"].shape[0]; d = Th.shape[0]
        ev, V = torch.linalg.eigh(Th.float())
        ev, V = ev.flip(0)[:k].double(), V.flip(1)[:, :k]
        trT = Th.trace().item()
        trk = (d - k) * e["l"] + e["K"].double().sum().item()
        c = trk / trT
        e["U_pl"] = V.float().cpu()
        e["lam_pl"] = (c * ev).float().cpu()
        Uc = e["U"].to(dev, f64)
        ov = (Uc.T @ V.double()).norm() ** 2 / k
        e["pl_diag"] = {"stem": stem, "c": c, "trT": trT, "trk": trk, "K_cand_top": e["K"].max().item(),
                        "K_pl_top": (c * ev[0]).item(), "K_cand_sum": e["K"].sum().item(), "K_pl_sum": (c * ev).sum().item(),
                        "l_cand": e["l"], "l_pl": (c * (trT - ev.sum().item())) / (d - k), "subspace_overlap": ov.item()}
        print(f"{stem:20s} {e['pl_diag']} {time.time() - t0:.0f}s", flush=True)
        del Th, V
    os.makedirs(os.path.dirname(PREP), exist_ok=True)
    torch.save(out, PREP)
    print("PREP_OK", len(out["sides"]), "sides,", sum("Cr_isqrt" in e for e in out["sides"].values()), "with shares",
          flush=True)


# ── run ────────────────────────────────────────────────────────────────────────────────────────────────────────────
class Rule:
    """GPU factors of one rule on one side: W(x) for a batch of row blocks."""

    def __init__(self, e, rule, dev):
        self.Dinv = e["Dinv"].to(dev)
        if rule == "polonlike" and "U_pl" in e:
            self.U, self.lam = e["U_pl"].to(dev), e["lam_pl"].to(dev)
        else:
            self.U = e["U"].to(dev)
            self.lam = (e["lam_cand"] if rule == "cand" else e["lam_l1"]).to(dev)
        self.a = self.lam.rsqrt() - 1.0
        self.Ci = e["Cr_isqrt"].to(dev) if "Cr_isqrt" in e else None

    def X(self, v):
        return v + ((v @ self.U) * self.a) @ self.U.T

    def S(self, v):            # v S = X(v * Dinv)  (S = diag(Dinv) X)
        return self.X(v * self.Dinv)

    def St(self, v):           # v Sᵀ = X(v) * Dinv
        return self.X(v) * self.Dinv

    def lin(self, z):
        w = self.St(self.S(z))
        return self.Ci @ w if self.Ci is not None else w

    def linR(self, z):        # Prop 2's noise-dominated linear polar: R̄^-1/2 ζ Y, R̄ = E_b[ζ_b Y ζ_bᵀ] (all n_noise)
        return self.Ri @ self.St(self.S(z))

    def polar(self, z):
        y = self.S(z).double()
        e, V = torch.linalg.eigh(y @ y.T)
        msign = ((V * e.clamp_min(e.max() * 1e-14).rsqrt()) @ V.T) @ y
        return self.St(msign.float())


def run(a):
    from datasets import load_from_disk
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM
    from lora_playground.checkpoint import read_checkpoint
    from lora_playground.data import PackingCollator
    from lora_playground.optim import merged_fro_step
    from jfun_accum import adapter_factors
    from states import pair_index
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda"); t0 = time.time()
    ck = read_checkpoint(CKPT, adapter_in_memory=True)
    fac = adapter_factors(ck["adapter"])
    names = sorted(fac, key=pair_index)
    assert len(names) == 112 and [pair_index(n) for n in names] == list(range(112))
    fac = {n: (fac[n][0].to(dev), fac[n][1].to(dev)) for n in names}
    pr = torch.load(PREP, weights_only=False)
    rules = {R: {(i, s): Rule(pr["sides"][(i, s)], R, dev) for i in range(112) for s in "AB"} for R in RULES}
    n_sh = sum("Cr_isqrt" in e for e in pr["sides"].values())
    print(f"rank {a.rank}: prep loaded ({n_sh} of 224 sides with shares) {time.time() - t0:.0f}s", flush=True)

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    W0 = {n: mods[n].weight.data.clone() for n in names}
    for n in names:
        mods[n].weight.requires_grad_(True)

    def loader(seed):
        ds = load_from_disk(os.path.join(a.data_dir, "train"))
        return iter(DataLoader(ds, batch_size=a.batch, shuffle=True, generator=torch.Generator().manual_seed(seed),
                               drop_last=True, collate_fn=PackingCollator(seq_length=a.seq,
                                                                          mask_dtype=torch.float32)))
    it = loader(1)
    micro = [next(it) for _ in range(a.n_batches * a.accum)]
    it = loader(3)
    noise = [[next(it) for _ in range(a.accum)] for _ in range(a.n_noise)]
    print(f"model + data loaded {time.time() - t0:.0f}s", flush=True)

    def set_w(dfac=None, sign=1.0):
        with torch.no_grad():
            for n in names:
                B, A = fac[n]
                if dfac is not None:
                    B, A = B + sign * dfac[n][0], A + sign * dfac[n][1]
                mods[n].weight.data.copy_(W0[n] + B @ A)
                mods[n].weight.grad = None

    def hidden(c):
        c = {k: v.to(dev) for k, v in c.items()}
        labels = c.pop("labels")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not a.fp32):
            h = model.model(input_ids=c["input_ids"], attention_mask=c.get("attention_mask"),
                            **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")}
                            ).last_hidden_state[:, :-1]
        lb = labels[:, 1:]; m = lb != -100
        return h[m].float(), lb[m]

    def grad(mbs, denom, dfac=None):
        """factor gradient {n: (gB, gA)} of Σ_mb CE_sum / (n_tok denom) at w (+ dfac)."""
        set_w(dfac)
        Ls = 0.0
        for c in mbs:
            h, lb = hidden(c)
            logits = model.lm_head(h).float()
            ce = Fn.cross_entropy(logits, lb, reduction="sum")
            loss = ce / (lb.numel() * denom)
            loss.backward()
            Ls += loss.item()
            del logits, h, ce, loss
        with torch.no_grad():
            g = {}
            for n in names:
                B, A = fac[n]
                if dfac is not None:
                    B, A = B + dfac[n][0], A + dfac[n][1]
                gW = mods[n].weight.grad
                g[n] = (gW @ A.T, B.T @ gW)
        return g, Ls

    def dot(x, y):
        return sum((x[n][0] * y[n][0]).sum() + (x[n][1] * y[n][1]).sum() for n in names).item()

    @torch.no_grad()
    def gn_cost(dfac, n_mb=None):
        tot = 0.0
        mbs = micro if n_mb is None else micro[:n_mb]
        denom = a.accum * a.n_batches
        for c in mbs:
            set_w(dfac, 1.0); hp, lb = hidden(c)
            set_w(dfac, -1.0); hm, _ = hidden(c)
            dh, hmid = (hp - hm) * 0.5, (hp + hm) * 0.5
            del hp, hm
            s = 0.0
            for j in range(0, dh.shape[0], a.chunk):
                dz = model.lm_head(dh[j:j + a.chunk]).float()
                p = torch.softmax(model.lm_head(hmid[j:j + a.chunk]).float(), -1)
                pdz = (p * dz).sum(-1)
                s += ((p * dz * dz).sum(-1) - pdz * pdz).sum().item()
                del dz, p, pdz
            tot += s / (lb.numel() * denom)
        return tot

    def side_rows(x, n):
        """(rows_A, rows_Bᵀ) of a factor-space dict entry (gB, gA)."""
        return x[n][1], x[n][0].T

    def step(x, R, kind):
        """Δ (dict n -> (ΔB, ΔA)) and per-side (s / ‖W_side‖) for input x (dict n -> (B-like, A-like))."""
        out, cs = {}, {}
        for i, n in enumerate(names):
            rA, rB = side_rows(x, n)
            fA, fB = rules[R][(i, "A")], rules[R][(i, "B")]
            WA = getattr(fA, kind)(rA)
            WBt = getattr(fB, kind)(rB)
            B, A = fac[n]
            dA, dB, s_, hit = merged_fro_step(A[None], B[None], WA[None], WBt.T[None], LR * eta())
            out[n] = (dB[0], dA[0])
            cs[(i, "A")] = (s_ / WA.norm()).item(); cs[(i, "B")] = (s_ / WBt.norm()).item()
        return out, cs

    # noise gradients: all n_noise (for ḡ), keep this rank's
    gsum = {n: (torch.zeros_like(fac[n][0]), torch.zeros_like(fac[n][1])) for n in names}
    ghalf = [{n: (torch.zeros_like(fac[n][0]), torch.zeros_like(fac[n][1])) for n in names} for _ in range(2)]
    kinds = a.kinds.split(",")
    Racc = {R: {(i, s_): torch.zeros(256, 256, device=dev) for i in range(112) for s_ in "AB"} for R in RULES} \
        if "linR" in kinds else None
    mine = [b for b in range(a.n_noise) if b % a.nrank == a.rank][:a.max_samples or None]
    keep = {}
    tn = time.time()
    for b in range(a.n_noise):
        gb, _ = grad(noise[b], a.accum)
        with torch.no_grad():
            for n in names:
                for j in (0, 1):
                    gsum[n][j].add_(gb[n][j]); ghalf[b % 2][n][j].add_(gb[n][j])
        if "linR" in kinds:
            with torch.no_grad():
                for R in RULES:
                    for i, n in enumerate(names):
                        for s_, x in (("A", gb[n][1]), ("B", gb[n][0].T)):
                            z = rules[R][(i, s_)].S(x)
                            Racc[R][(i, s_)].add_(z @ z.T)
        if b in mine:
            keep[b] = gb
        del gb
    gbar = {n: (gsum[n][0] / a.n_noise, gsum[n][1] / a.n_noise) for n in names}
    for h in ghalf:
        for n in names:
            h[n] = (h[n][0] / (a.n_noise / 2), h[n][1] / (a.n_noise / 2))
    del gsum
    if Racc is not None:     # R̄ = mean_b g_b Y g_bᵀ - ḡ Y ḡᵀ (sample covariance of the rows in the metric Y)
        import jfun
        for R in RULES:
            for i, n in enumerate(names):
                for s_, x in (("A", gbar[n][1]), ("B", gbar[n][0].T)):
                    z = rules[R][(i, s_)].S(x)
                    Rb = (Racc[R][(i, s_)] / a.n_noise - z @ z.T).double() * a.n_noise / (a.n_noise - 1)
                    rules[R][(i, s_)].Ri = jfun.psd_sqrt_inv(Rb).float()
        del Racc
    print(f"{a.n_noise} noise gradients {time.time() - tn:.0f}s; |ḡ| {math.sqrt(dot(gbar, gbar)):.4e}", flush=True)
    tg = time.time()
    g0, L0 = grad(micro, a.accum * a.n_batches)
    print(f"g(w) on the eval set: L {L0:.7f} |g| {math.sqrt(dot(g0, g0)):.4e} {time.time() - tg:.0f}s", flush=True)

    res = {"rank": a.rank, "L0": L0, "samples": {}, "args": vars(a), "eta": eta(), "lr": LR}
    if a.rank == 0:          # progress inner products per side, linear rule
        res["prog_raw"] = {}
        for R in RULES:
            u = {}
            for i, n in enumerate(names):
                for s, (x1, x2) in (("A", (ghalf[0][n][1], ghalf[1][n][1])), ("B", (ghalf[0][n][0].T, ghalf[1][n][0].T))):
                    f = rules[R][(i, s)]
                    fn = f.linR if "linR" in kinds else f.lin
                    u[(i, s)] = 0.5 * ((x2 * fn(x1)).sum() + (x1 * fn(x2)).sum()).item()
            res["prog_raw"][R] = u
    del ghalf
    if a.gn_check:        # precision of the GN central difference: bf16 autocast vs fp32 forward, first gn_check mbs
        b = mine[0]
        zeta = {n: (keep[b][n][0] - gbar[n][0], keep[b][n][1] - gbar[n][1]) for n in names}
        D, _ = step(zeta, "cand", "lin")
        for half in (1.0, 0.5):
            Dh = {n: (D[n][0] * half, D[n][1] * half) for n in names}
            for fp in (False, True):
                a.fp32 = fp; tq = time.time()
                print(f"GN_CHECK scale {half} fp32 {fp}: {gn_cost(Dh, a.gn_check) / half ** 2:.5e} "
                      f"{time.time() - tq:.0f}s", flush=True)
        a.fp32 = False
        return
    out = a.out
    for b in mine:
        zeta = {n: (keep[b][n][0] - gbar[n][0], keep[b][n][1] - gbar[n][1]) for n in names}
        del keep[b]
        rec = {}
        for R in RULES:
            for kind in kinds:
                tp = time.time()
                D, cs = step(zeta, R, kind)
                dn = math.sqrt(dot(D, D))
                g1, _ = grad(micro, a.accum * a.n_batches, D)
                qa = sum(((g1[n][0] - g0[n][0]) * D[n][0]).sum() + ((g1[n][1] - g0[n][1]) * D[n][1]).sum()
                         for n in names).item()
                del g1
                r_ = {"qa": qa, "D_norm": dn, "cs": cs, "first": dot(g0, D)}
                if kind != "polar" or a.gn_polar:
                    r_["qb"] = gn_cost(D)
                if kind == "lin":
                    rec[(R, "Dlin")] = D
                elif kind == "polar":
                    Dl = rec.pop((R, "Dlin"))
                    r_["cos_lin_polar"] = dot(Dl, D) / (math.sqrt(dot(Dl, Dl)) * dn)
                    del Dl
                rec[(R, kind)] = r_
                print(f"rank {a.rank} b {b} {R:9s} {kind:5s} qa {qa:.4e} qb {r_.get('qb', float('nan')):.4e} "
                      f"|D| {dn:.3e} {'cos(lin,polar) %.4f ' % r_['cos_lin_polar'] if 'cos_lin_polar' in r_ else ''}"
                      f"{time.time() - tp:.0f}s total {time.time() - t0:.0f}s", flush=True)
                del D
        res["samples"][b] = {k: v for k, v in rec.items()}
        torch.save(res, out + ".tmp"); os.replace(out + ".tmp", out)
    print("KP_SHARD_OK", a.rank, len(res["samples"]), flush=True)


# ── analyze ────────────────────────────────────────────────────────────────────────────────────────────────────────
def analyze():
    """Merge shard*.pt (lin, polar) and shardR*.pt (linR). Per (rule, form): mean ± SE over samples of qa, qb; paired
    ratio of means vs cand on the same samples (± delta-method SE); qb/qa; progress pr (rank-0 shard of the form)."""
    S, prog = {}, {}
    for p in sorted(glob.glob(os.path.join(OUTDIR, "shard*.pt"))):
        sh = torch.load(p, weights_only=False)
        for b, rec in sh["samples"].items():
            S.setdefault(b, {}).update(rec)
        if "prog_raw" in sh:
            prog["linR" if "linR" in sh["args"].get("kinds", "lin,polar") else "lin"] = sh["prog_raw"]

    def ms(xs):
        m = sum(xs) / len(xs)
        return m, ((sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs)) ** 0.5 if len(xs) > 1 else float("nan"))

    def ratio_se(num, den):
        mn, md = sum(num) / len(num), sum(den) / len(den)
        Rr = mn / md
        res = [x - Rr * y for x, y in zip(num, den)]
        return Rr, (sum(r * r for r in res) / (len(res) - 1) / len(res)) ** 0.5 / abs(md)

    forms = sorted({k[1] for rec in S.values() for k in rec})
    out = {"forms": {}}
    for form in forms:
        bs = sorted(b for b in S if all((R, form) in S[b] for R in RULES))
        tab = {"n": len(bs), "samples": bs, "rows": {}}
        for R in RULES:
            row = {}
            for k in ("qa", "qb"):
                if k not in S[bs[0]][(R, form)]:
                    continue
                xs = [S[b][(R, form)][k] for b in bs]
                row[k] = ms(xs)
                row[k + "_ratio_vs_cand"] = ratio_se(xs, [S[b][("cand", form)][k] for b in bs])
            if "qb" in row:
                row["qb_over_qa"] = ratio_se([S[b][(R, form)]["qb"] for b in bs], [S[b][(R, form)]["qa"] for b in bs])
            if form == "polar":
                row["cos_lin_polar"] = ms([S[b][(R, form)]["cos_lin_polar"] for b in bs])
            row["D_norm"] = ms([S[b][(R, form)]["D_norm"] for b in bs])
            if form in prog:
                keys = S[bs[0]][(R, form)]["cs"]
                cbar = {key: sum(S[b][(R, form)]["cs"][key] for b in bs) / len(bs) for key in keys}
                row["progress"] = sum(cbar[key] * prog[form][R][key] for key in keys)
            tab["rows"][R] = row
        if "progress" in tab["rows"]["cand"]:
            for R in RULES:
                tab["rows"][R]["progress_ratio_vs_cand"] = tab["rows"][R]["progress"] / tab["rows"]["cand"]["progress"]
        out["forms"][form] = tab
    rr = out["forms"]["lin"]["rows"]["l1"]["qa_ratio_vs_cand"][0]
    out["verdict"] = "PASS" if abs(rr - 1.15) <= 0.12 else "FAIL" if abs(rr - 1.15) > 0.3 else "BETWEEN BANDS"
    json.dump(out, open(os.path.join(OUTDIR, "summary.json"), "w"), indent=1, default=str)
    f = lambda t: f"{t[0]:.4e} ± {t[1]:.1e}"
    g = lambda t: f"{t[0]:.3f} ± {t[1]:.3f}"
    print("qa = mean <g(w+Δ)-g(w), Δ> (exact); qb = mean ‖JΔ‖²_Hout (GN); ratio = paired ratio of means vs cand; "
          "pr = linear first-order progress c̄ ⟨ḡ2, P ḡ1⟩; ± = SE over noise samples")
    for form, tab in out["forms"].items():
        print(f"--- form {form}, n = {tab['n']} samples")
        for R, r in tab["rows"].items():
            msg = f"{R:10s} qa {f(r['qa'])} qa/cand {g(r['qa_ratio_vs_cand'])}"
            if "qb" in r:
                msg += f" | qb {f(r['qb'])} qb/cand {g(r['qb_ratio_vs_cand'])} qb/qa {g(r['qb_over_qa'])}"
            if "cos_lin_polar" in r:
                msg += f" | cos(lin,polar) {g(r['cos_lin_polar'])}"
            if "progress" in r:
                msg += f" | pr {r['progress']:.4e} pr/cand {r['progress_ratio_vs_cand']:.3f}"
            print(msg)
    print("VERDICT", out["verdict"], f"(form lin, qa ratio l1/cand = {rr:.3f}; prediction 1.15 ± 0.12)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run", "analyze"])
    ap.add_argument("--rank", type=int, default=0); ap.add_argument("--nrank", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default=os.path.join(ROOT, "data/openmath_instruct_2_2m_packed_seq2048_llama32"))
    ap.add_argument("--seq", type=int, default=2048); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4); ap.add_argument("--n_batches", type=int, default=50)
    ap.add_argument("--n_noise", type=int, default=48)
    ap.add_argument("--max_samples", type=int, default=0, help="timing: this many samples of this rank")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--fp32", action="store_true", help="fp32 forward (no autocast); precision check only")
    ap.add_argument("--kinds", default="lin,polar", help="step forms: lin, polar, linR")
    ap.add_argument("--gn_check", type=int, default=0, help="precision check on this many microbatches, then exit")
    ap.add_argument("--gn_polar", action="store_true", help="also the GN cost of the polar steps")
    a = ap.parse_args()
    if a.cmd == "prep":
        prep()
    elif a.cmd == "run":
        run(a)
    else:
        analyze()


if __name__ == "__main__":
    main()
