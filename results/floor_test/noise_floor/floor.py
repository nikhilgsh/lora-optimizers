"""Noise-floor test of the whole-network noisy-quadratic model (docs/notes/polar_step_flow.md §5i, §4 Lemma 4).

Model: Δ = -ε P m,  H ≈ JᵀH_out J,  Cov ζ ≈ c JᵀH_out J.  At constant ε the stationary fluctuation is Σ = (εc/2) P and
the floor is
    F = ½ tr(HΣ) = (εc/4) tr(HP) = (εc/4) tr(H_out K_P),   K_P = J P Jᵀ.
Here εP is one operator 𝒫 (ε folded in through the per-pair merged-Frobenius gain), so F = (c/4) tr(H𝒫) with
    c := tr(𝒫 Cov ζ) / tr(𝒫 H)          (𝒫-weighted noise scale; then F = ¼ tr(𝒫 Cov ζ) identically)
    c_I := tr Cov ζ / tr GN              (unweighted; F_model = (c_I/4) tr(H𝒫) uses Cov ζ ≈ c_I·GN instead)

States: /mnt/ceph/users/nghosh/lora_ckpt/long_pair/{lin_cand_lr0.12 (arm cand), lin_cand_l1_lr0.12 (arm l1)}/ckpt_step2000,
llama32 openmath r256 B16, alpha/r = 1. Each arm uses its own state and its own 𝒫.

𝒫 per side (A: rows of A, r x d_in; B: rows of Bᵀ, r x d_out), results/kp_test "linR" form:
    W_side(X) = R̄^-1/2 X Y,  Y = S Sᵀ, S = diag(Dinv) X_U,  X_U = I + U(λ^-1/2 - 1)Uᵀ  (results/common/states.side, "cand")
    λ = K/ℓ (cand), λ = K (l1: --lowrank_track_level_one deploys K at level 1);
    R̄ = mean_b ζ_b Y ζ_bᵀ (sample covariance of the rows in the metric, 48 noise samples, n-1 normalised).
    𝒫_side = ḡ_side · W_side, ḡ_side = mean_b s_b / ‖W_side(x_b)‖_F, s_b the merged-Frobenius pair scale
    (optim.merged_fro_step, ‖B dA + dB A‖_F = lr η(2000), lr = 0.12, η(2000) = 1 - 2000/9000) for input x_b:
      gain "mom" (primary): x_b = ḡ + κ ζ_b, κ = sqrt(ν - 1/n_noise): the Nesterov input of the run (cw_nesterov, β1 = 0.9,
             EMA m = β m + (1-β) g, n = β m + (1-β) g) has unit mean gain and white-noise variance ν = Σ_k a_k² = 0.0706; ḡ
             (48-sample mean) already carries noise variance 1/n_noise, so κ tops it up to ν.
      gain "kp":  x_b = ζ_b (results/kp_test convention; no momentum averaging; smaller gain by ~sqrt(ν)).
Noise: g_b = B16 factor gradient (4 microbatches x 4 seqs x 2048, token-mean CE / accum) of batch b = 0..47 of the seed-3
loader; ζ_b = g_b - ḡ. Cov ζ = Σ_b ζ_b ζ_bᵀ / (n-1): per-B16-gradient covariance.
H: the Gauss-Newton of the eval-set loss (kp_test's 10 batches of the seed-1 loader = 40 microbatches), token weights
ω_t = 1/(n_tok(mb) · 40): the per-token mean CE over the 10 batches.

tr(H𝒫) by output-space Hutchinson: tr(H_out K) = E_u ⟨v, 𝒫 v⟩, v = Jᵀ(√ω M u), M = diag(√p) - p√pᵀ (M Mᵀ = diag p - ppᵀ),
u Rademacher over every (label token, vocab) position; Jᵀ by one backward per probe (K probes per forward, retained
graph). Per probe and side the shard stores ⟨v, W v⟩ and ‖v‖², so tr(GN) comes from the same probes.
Cross-check (noise role, after the probes): E_w[wᵀHw] with w ~ N(0, 𝒫) (w_side = sqrt(ḡ) R̄^-1/4 Ṽ Sᵀ, Ṽ iid normal), wᵀHw from kp_test's
central-difference GN (two fp32 forwards; w scaled to a fixed output signal, one probe repeated at half scale).

Units: L = per-token mean CE (nats); Cov ζ is the covariance of one B16 optimizer gradient; F is in nats.

run (4 GPUs of ONE allocation, srun --jobid=<id> --overlap):
  srun ... --gres=gpu:1 python results/floor_test/noise_floor/floor.py run --arm cand --role noise --out results/floor_test/noise_floor/cand_noise.pt
  srun ... --gres=gpu:1 python results/floor_test/noise_floor/floor.py run --arm cand --role hutch --out results/floor_test/noise_floor/cand_hutch.pt
  (same for --arm l1)
  python results/floor_test/noise_floor/floor.py analyze          # floor_summary.json + table (analyze.log)
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as Fn

ROOT = "/mnt/home/nghosh/lora"
# results dirs are not packages (bootstrap): states (applied metrics), jfun (psd roots), jfun_accum (adapter)
sys.path.insert(0, os.path.join(ROOT, "results/common"))
sys.path.insert(0, os.path.join(ROOT, "results/t_vs_gn"))

CK = {"cand": "/mnt/ceph/users/nghosh/lora_ckpt/long_pair/lin_cand_lr0.12/ckpt_step2000",
      "l1": "/mnt/ceph/users/nghosh/lora_ckpt/long_pair/lin_cand_l1_lr0.12/ckpt_step2000"}
OUTDIR = os.path.join(ROOT, "results/floor_test/noise_floor")
LR, MAX_STEPS, STEP, BETA1 = 0.12, 9000, 2000, 0.9
TARGET_JITTER = {"cand": 3.36e-3, "l1": 4.57e-3}       # results/m0_jitter: L(w_last) - L(w̄), eval batches
TARGET_DIFF = 5.66e-3 * 0.778                           # results/t_vs_gn/m0_fit.py: b η(2000)
f64 = torch.float64


def eta():
    return 1.0 - STEP / MAX_STEPS


def nesterov_nu(b=BETA1, n=2000):
    a = [b * (1 - b) + (1 - b)] + [b * (1 - b) * b ** k for k in range(1, n)]
    assert abs(sum(a) - 1) < 1e-9
    return sum(x * x for x in a)


class Rule:
    def __init__(self, f, lam, dev):
        self.Dinv, self.U = f["Dinv"].to(dev), f["U"].to(dev)
        assert (lam > 0).all()
        self.a = lam.to(dev).rsqrt() - 1.0

    def X(self, v):
        return v + ((v @ self.U) * self.a) @ self.U.T

    def S(self, v):            # v S
        return self.X(v * self.Dinv)

    def St(self, v):           # v Sᵀ
        return self.X(v) * self.Dinv

    def Y(self, v):
        return self.St(self.S(v))

    def W(self, z):            # linR: R̄^-1/2 z Y
        return self.Ri @ self.Y(z)


def run(a):
    from datasets import load_from_disk
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM
    from lora_playground.data import PackingCollator
    from lora_playground.optim import merged_fro_step
    from jfun_accum import adapter_factors
    from states import Checkpoint, pair_index, side
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda"); t0 = time.time()
    torch.manual_seed(1000 + a.seed)
    ck = Checkpoint(CK[a.arm], adapter=True)
    assert ck.step == STEP and not ck.main_diag, (ck.step, ck.main_diag)
    fac = adapter_factors(ck.adapter)
    names = sorted(fac, key=pair_index)
    assert len(names) == 112 and [pair_index(n) for n in names] == list(range(112))
    fac = {n: (fac[n][0].to(dev), fac[n][1].to(dev)) for n in names}
    rules = {}
    for i in range(112):
        for s in "AB":
            f = side(ck, i, s, "cand", dev=dev, dtype=torch.float32)
            rules[(i, s)] = Rule(f, f["lam"] if a.arm == "cand" else f["K"], dev)
    print(f"[{a.arm}/{a.role}] rules built {time.time() - t0:.0f}s", flush=True)

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mods = dict(model.named_modules())
    W0 = {n: mods[n].weight.data.clone() for n in names}
    for n in names:
        mods[n].weight.requires_grad_(True)
    weights = [mods[n].weight for n in names]
    Wlm = model.lm_head.weight          # (V, D), tied, frozen

    def loader(seed):
        ds = load_from_disk(os.path.join(a.data_dir, "train"))
        return iter(DataLoader(ds, batch_size=a.batch, shuffle=True, generator=torch.Generator().manual_seed(seed),
                               drop_last=True, collate_fn=PackingCollator(seq_length=a.seq, mask_dtype=torch.float32)))
    it = loader(1)
    micro = [next(it) for _ in range(a.n_batches * a.accum)]
    it = loader(a.noise_seed)
    noise = [[next(it) for _ in range(a.accum)] for _ in range(a.n_noise)]
    denom_eval = a.accum * a.n_batches

    def set_w(dfac=None, sign=1.0):
        with torch.no_grad():
            for n in names:
                B, A = fac[n]
                if dfac is not None:
                    B, A = B + sign * dfac[n][0], A + sign * dfac[n][1]
                mods[n].weight.data.copy_(W0[n] + B @ A)
                mods[n].weight.grad = None

    hold = {"fp32": False}

    def hidden(c):
        c = {k: v.to(dev) for k, v in c.items()}
        labels = c.pop("labels")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not hold["fp32"]):
            h = model.model(input_ids=c["input_ids"], attention_mask=c.get("attention_mask"),
                            **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")}
                            ).last_hidden_state[:, :-1]
        lb = labels[:, 1:]; m = lb != -100
        return h[m].float(), lb[m]

    def project(gW_list, acc=None):
        out = {} if acc is None else acc
        with torch.no_grad():
            for n, gW in zip(names, gW_list):
                B, A = fac[n]
                gB, gA = gW @ A.T, B.T @ gW
                if acc is None:
                    out[n] = (gB, gA)
                else:
                    out[n][0].add_(gB); out[n][1].add_(gA)
        return out

    def grad(mbs, denom):
        set_w()
        for c in mbs:
            h, lb = hidden(c)
            loss = Fn.cross_entropy(model.lm_head(h).float(), lb, reduction="sum") / (lb.numel() * denom)
            loss.backward()
            del h, loss
        return project([w.grad for w in weights])

    @torch.no_grad()
    def gn_cost(dfac):
        tot = 0.0
        for c in micro:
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
            tot += s / (lb.numel() * denom_eval)
        set_w()
        return tot

    def sides(x, n):           # (rows_A, rows_Bᵀ) of (gB, gA)
        return x[n][1], x[n][0].T

    res = {"arm": a.arm, "role": a.role, "args": vars(a), "eta": eta(), "lr": LR, "ckpt": CK[a.arm]}

    # ── pass 1: ḡ and R̄ per side (every role needs W) ──
    import jfun
    tn = time.time()
    gsum = {n: (torch.zeros_like(fac[n][0]), torch.zeros_like(fac[n][1])) for n in names}
    Racc = {k: torch.zeros(256, 256, device=dev) for k in rules}
    keep = [] if a.role == "noise" else None
    for b in range(a.n_noise):
        gb = grad(noise[b], a.accum)
        with torch.no_grad():
            for i, n in enumerate(names):
                gsum[n][0].add_(gb[n][0]); gsum[n][1].add_(gb[n][1])
                for s_, x in zip("AB", sides(gb, n)):
                    z = rules[(i, s_)].S(x)
                    Racc[(i, s_)].add_(z @ z.T)
        if keep is not None:
            keep.append({n: (gb[n][0].cpu(), gb[n][1].cpu()) for n in names})
        del gb
    N = a.n_noise
    gbar = {n: (gsum[n][0] / N, gsum[n][1] / N) for n in names}
    del gsum
    for i, n in enumerate(names):
        for s_, x in zip("AB", sides(gbar, n)):
            z = rules[(i, s_)].S(x)
            Rb = ((Racc[(i, s_)] / N - z @ z.T).double() * N / (N - 1))
            e, V = torch.linalg.eigh(0.5 * (Rb + Rb.T))
            e = e.clamp_min(e.max() * 1e-14)
            rules[(i, s_)].Ri = ((V * e.rsqrt()) @ V.T).float()
            rules[(i, s_)].Ri4 = ((V * e.pow(-0.25)) @ V.T).float()
            rules[(i, s_)].trRhalf = e.sqrt().sum().item()
    del Racc
    print(f"[{a.arm}/{a.role}] pass 1: {N} noise gradients {time.time() - tn:.0f}s", flush=True)
    keys = [(i, s_) for i in range(112) for s_ in "AB"]

    def save():
        torch.save(res, a.out + ".tmp"); os.replace(a.out + ".tmp", a.out)

    # ── noise role: tr(W Cov ζ), tr Cov ζ, gains, HVP cross-check ──
    if a.role == "noise":
        nu = nesterov_nu(); kappa = math.sqrt(max(nu - 1.0 / N, 0.0))     # smoke runs (N < 15) clamp
        res.update(nu=nu, kappa=kappa)
        tW = {k: 0.0 for k in keys}; tI = {k: 0.0 for k in keys}
        gains = {g: {k: [] for k in keys} for g in ("mom", "kp")}
        dnorm = {g: [] for g in ("mom", "kp")}
        for b in range(N):
            zeta = {n: (keep[b][n][0].to(dev) - gbar[n][0], keep[b][n][1].to(dev) - gbar[n][1]) for n in names}
            with torch.no_grad():
                for gname in ("mom", "kp"):
                    d2 = 0.0
                    for i, n in enumerate(names):
                        if gname == "kp":
                            xA, xB = sides(zeta, n)
                        else:
                            xA = gbar[n][1] + kappa * zeta[n][1]; xB = (gbar[n][0] + kappa * zeta[n][0]).T
                        WA, WBt = rules[(i, "A")].W(xA), rules[(i, "B")].W(xB)
                        B, A = fac[n]
                        dA, dB, s_, _ = merged_fro_step(A[None], B[None], WA[None], WBt.T[None], LR * eta())
                        s_ = float(torch.as_tensor(s_).reshape(-1)[0].item())
                        gains[gname][(i, "A")].append(s_ / WA.norm().item())
                        gains[gname][(i, "B")].append(s_ / WBt.norm().item())
                        d2 += (dA.square().sum() + dB.square().sum()).item()
                    dnorm[gname].append(math.sqrt(d2))
                for i, n in enumerate(names):
                    for s_, x in zip("AB", sides(zeta, n)):
                        tW[(i, s_)] += (x * rules[(i, s_)].W(x)).sum().item() / (N - 1)
                        tI[(i, s_)] += x.square().sum().item() / (N - 1)
            del zeta
        keep = None
        res.update(tW=tW, tI=tI, trRhalf={k: rules[k].trRhalf for k in keys},
                   gain={g: {k: sum(v) / len(v) for k, v in gains[g].items()} for g in gains},
                   gain_cv={g: {k: (torch.tensor(v).std() / torch.tensor(v).mean()).item() for k, v in gains[g].items()}
                            for g in gains},
                   step_norm={g: sum(v) / len(v) for g, v in dnorm.items()})
        print(f"[{a.arm}/noise] tW/trR^1/2 check (should be 1): "
              f"{sum(tW.values()) / sum(rules[k].trRhalf for k in keys):.6f}; |Δ| mom {res['step_norm']['mom']:.3e} "
              f"kp {res['step_norm']['kp']:.3e}; {time.time() - t0:.0f}s", flush=True)
        save()
    # ── Hutchinson probes (both roles) ──
    res["probes"] = []
    gen = torch.Generator(device=dev); gen.manual_seed(7919 * (a.seed + 1) + (0 if a.role == "noise" else 17))
    tstart = time.time()
    while len(res["probes"]) < a.n_probes and (time.time() - tstart) / 60 < a.probe_minutes:
        tp = time.time(); K = a.probes_per_fwd
        vs = [None] * K
        set_w()
        for c in micro:
            h, lb = hidden(c)
            om = 1.0 / (lb.numel() * denom_eval)
            dhs = [torch.empty_like(h) for _ in range(K)]
            with torch.no_grad():
                for j0 in range(0, h.shape[0], a.chunk):
                    p = torch.softmax(model.lm_head(h[j0:j0 + a.chunk]).float(), -1)
                    sp = p.sqrt()
                    for k in range(K):
                        u = torch.randint(0, 2, p.shape, device=dev, generator=gen).float().mul_(2).sub_(1)
                        e = sp * u - p * (sp * u).sum(-1, keepdim=True)
                        dhs[k][j0:j0 + a.chunk] = (e @ Wlm) * math.sqrt(om)
                        del u, e
                    del p, sp
            for k in range(K):
                gW = torch.autograd.grad(h, weights, grad_outputs=dhs[k], retain_graph=k < K - 1)
                vs[k] = project(gW, vs[k])
                del gW
            del h, dhs
        with torch.no_grad():
            for k in range(K):
                qW, qI = {}, {}
                for i, n in enumerate(names):
                    for s_, x in zip("AB", sides(vs[k], n)):
                        qW[(i, s_)] = (x * rules[(i, s_)].W(x)).sum().item()
                        qI[(i, s_)] = x.square().sum().item()
                res["probes"].append({"qW": qW, "qI": qI})
        del vs
        save()
        print(f"[{a.arm}/{a.role}] probes {len(res['probes'])} ({time.time() - tp:.0f}s per {K}) "
              f"last qI sum {sum(res['probes'][-1]['qI'].values()):.4e}", flush=True)
    print("FLOOR_SHARD_OK", a.arm, a.role, len(res["probes"]), flush=True)
    if a.role == "noise" and a.hvp_probes:
        # HVP cross-check: w ~ N(0, 𝒫_mom), wᵀHw by central-difference GN with an fp32 forward (bf16 rounding of
        # h(w ± αw) swamps a random direction's tiny output change). α puts the expected signal α² tr(H𝒫) at
        # a.hvp_signal; probe 0 is repeated at α/2 (linearity check of the central difference).
        hold["fp32"] = True
        trHP = sum(sum(res["gain"]["mom"][k] * p["qW"][k] for k in keys) for p in res["probes"]) / len(res["probes"])
        alpha = math.sqrt(a.hvp_signal / trHP)
        res["hvp"], res["hvp_half"], res["hvp_alpha"] = [], None, alpha
        gm = res["gain"]["mom"]
        for j in range(a.hvp_probes):
            th = time.time()
            w = {}
            with torch.no_grad():
                for i, n in enumerate(names):
                    B, A = fac[n]
                    VA = torch.randn(A.shape, device=dev); VB = torch.randn(B.shape[1], B.shape[0], device=dev)
                    rA, rB = rules[(i, "A")], rules[(i, "B")]
                    wA = math.sqrt(gm[(i, "A")]) * (rA.Ri4 @ rA.St(VA))
                    wBt = math.sqrt(gm[(i, "B")]) * (rB.Ri4 @ rB.St(VB))
                    w[n] = (wBt.T.contiguous() * alpha, wA * alpha)
            q = gn_cost(w) / alpha ** 2
            res["hvp"].append(q)
            if j == 0:
                wh = {n: (w[n][0] * 0.5, w[n][1] * 0.5) for n in names}
                res["hvp_half"] = gn_cost(wh) / (alpha * 0.5) ** 2
                del wh
            print(f"[{a.arm}/noise] hvp probe {j}: wᵀHw {q:.5e} (alpha {alpha:.3e}; half-scale {res['hvp_half']:.5e}) "
                  f"Hutchinson tr(H𝒫) {trHP:.5e} {time.time() - th:.0f}s", flush=True)
            del w
            save()
        print("FLOOR_HVP_OK", a.arm, len(res["hvp"]), flush=True)


def analyze(a):
    sh = {}
    for p in sorted(glob.glob(os.path.join(OUTDIR, "*_noise.pt")) + glob.glob(os.path.join(OUTDIR, "*_hutch.pt"))):
        r = torch.load(p, weights_only=False)
        sh[(r["arm"], r["role"])] = r

    def ms(xs):
        n = len(xs); m = sum(xs) / n
        return m, (sum((x - m) ** 2 for x in xs) / (n - 1) / n) ** 0.5 if n > 1 else float("nan")

    out = {"arms": {}, "targets": {"jitter": TARGET_JITTER, "diff_b_eta": TARGET_DIFF}}
    for arm in ("cand", "l1"):
        nz = sh.get((arm, "noise"))
        if nz is None or "tW" not in nz:
            continue
        probes = nz.get("probes", []) + sh.get((arm, "hutch"), {}).get("probes", [])
        row = {"n_probes": len(probes), "nu": nz["nu"], "step_norm": nz["step_norm"]}
        trCovI = sum(nz["tI"].values())
        qI = [sum(p["qI"].values()) for p in probes]
        trGN = ms(qI)
        row["trCov_I"], row["trGN"] = trCovI, trGN
        row["c_I"] = trCovI / trGN[0]
        for g in ("mom", "kp"):
            gn = nz["gain"][g]
            trPCov = sum(gn[k] * nz["tW"][k] for k in gn)
            qP = [sum(gn[k] * p["qW"][k] for k in gn) for p in probes]
            trHP = ms(qP)
            c = trPCov / trHP[0]
            row[g] = {"trPCov": trPCov, "trHP": trHP, "trHP_relSE": trHP[1] / trHP[0], "c": c,
                      "F": trPCov / 4, "F_model": row["c_I"] * trHP[0] / 4,
                      "hvp_trHP": ms(nz["hvp"]) if g == "mom" and len(nz.get("hvp", [])) > 1 else None}
        out["arms"][arm] = row
    if len(out["arms"]) == 2:
        A, B = out["arms"]["cand"], out["arms"]["l1"]
        for g in ("mom", "kp"):
            for F in ("F", "F_model"):
                out[f"{g}_{F}_ratio"] = B[g][F] / A[g][F]
                out[f"{g}_{F}_diff"] = B[g][F] - A[g][F]
        rr, dd = out["mom_F_ratio"], out["mom_F_diff"]
        fail = rr < 1.05 or not (TARGET_DIFF / 3 <= dd <= 3 * TARGET_DIFF)
        ok = 1.15 <= rr <= 1.4 and TARGET_DIFF / 2 <= dd <= 2 * TARGET_DIFF
        out["verdict"] = "PASS" if ok else "FAIL" if fail else "BETWEEN BANDS"
    # independent noise-set replicates (--noise_seed != 3): F = ¼ tr(𝒫 Cov ζ) with each set's own R̄, gains, Cov ζ
    rep = {}
    for p in sorted(glob.glob(os.path.join(OUTDIR, "*_noise_s*.pt"))):
        r = torch.load(p, weights_only=False)
        if "tW" not in r:
            continue
        rep.setdefault(r["args"]["noise_seed"], {})[r["arm"]] = {
            g: sum(r["gain"][g][k] * r["tW"][k] for k in r["tW"]) / 4 for g in ("mom", "kp")}
    reps ={3: {arm: {g: out["arms"][arm][g]["F"] for g in ("mom", "kp")} for arm in out["arms"]}}
    reps.update({s: v for s, v in rep.items() if len(v) == 2})
    out["replicates"] = {str(s): {"F": v, **{f"{g}_ratio": v["l1"][g] / v["cand"][g] for g in ("mom", "kp")},
                                  **{f"{g}_diff": v["l1"][g] - v["cand"][g] for g in ("mom", "kp")}}
                         for s, v in reps.items() if len(v) == 2}
    json.dump(out, open(os.path.join(OUTDIR, "floor_summary.json"), "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze"])
    ap.add_argument("--arm", choices=list(CK), default="cand")
    ap.add_argument("--role", choices=["noise", "hutch"], default="hutch")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--data_dir", default=os.path.join(ROOT, "data/openmath_instruct_2_2m_packed_seq2048_llama32"))
    ap.add_argument("--seq", type=int, default=2048); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4); ap.add_argument("--n_batches", type=int, default=10)
    ap.add_argument("--n_noise", type=int, default=48)
    ap.add_argument("--noise_seed", type=int, default=3, help="noise-batch loader seed (3 = kp_test's; others: replicates)")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--n_probes", type=int, default=400)
    ap.add_argument("--probes_per_fwd", type=int, default=4)
    ap.add_argument("--probe_minutes", type=float, default=30.0)
    ap.add_argument("--hvp_probes", type=int, default=4)
    ap.add_argument("--hvp_signal", type=float, default=1e-4, help="target α² tr(H𝒫) of the FD cross-check")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    else:
        analyze(a)


if __name__ == "__main__":
    main()
