"""Cheap estimators of the per-pair branch curvature split w* = c_A/(c_A+c_B), compared with the exact JVP form of
branch_curvature.py at one checkpoint.

Per LoRA pair, branches u_A = B dA, u_B = dB A of the mean step (dA, dB), c(u) = u^T G u / ||u||_F^2 with G the
Gauss-Newton matrix of the mean token cross-entropy. For softmax CE, G is the Fisher of the model's own predictive
distribution: with labels y^_t ~ softmax(z_t) drawn independently at each target token, the per-token logit gradient
e_t = p_t - onehot(y^_t) has E[e_t] = 0 and E[e_t e_t^T] = diag p_t - p_t p_t^T, so for g^ = grad_W sum_t CE(z_t, y^_t)

    E[<g^, u>^2] = sum_t (J_t u)^T (diag p_t - p_t p_t^T) (J_t u)        (cross-token terms have mean zero)

which is the token SUM of branch_curvature's form; dividing by the token count gives its mean-over-tokens G.
<g^_W, B dA> = <g^_A, dA> and <g^_W, dB A> = <g^_B, dB> (g^_A = B^T g^_W, g^_B = g^_W A^T are the LoRA factor
gradients, times alpha/r, which also multiplies the JVP tangent), so ONE backward pass reads all 2 x n_pairs forms.

Estimators (all on the same mean step (dA, dB), from branch_curvature.mean_step_draws):
  seq      sampled-label sum-CE gradient of one sequence per pass (fp32, math SDPA, the exact form's numerics);
           `same` cycles the exact form's own contexts with fresh labels (estimates the SAME G), `fresh` reads new
           sequences (estimates the population G, the online use).
  micro    sampled labels drawn from a training micro-batch's own logits, the mean-CE loss backwarded on the retained
           graph (no extra forward): one sample per micro-batch, E[<g^,u>^2] = u^T G u / n (common 1/n, cancels in w*).
           Runs in the production dtype; times the extra backward against the micro-batch's forward + true backward.
  kl_*     curv_w's diagonal Kronecker P (x) Q (dimuon_split.kl_diag_ema_update, bias-corrected EMA with curv_beta) on
           true-label step gradients (mean of `accum` micro-batches: what the optimizer observes), true-label
           per-sequence gradients, or sampled-label per-sequence gradients; then kron_curv on (dA, dB).
  kfac     dense K-FAC: per adapted module (merged weight W, d_out x d_in), Sxx = sum_s x_s x_s^T over the module's
           input positions and Hdd = sum_s d_s d_s^T, d_s the sampled-label sum-CE gradient w.r.t. the module output
           (so Hdd estimates the Fisher/GN output factor, not the empirical Fisher), both over the `seq` part's passes
           (the exact form's contexts, cycled, fresh labels). With N positions and ntok target tokens over those passes,
           G_W ~ (Sxx/N) (x) (Hdd/N) per position, so for the merged-weight branch U (alpha/r included)
               u^T G u ~ tr(U^T Hdd U Sxx) / (N ntok)       (token-mean G, the exact form's normalisation)
           evaluated in r x r form (kfac_branch_quads); the Kronecker product is never formed. K-FAC drops the
           cross-position terms (attention couples positions) and the x/d correlation.
Quadratic-form statistics (means, standard errors, the paired share and its delta-method se) are nlalib.quadform.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .branch_curvature import (branch_energy, gn_quad, make_logits_fn, mean_step_draws, next_batch,
                               take_contexts)
from .dimuon_split import kl_diag_ema_update, kron_curv


def sample_labels(lg: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """One label per row of the (n, V) logits from softmax(lg)."""
    with torch.no_grad():
        return torch.multinomial(torch.softmax(lg.detach().float(), -1), 1, generator=gen).squeeze(1)


def projections(grads, pairs_idx, mA, mB) -> torch.Tensor:
    """(n_pairs, 2) float64: <g_A, dA>, <g_B, dB> per pair; grads is the flat list [gA_0, gB_0, gA_1, ...]."""
    out = []
    for i in pairs_idx:
        gA, gB = grads[2 * i], grads[2 * i + 1]
        out.append(torch.stack([(gA.float() * mA[i]).sum(), (gB.float() * mB[i]).sum()]))
    return torch.stack(out).double()


def masked_targets(lg_full, labels):
    m = labels[:, 1:] != -100
    return lg_full[:, :-1][m], labels[:, 1:][m]


def seq_pass(bare_model, params, c, mA, mB, gen, want_grads=False):
    """Sampled-label (and true-label) sum-CE factor gradients of one sequence c in the model's current dtype, through
    make_logits_fn (branch_curvature's forward). Returns (proj_sampled (n, 2), ntok, grads_sampled, grads_true)."""
    lg = make_logits_fn(bare_model, [], c)().float()
    y = c["labels"][:, 1:][c["labels"][:, 1:] != -100]
    yh = sample_labels(lg, gen)
    gs = torch.autograd.grad(F.cross_entropy(lg, yh, reduction="sum"), params, retain_graph=want_grads)
    gt = torch.autograd.grad(F.cross_entropy(lg, y, reduction="sum"), params) if want_grads else None
    n = len(params) // 2
    return projections(gs, range(n), mA, mB), int(y.numel()), (gs if want_grads else None), gt


def micro_pass(model, params, batch, mA, mB, gen, sync):
    """A training micro-batch's forward (production dtype, mean CE as HF), the sampled-label mean-CE backward on the
    retained graph, then the true-label backward. Returns (proj_sampled, ntok, true grads, timings)."""
    sync(); t0 = time.perf_counter()
    lg_full = model(**{k: v for k, v in batch.items() if k != "labels"}).logits
    lg, y = masked_targets(lg_full, batch["labels"])
    lg = lg.float()
    loss_t = F.cross_entropy(lg, y)
    sync(); t1 = time.perf_counter()
    yh = sample_labels(lg, gen)
    gs = torch.autograd.grad(F.cross_entropy(lg, yh), params, retain_graph=True)
    sync(); t2 = time.perf_counter()
    gt = torch.autograd.grad(loss_t, params)
    sync(); t3 = time.perf_counter()
    n = len(params) // 2
    return (projections(gs, range(n), mA, mB), int(y.numel()), gt,
            {"fwd": t1 - t0, "extra_sampled_bwd": t2 - t1, "true_bwd": t3 - t2})


class KLDiag:
    """curv_w's per-pair (P, Q) state fed by factor-gradient observations; w(dA, dB) via kron_curv."""

    def __init__(self, pairs, beta):
        self.pairs, self.beta = pairs, beta
        self.st = [dict() for _ in pairs]

    def observe(self, grads):
        for i, (A, B) in enumerate(self.pairs):
            kl_diag_ema_update(self.st[i], A.detach(), B.detach(), grads[2 * i], grads[2 * i + 1], self.beta)

    def w(self, mA, mB):
        out = []
        for i, (A, B) in enumerate(self.pairs):
            cA, cB = kron_curv(A.detach(), B.detach(), mA[i], mB[i], self.st[i]["kl_p"], self.st[i]["kl_q"])
            out.append((cA / (cA + cB)).item())
        return out


class KFACFactors:
    """Per adapted module: running sums Sxx = sum x x^T (module input, fp32) and Hdd = sum d d^T (gradient of the
    backwarded loss w.r.t. the module output, fp32) over positions, via a forward hook that also hooks the output's
    gradient. Attach only around the passes meant to feed it (the hooks fire on any forward/backward)."""

    def __init__(self, bare_model, names):
        self.mods = [bare_model.get_submodule(nm.split("[")[0]) for nm in names]
        self.adapters = [nm.split("[")[1].rstrip("]") if "[" in nm else "default" for nm in names]
        n = len(names)
        self.Sxx, self.Hdd = [None] * n, [None] * n
        self.nx, self.nd = [0] * n, [0] * n
        self.handles = []

    def scale(self, i):
        return float(self.mods[i].scaling[self.adapters[i]])

    @staticmethod
    def _add(acc, i, v):
        v = v.detach().reshape(-1, v.shape[-1]).float()
        g = v.T @ v
        acc[0][i] = g if acc[0][i] is None else acc[0][i].add_(g)
        acc[1][i] += v.shape[0]

    def attach(self):
        for i, m in enumerate(self.mods):
            def fwd(mod, inp, out, i=i):
                self._add((self.Sxx, self.nx), i, inp[0])
                if out.requires_grad:
                    out.register_hook(lambda g, i=i: self._add((self.Hdd, self.nd), i, g))
            self.handles.append(m.register_forward_hook(fwd))

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def kfac_branch_quads(A, B, dA, dB, Sxx, Hdd, s=1.0):
    """(tr(U_A^T H U_A S), tr(U_B^T H U_B S)) for U_A = s B dA, U_B = s dB A (float64), via r x r matrices:
    tr(U_A^T H U_A S) = s^2 <B^T H B, dA S dA^T>, tr(U_B^T H U_B S) = s^2 <dB^T H dB, A S A^T> (all symmetric)."""
    A, B, dA, dB, S, H = (t.double() for t in (A, B, dA, dB, Sxx, Hdd))
    qA = ((B.T @ H @ B) * (dA @ S @ dA.T)).sum()
    qB = ((dB.T @ H @ dB) * (A @ S @ A.T)).sum()
    return s * s * qA.item(), s * s * qB.item()


def branch_curv_estimators(*, ckpt, bare_model, model, optimizer, scheduler, pairs, names, train_iter, train_loader,
                           n_draws, accum, max_grad_norm, device, n_ctx, n_seq, n_micro, curv_beta, n_exact_check,
                           seed, log, parts=("seq", "micro", "kl")):
    t0 = time.time()
    n = len(pairs)
    sync = (lambda: torch.cuda.synchronize()) if torch.cuda.is_available() else (lambda: None)
    dAs, dBs, train_iter = mean_step_draws(ckpt=ckpt, bare_model=bare_model, model=model, optimizer=optimizer,
                                           scheduler=scheduler, pairs=pairs, train_iter=train_iter,
                                           train_loader=train_loader, n_draws=n_draws, accum=accum,
                                           max_grad_norm=max_grad_norm, device=device, log=log, t0=t0)
    mA = [torch.stack(x).mean(0) for x in dAs]
    mB = [torch.stack(x).mean(0) for x in dBs]
    del dAs, dBs
    E = np.array([branch_energy(A.detach(), B.detach(), mA[i], mB[i]) for i, (A, B) in enumerate(pairs)])
    ctx, train_iter = take_contexts(train_iter, train_loader, n_ctx, device)    # branch_curvature's contexts
    params = [p for A, B in pairs for p in (A, B)]
    optimizer.zero_grad(set_to_none=True)
    gen = torch.Generator(device=device).manual_seed(seed)
    rec = {"n_pairs": n, "names": names, "n_draws": n_draws, "grad_accum": accum, "n_ctx": n_ctx, "curv_beta": curv_beta,
           "E_A": E[:, 0].tolist(), "E_B": E[:, 1].tolist(), "param_dtype": str(params[0].dtype)}

    # ---- micro-batch sampled labels, production dtype (no extra forward), + KL-diag on true-label step grads ----
    parts = set(parts)
    rec["parts"] = sorted(parts)
    kl_step = KLDiag(pairs, curv_beta)
    P_micro, n_micro_tok, tm, acc = [], [], [], None
    kl_step_w = {}
    for j in range(n_micro if parts & {"micro", "kl"} else 0):
        b, train_iter = next_batch(train_iter, train_loader)
        b = {k: v.to(device) for k, v in b.items()}
        if int((b["labels"][:, 1:] != -100).sum()) == 0:
            continue
        p, nt, gt, tt = micro_pass(model, params, b, mA, mB, gen, sync)
        P_micro.append(p.cpu()); n_micro_tok.append(nt); tm.append(tt)
        acc = [g.float() / accum for g in gt] if acc is None else [a + g.float() / accum for a, g in zip(acc, gt)]
        if (j + 1) % accum == 0:
            kl_step.observe(acc)
            acc = None
            k_obs = (j + 1) // accum
            if k_obs in (4, 8, 16, 32, 64, 128):
                kl_step_w[k_obs] = kl_step.w(mA, mB)
        if j % 32 == 0:
            log({"event": "curv_est_micro", "j": j, **tt, "sec": time.time() - t0})
    if "micro" in parts:
        rec["micro"] = {"proj": torch.stack(P_micro).numpy().tolist(), "ntok": n_micro_tok, "timing": tm}
    if "kl" in parts:
        rec["kl_step"] = {"w_at_obs": kl_step_w}

    # ---- per-sequence timing in the production dtype (one forward + the sampled-label backward) ----
    if "seq" in parts:
        rec["seq_timing_prod_dtype"] = [micro_pass(model, params, c, mA, mB, gen, sync)[3] for c in ctx[:8]]

    # ---- per-sequence passes in float32 / math SDPA (the exact form's numerics) ----
    bare_model.float()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    params = [p for A, B in pairs for p in (A, B)]
    with sdpa_kernel(SDPBackend.MATH):
        same, same_tok, tsame = [], [], []
        for j in range(n_seq if "seq" in parts else 0):
            sync(); a = time.perf_counter()
            p, nt, _, _ = seq_pass(bare_model, params, ctx[j % n_ctx], mA, mB, gen)
            sync(); tsame.append(time.perf_counter() - a)
            same.append(p.cpu()); same_tok.append(nt)
        log({"event": "curv_est_seq_same", "sec": time.time() - t0})
        if "kfac" in parts:      # same contexts / pass count / numerics as seq_same, fresh labels
            kf = KFACFactors(bare_model, names)
            kf.attach()
            kproj, ktok, kq = [], [], {}
            for j in range(n_seq):
                p, nt, _, _ = seq_pass(bare_model, params, ctx[j % n_ctx], mA, mB, gen)
                kproj.append(p.cpu()); ktok.append(nt)
                if j + 1 in (n_ctx, n_seq):
                    assert kf.nx == kf.nd and len(set(kf.nx)) == 1, (kf.nx, kf.nd)
                    q = [kfac_branch_quads(A.detach(), B.detach(), mA[i], mB[i], kf.Sxx[i], kf.Hdd[i], kf.scale(i))
                         for i, (A, B) in enumerate(pairs)]
                    kq[j + 1] = {"q_A": [x[0] for x in q], "q_B": [x[1] for x in q], "n_pos": kf.nx[0],
                                 "ntok": int(sum(ktok))}
            kf.detach()
            rec["kfac"] = {"at_passes": kq, "proj": torch.stack(kproj).numpy().tolist(), "ntok": ktok,
                           "scale": [kf.scale(i) for i in range(n)]}
            del kf
            log({"event": "curv_est_kfac", "sec": time.time() - t0})
        kl_true, kl_samp = KLDiag(pairs, curv_beta), KLDiag(pairs, curv_beta)
        kl_true_w, kl_samp_w = {}, {}
        fresh, fresh_tok = [], []
        fctx, train_iter = (take_contexts(train_iter, train_loader, n_seq, device) if parts & {"seq", "kl"}
                            else ([], train_iter))
        for j, c in enumerate(fctx):
            p, nt, gs, gt = seq_pass(bare_model, params, c, mA, mB, gen, want_grads=True)
            fresh.append(p.cpu()); fresh_tok.append(nt)
            if "kl" in parts:
                kl_true.observe(gt); kl_samp.observe(gs)
            if "kl" in parts and j + 1 in (8, 16, 32, 64, 128):
                kl_true_w[j + 1] = kl_true.w(mA, mB)
                kl_samp_w[j + 1] = kl_samp.w(mA, mB)
        log({"event": "curv_est_seq_fresh", "sec": time.time() - t0})
    if "seq" in parts:
        rec["seq_same"] = {"proj": torch.stack(same).numpy().tolist(), "ntok": same_tok, "timing_fp32": tsame,
                       "ctx_ntok": [int((c["labels"][:, 1:] != -100).sum()) for c in ctx]}
        rec["seq_fresh"] = {"proj": torch.stack(fresh).numpy().tolist(), "ntok": fresh_tok}
    if "kl" in parts:
        rec["kl_seq_true"] = {"w_at_obs": kl_true_w}
        rec["kl_seq_sampled"] = {"w_at_obs": kl_samp_w}

    # ---- exact JVP form on the first pairs (verifies contexts and mean step reproduce curvature.json) ----
    pname = {id(p): nm for nm, p in bare_model.named_parameters()}
    ntok = sum(int((c["labels"][:, 1:] != -100).sum()) for c in ctx)
    chk = []
    for i in range(n_exact_check if "seq" in parts else 0):
        A, B = pairs[i]
        row = {"name": names[i]}
        for br, P, T in (("A", A, mA[i]), ("B", B, mB[i])):
            sync(); a = time.perf_counter()
            q = sum(gn_quad(make_logits_fn(bare_model, [pname[id(P)]], c), [P.detach()], [T.to(P.dtype)]).item()
                    for c in ctx)
            sync()
            row[f"c_{br}"] = q / ntok / max(E[i, 0 if br == "A" else 1], 1e-300)
            row[f"sec_{br}"] = time.perf_counter() - a
        chk.append(row)
        log({"event": "curv_est_exact_check", **row})
    rec["exact_check"] = chk
    torch.backends.cuda.matmul.allow_tf32 = tf32
    rec["sec"] = time.time() - t0
    log({"event": "curv_est_done", "sec": rec["sec"]})
    return rec


def write(rec, path):
    with open(path, "w") as f:
        json.dump(rec, f)


# ------------------------------------------------------------------------------------------------ offline summary
MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _module(name):
    return next(m for m in MODULES if f".{m}" in name)


def _agreement(w, w_ex, mods):
    w, w_ex = np.asarray(w, float), np.asarray(w_ex, float)
    ok = np.isfinite(w)
    r = {"corr": float(np.corrcoef(w[ok], w_ex[ok])[0, 1]), "median_w": float(np.median(w[ok])),
         "mean_abs_err": float(np.mean(np.abs(w[ok] - w_ex[ok])))}
    r["corr_by_module"] = {m[:-5] if m.endswith("_proj") else m: float(np.corrcoef(w[ok & (mods == m)],
                                                                                    w_ex[ok & (mods == m)])[0, 1])
                           for m in MODULES}
    return r


def _abs_agreement(cA, cB, cA_ex, cB_ex):
    """Absolute per-branch forms vs exact: Pearson corr of log c per branch and pooled over both branches, median of
    c/c_exact, and the spread of log10(c/c_exact) (std, IQR) pooled over both branches (a common factor is allowed)."""
    la, lb = np.log(np.asarray(cA, float)), np.log(np.asarray(cB, float))
    ea, eb = np.log(cA_ex), np.log(cB_ex)
    lr = np.concatenate([la - ea, lb - eb]) / np.log(10)
    ok = np.isfinite(lr)
    q1, q3 = np.percentile(lr[ok], [25, 75])
    return {"corr_logc_A": float(np.corrcoef(la, ea)[0, 1]), "corr_logc_B": float(np.corrcoef(lb, eb)[0, 1]),
            "corr_logc_pooled": float(np.corrcoef(np.concatenate([la, lb]), np.concatenate([ea, eb]))[0, 1]),
            "median_ratio_A": float(np.exp(np.median(la - ea))), "median_ratio_B": float(np.exp(np.median(lb - eb))),
            "median_ratio_pooled": float(10 ** np.median(lr[ok])), "std_log10_ratio": float(np.std(lr[ok])),
            "iqr_log10_ratio": float(q3 - q1)}


def summarize(exact_path, part_paths, step_sec=2.5, every=50):
    """Per estimator: Pearson corr of per-pair w* with the exact form (all pairs, per module type), median w*, mean
    |w* - w*_exact|, median se (sampled-label estimators), and cost."""
    from nlalib.quadform import share
    ex = json.load(open(exact_path))
    names = [r["name"] for r in ex["per_pair"]]
    cA = np.array([r["c_A"] for r in ex["per_pair"]])
    cB = np.array([r["c_B"] for r in ex["per_pair"]])
    w_ex = cA / (cA + cB)
    mods = np.array([_module(nm) for nm in names])
    out = {"exact": {"median_w": float(np.median(w_ex)), "n_pairs": len(names)}, "estimators": {}, "checks": {}}
    for path in part_paths:
        d = json.load(open(path))
        assert d["names"] == names, "pair order differs from curvature.json"
        EA, EB = np.array(d["E_A"]), np.array(d["E_B"])
        out["checks"][f"{d['parts']}_E_rel_err_max"] = float(max(
            np.max(np.abs(EA / np.array([r["E_A"] for r in ex["per_pair"]]) - 1)),
            np.max(np.abs(EB / np.array([r["E_B"] for r in ex["per_pair"]]) - 1))))
        for key, Ks in (("seq_same", (8, 16, 32, 64)), ("seq_fresh", (8, 32, 64)), ("micro", (16, 64, 256))):
            if key not in d:
                continue
            P = np.array(d[key]["proj"])
            for K in Ks:
                if K > len(P):
                    continue
                w, se = share(P[:K, :, 0], P[:K, :, 1], EA, EB)
                out["estimators"][f"{key}_K{K}"] = {**_agreement(w, w_ex, mods), "median_se": float(np.median(se)),
                                                    "w": w.tolist(), "se": se.tolist()}
                if key.startswith("seq"):     # token-mean form: sum_j <g^_j,u>^2 / sum_j ntok_j / ||u||^2
                    nt = float(np.sum(d[key]["ntok"][:K]))
                    c_a, c_b = (P[:K, :, 0] ** 2).sum(0) / nt / EA, (P[:K, :, 1] ** 2).sum(0) / nt / EB
                    out["estimators"][f"{key}_K{K}"].update(_abs_agreement(c_a, c_b, cA, cB))
        if "kfac" in d:
            for K, kq in d["kfac"]["at_passes"].items():
                c_a = np.array(kq["q_A"]) / (kq["n_pos"] * kq["ntok"]) / EA
                c_b = np.array(kq["q_B"]) / (kq["n_pos"] * kq["ntok"]) / EB
                out["estimators"][f"kfac_pass{K}"] = {**_agreement(c_a / (c_a + c_b), w_ex, mods),
                                                      **_abs_agreement(c_a, c_b, cA, cB), "n_pos": kq["n_pos"],
                                                      "ntok": kq["ntok"], "w": (c_a / (c_a + c_b)).tolist(),
                                                      "c_A": c_a.tolist(), "c_B": c_b.tolist()}
        for key in ("kl_step", "kl_seq_true", "kl_seq_sampled"):
            if key in d:
                for k_obs, w in d[key]["w_at_obs"].items():
                    out["estimators"][f"{key}_obs{k_obs}"] = {**_agreement(w, w_ex, mods), "w": w}
        if "seq_same" in d:
            tp = d["seq_timing_prod_dtype"]
            t_seq = float(np.median([t["fwd"] + t["extra_sampled_bwd"] for t in tp]))
            t_q = float(np.median([r["sec_A"] for r in d["exact_check"]] + [r["sec_B"] for r in d["exact_check"]]))
            out["cost"] = out.get("cost", {})
            out["cost"]["seq_pass_sec_prod_dtype"] = t_seq
            out["cost"]["seq_pass_sec_fp32_math"] = float(np.median(d["seq_same"]["timing_fp32"]))
            for K in (8, 32, 64):
                out["cost"][f"seq_K{K}_sec"] = K * t_seq
                out["cost"][f"seq_K{K}_frac_of_step_every{every}"] = K * t_seq / (every * step_sec)
            out["cost"]["exact_quad_sec_16ctx"] = t_q
            out["cost"]["exact_all_pairs_sec"] = 2 * len(names) * t_q
            out["checks"]["exact_recheck"] = [{**r, "c_A_json": float(cA[i]), "c_B_json": float(cB[i])}
                                              for i, r in enumerate(d["exact_check"])]
        if "micro" in d:
            tm = d["micro"]["timing"][2:]                      # skip warm-up
            f, xb, tb = (float(np.median([t[k] for t in tm])) for k in ("fwd", "extra_sampled_bwd", "true_bwd"))
            out["cost"] = out.get("cost", {})
            out["cost"].update(micro_fwd_sec=f, micro_true_bwd_sec=tb, micro_extra_sampled_bwd_sec=xb,
                               micro_extra_frac_of_microbatch=xb / (f + tb))
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact", default="results/ab_split/curvature.json")
    ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--out", default="results/ab_split/curv_estimators.json")
    a = ap.parse_args()
    s = summarize(a.exact, a.parts)
    with open(a.out, "w") as fh:
        json.dump(s, fh, indent=1)
    for k, v in s["estimators"].items():
        print(f"{k:24s} corr={v['corr']:.3f} med={v['median_w']:.3f} mae={v['mean_abs_err']:.3f} "
              + " ".join(f"{m}={c:.2f}" for m, c in v["corr_by_module"].items())
              + (f" | logc corr A={v['corr_logc_A']:.3f} B={v['corr_logc_B']:.3f} pooled={v['corr_logc_pooled']:.3f}"
                 f" ratio A={v['median_ratio_A']:.3g} B={v['median_ratio_B']:.3g}"
                 f" sd_log10={v['std_log10_ratio']:.3f} iqr={v['iqr_log10_ratio']:.3f}" if "corr_logc_A" in v else ""))
    print(json.dumps({"exact": s["exact"], "checks": s["checks"], "cost": s.get("cost")}, indent=1))
