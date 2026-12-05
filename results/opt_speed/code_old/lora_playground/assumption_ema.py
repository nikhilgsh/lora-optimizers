"""Resolved-mean version of the assumption probe (lora_playground/assumption_probe.py): many draws split into
independent groups whose sums are saved and merged, then (optionally) a directional-derivative pass (T2).

Notation per adapted matrix i (PEFT scale s_i = alpha/r):
  G     = dL_batch/dW_i, the dense gradient of the merged weight (read off the frozen base weight's .grad, enabled
          for the probe draws only and removed before clipping, so the optimizer step is the production one)
  x     = (A.grad, B.grad) = s (B^T G, G A^T), unclipped;  xbar = E x, zeta = x - xbar
  step  = (dA, dB) from the reloaded optimizer state;  U = B0 dA + dB A0;  S = median_i sqrt(E||U_i||^2);  u = -U/S
  w_i   = s^2 sum_k (||b_k||^2/d_out + ||a_k||^2/d_in): for factors of random direction, E||x_i||^2 = w_i ||G_i||^2
  J(g)  = s (B x_A + x_B A), the normalised-SGD merged direction (note Appendix C); <G, J(g)> = ||x||^2 exactly.
          Z_d = ||J(g_d)|| over all matrices (global) and Z_{i,d} per matrix.

accumulate(groups): group g reseeds the data order with (seed_base + g) and takes group_size draws, so its draws do
not depend on which job runs it. Saved per group (group<g>.pt): count; per matrix sums of x (Sx), step (Sd),
Gram(x_d) (SG, r x r, float64), G_d (SGd), x_d / Z_d (SxZ), x_d / Z_{i,d} (SxZi); per matrix scalar sums ||x||^2,
<x, step>, ||U||^2, ||G||^2, ||x||^2/Z_d, ||x||^2/Z_{i,d}; Z_d, Z_{i,d} per draw; w_i, s_i; first-draw checks.

analyse(dir) merges all groups (n draws, G groups):
  T1 (as assumption_probe.py), SNR_f, m, N, S T m (update_noise.py's estimators);
  dense: per matrix gbar2_i = ||mean G||^2 - E||xi_i||^2/n,  E||xi_i||^2 = (sum ||G_d||^2 - n ||mean G||^2)/(n-1);
         SNR_f formula = sum w gbar2 / sum w E||xi||^2;  uptake ratios xbar2_i / (w_i gbar2_i), Ezeta2_i / (w_i Exi2_i);
  Appendix C: for v_d = x_d / Z_d (or / Z_{i,d}):  N_C = n/(n-1) (mean <x,v> - <xbar, vbar>),
         m_C = <xbar, vbar> - N_C/n,  omega_C = (m_C/N_C) / SNR_f;  CV of Z.
  SEs by delete-one-group jackknife (G >= 2).
t2(dir): fresh draws, J_d xbar_h by +-eps injected steps for each group mean xbar_h; gamma_c from g != h pairs
  (unbiased); omega = mean gamma(xbar) / mean gamma(zeta'). SEs: jackknife over T2 draws and over groups, combined.
"""
from __future__ import annotations

import glob
import math
import os
import statistics

import torch

from .assumption_probe import _gram, load_ema_adapter
from .checkpoint import load_checkpoint
from .training_kernel import batch_to_device, count_tokens


class _Ctx:
    def __init__(self, ckpt, bare_model, model, optimizer, scheduler, pairs, names, train_loader, grad_accum,
                 max_grad_norm, device, ema_adapter):
        self.ckpt, self.bare_model, self.model, self.optimizer, self.scheduler = ckpt, bare_model, model, optimizer, scheduler
        self.pairs, self.names, self.train_loader, self.grad_accum = pairs, names, train_loader, grad_accum
        self.max_grad_norm, self.device, self.ema_adapter = max_grad_norm, device, ema_adapter
        self.ema = load_ema_adapter(ema_adapter, pairs, names) if ema_adapter else None
        self.train_iter = None
        mods = dict(model.named_modules())
        self.bases, self.scales = [], []
        for n in names:
            mname, key = n.rsplit("[", 1)
            key = key[:-1]
            mod = mods[mname]
            self.bases.append(mod.base_layer.weight)
            self.scales.append(float(mod.scaling[key]))
        self.lora_params = [p for A, B in pairs for p in (A, B)]
        opairs = getattr(optimizer, "pairs", None)
        if opairs is not None:   # pair_state is indexed in the optimizer's pair order; it must be ours
            assert len(opairs) == len(pairs) and all(oa is A and ob is B for (oa, ob), (A, B) in zip(opairs, pairs)), \
                "optimizer.pairs order differs from collect_lora_pairs_named order"

    def reseed(self, seed):
        torch.manual_seed(seed)
        self.train_iter = iter(self.train_loader)

    def reload(self):
        load_checkpoint(self.ckpt, bare_model=self.bare_model, optimizer=self.optimizer, scheduler=self.scheduler)
        if self.ema is not None:
            with torch.no_grad():
                for (A, B), (a, b) in zip(self.pairs, self.ema):
                    A.copy_(a.to(A.dtype)); B.copy_(b.to(B.dtype))

    def factor_weights(self):
        """w_i = s^2 sum_k (||b_k||^2/d_out + ||a_k||^2/d_in) at the current (reloaded) factors."""
        out = []
        for (A, B), s in zip(self.pairs, self.scales):
            d_out, d_in = B.shape[0], A.shape[1]
            out.append(s * s * (B.float().square().sum().item() / d_out + A.float().square().sum().item() / d_in))
        return out

    def set_buffer(self, h):
        """Replace every pair's momentum buffer (pair_state m_A, m_B) by h = [(hA, hB)]; other state untouched."""
        for i, (hA, hB) in enumerate(h):
            st = self.optimizer.pair_state[i]
            st["m_A"].copy_(hA.to(st["m_A"].device, st["m_A"].dtype))
            st["m_B"].copy_(hB.to(st["m_B"].device, st["m_B"].dtype))

    def get_buffer(self):
        return [(self.optimizer.pair_state[i]["m_A"].detach().float().clone(),
                 self.optimizer.pair_state[i]["m_B"].detach().float().clone()) for i in range(len(self.pairs))]

    def draw(self, dense=False, buffer=None):
        """Fresh gradient + ordinary step, mirroring training_kernel.run_one_train_step (zero_grad, grad_accum x
        (fwd, loss/k backward, zero-token microbatches skipped), clip over model.parameters(), optimizer.step()).
        With dense=True the base weights carry grads during the backward only; they are read and removed before the
        clip, so the clip and the step see exactly the production gradients.
        Returns (x unclipped fp32, steps, pre factors, grad_l2, dense G list or None)."""
        self.reload()
        if buffer is not None:
            self.set_buffer(buffer)
        pre = [(A.detach().clone(), B.detach().clone()) for A, B in self.pairs]
        self.optimizer.zero_grad(set_to_none=True)
        if dense:
            for W in self.bases:
                W.grad = None
                W.requires_grad_(True)
        k = self.grad_accum
        tokens_total = 0
        try:
            for _ in range(k):
                try:
                    batch = next(self.train_iter)
                except StopIteration:
                    self.train_iter = iter(self.train_loader)
                    batch = next(self.train_iter)
                batch = batch_to_device(batch, self.device)
                t = count_tokens(batch)
                if t == 0:
                    continue
                out = self.model(**batch)
                (out.loss / k).backward()
                tokens_total += t
            if tokens_total == 0:
                raise RuntimeError("all microbatches had zero supervised tokens")
            G = None
            if dense:   # on the host: 1.4 GB fp32 on Qwen2.5-0.5B, rank-independent; OOMed 48 GB cards at r64+
                G = [W.grad.detach().to("cpu").float() for W in self.bases]
        finally:
            if dense:
                for W in self.bases:
                    W.grad = None
                    W.requires_grad_(False)
        grads = [g for g in (p.grad for p in self.lora_params) if g is not None]
        gn = torch.norm(torch.stack([g.detach().float().norm() for g in grads])).item()
        mg = self.max_grad_norm
        if mg and mg > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), mg)
        unclip = max(1.0, gn / mg) if mg and mg > 0 else 1.0
        x = [(A.grad.detach().float() * unclip, B.grad.detach().float() * unclip) for A, B in self.pairs]
        self.optimizer.step()
        with torch.no_grad():
            steps = [(A.float() - A0.float(), B.float() - B0.float()) for (A, B), (A0, B0) in zip(self.pairs, pre)]
        self.optimizer.zero_grad(set_to_none=True)
        return x, steps, pre, gn, G

    def inject(self, xs, buffer=None):
        """Optimizer step from the reloaded state (momentum buffer replaced by `buffer` if given) with factor
        gradients xs (unclipped, device); factor steps."""
        self.reload()
        if buffer is not None:
            self.set_buffer(buffer)
        pre = [(A.detach().clone(), B.detach().clone()) for A, B in self.pairs]
        self.optimizer.zero_grad(set_to_none=True)
        tot = math.sqrt(sum(a.double().square().sum().item() + b.double().square().sum().item() for a, b in xs))
        mg = self.max_grad_norm
        sc = min(1.0, mg / (tot + 1e-6)) if mg and mg > 0 else 1.0     # clip_grad_norm_'s factor
        for (A, B), (a, b) in zip(self.pairs, xs):
            A.grad = (a * sc).to(A.dtype); B.grad = (b * sc).to(B.dtype)
        self.optimizer.step()
        with torch.no_grad():
            st = [(A.float() - A0.float(), B.float() - B0.float()) for (A, B), (A0, B0) in zip(self.pairs, pre)]
        self.optimizer.zero_grad(set_to_none=True)
        return st


def accumulate(ctx, *, out_dir, groups, group_size, seed_base=1000, split=1, log):
    """split > 1: each listed group g is taken as `split` sub-groups of group_size/split draws, ids g*split+j, each
    with its own seed and file (so a single-group arm still gets a delete-one-group jackknife)."""
    os.makedirs(out_dir, exist_ok=True)
    P = len(ctx.pairs)
    if group_size % split:
        raise ValueError(f"group_size {group_size} not divisible by split {split}")
    groups = [g * split + j for g in groups for j in range(split)]
    group_size //= split
    for g in groups:
        path = os.path.join(out_dir, f"group{g}.pt")
        if os.path.exists(path):
            log({"event": "ema_group_exists", "group": g})
            continue
        ctx.reseed(seed_base + g)
        ctx.reload()
        w = ctx.factor_weights()
        S = {}
        sc = {k: [0.0] * P for k in ("sx2", "sxd", "su2", "sg2", "sx2Z", "sx2Zi")}
        Zs, Zis, gns = [], [], []
        checks = None
        for d in range(group_size):
            x, steps, pre, gn, G = ctx.draw(dense=True)
            gns.append(gn)
            with torch.no_grad():
                Ji = [s * (B0.float() @ a + b @ A0.float()) for (a, b), (A0, B0), s in zip(x, pre, ctx.scales)]
                Zi = [j.norm().item() for j in Ji]
                Z = math.sqrt(sum(z * z for z in Zi))
                Zs.append(Z); Zis.append(Zi)
                if d == 0:
                    # x_A = s B^T G and <G, J(g)> = ||x||^2 (normalised-SGD identity, Appendix C)
                    num = den = idn = idd = 0.0
                    for (a, b), (A0, B0), s, Gi, j in zip(x, pre, ctx.scales, G, Ji):
                        Gd = Gi.to(a.device)
                        num += (a - s * (B0.float().T @ Gd)).square().sum().item() + (b - s * (Gd @ A0.float().T)).square().sum().item()
                        den += a.square().sum().item() + b.square().sum().item()
                        idn += (Gd.double() * j.double()).sum().item()
                        del Gd
                    idd = den
                    checks = {"x_vs_sBtG_rel": math.sqrt(num / den), "identity_GJ_over_x2": idn / idd}
                    log({"event": "ema_group_checks", "group": g, **checks})
                del Ji
                if not S:
                    S = {"Sx": [(a.clone(), b.clone()) for a, b in x],
                         "Sd": [(a.clone(), b.clone()) for a, b in steps],
                         "SG": [(_gram(a.double(), 0), _gram(b.double(), 1)) for a, b in x],
                         "SGd": [Gi.clone() for Gi in G],
                         "SxZ": [(a / Z, b / Z) for a, b in x],
                         "SxZi": [(a / z, b / z) for (a, b), z in zip(x, Zi)]}
                else:
                    for i in range(P):
                        a, b = x[i]
                        S["Sx"][i][0].add_(a); S["Sx"][i][1].add_(b)
                        S["Sd"][i][0].add_(steps[i][0]); S["Sd"][i][1].add_(steps[i][1])
                        S["SG"][i][0].add_(_gram(a.double(), 0)); S["SG"][i][1].add_(_gram(b.double(), 1))
                        S["SGd"][i].add_(G[i])
                        S["SxZ"][i][0].add_(a, alpha=1 / Z); S["SxZ"][i][1].add_(b, alpha=1 / Z)
                        S["SxZi"][i][0].add_(a, alpha=1 / Zi[i]); S["SxZi"][i][1].add_(b, alpha=1 / Zi[i])
                for i, ((a, b), (da, db), (A0, B0)) in enumerate(zip(x, steps, pre)):
                    x2 = a.double().square().sum().item() + b.double().square().sum().item()
                    sc["sx2"][i] += x2
                    sc["sxd"][i] += (a.double() * da).sum().item() + (b.double() * db).sum().item()
                    sc["su2"][i] += (B0.float() @ da + db @ A0.float()).double().square().sum().item()
                    sc["sg2"][i] += G[i].double().square().sum().item()
                    sc["sx2Z"][i] += x2 / Z
                    sc["sx2Zi"][i] += x2 / Zi[i]
            del x, steps, pre, G
            if d % 32 == 0:
                log({"event": "ema_group_draw", "group": g, "draw": d, "grad_l2": gn, "Z": Z})
        blob = {"n": group_size, "group": g, "seed": seed_base + g, "names": ctx.names, "w": w, "scales": ctx.scales,
                "Z": Zs, "Zi": Zis, "grad_l2": gns, "checks": checks, **sc}
        for k, v in S.items():
            blob[k] = [tuple(t.cpu() for t in e) if isinstance(e, tuple) else e.cpu() for e in v]
        tmp = path + ".tmp"
        torch.save(blob, tmp)
        os.replace(tmp, path)
        del S, blob
        torch.cuda.empty_cache()
        log({"event": "ema_group_saved", "group": g, "path": path})


def load_groups(out_dir):
    files = sorted(glob.glob(os.path.join(out_dir, "group*.pt")), key=lambda f: int(f.split("group")[-1][:-3]))
    return [torch.load(f, weights_only=False) for f in files]


def _wquant(vals, wts, qs):
    order = sorted(range(len(vals)), key=lambda j: vals[j])
    tot = sum(wts)
    out, acc, j = [], 0.0, 0
    for q in qs:
        while j < len(order) - 1 and acc + wts[order[j]] < q * tot:
            acc += wts[order[j]]; j += 1
        out.append(vals[order[j]])
    return out


def _t1_and_cross(gs, horizon):
    """T1, SNR_f, m, N, S, dense-gradient uptake and Appendix C quantities from a list of group blobs (merged)."""
    n = sum(b["n"] for b in gs)
    P = len(gs[0]["Sx"])
    per = []
    trC = xbar2 = mean_dot = 0.0
    dotZ = dotZi = 0.0
    for i in range(P):
        rec = {"name": gs[0]["names"][i], "w": gs[0]["w"][i]}
        xb2_i = 0.0
        for side, tag in ((0, "A"), (1, "B")):
            Sx = sum(b["Sx"][i][side].double() for b in gs)
            M = Sx / n
            Sd = sum(b["Sd"][i][side].double() for b in gs)
            SG = sum(b["SG"][i][side] for b in gs)
            GM = _gram(M, side)
            Gn = (SG - n * GM) / (n - 1)
            Gm = GM - Gn / n
            em = torch.linalg.eigvalsh(Gm).flip(0); en = torch.linalg.eigvalsh(Gn).flip(0)
            r = Gm.shape[0]
            trm, trn = Gm.trace().item(), Gn.trace().item()
            rec[tag] = {"r": r, "eig_mean": em.tolist(), "eig_noise": en.tolist(), "tr_mean": trm,
                        "lmax_mean": em[0].item(), "tr_noise": trn, "lmax_noise": en[0].item(),
                        "stable_rank_mean": trm / em[0].item() if em[0].item() > 0 else float("nan"),
                        "stable_rank_noise": trn / en[0].item(), "spike_over_noise": em[0].item() / (trn / r)}
            xb2_i += M.square().sum().item()
            mean_dot += (M * (Sd / n)).sum().item()
            if "SxZ" in gs[0]:
                dotZ += (M * sum(b["SxZ"][i][side].double() for b in gs) / n).sum().item()
                dotZi += (M * sum(b["SxZi"][i][side].double() for b in gs) / n).sum().item()
        sx2 = sum(b["sx2"][i] for b in gs)
        Ez2 = (sx2 - n * xb2_i) / (n - 1)
        rec["xbar2"] = xb2_i - Ez2 / n
        rec["Ezeta2"] = Ez2
        rec["rms_step"] = math.sqrt(sum(b["su2"][i] for b in gs) / n)
        if "SGd" in gs[0]:
            Gm_ = sum(b["SGd"][i].double() for b in gs) / n
            gm2 = Gm_.square().sum().item()
            Exi2 = (sum(b["sg2"][i] for b in gs) - n * gm2) / (n - 1)
            rec["gbar2"] = gm2 - Exi2 / n
            rec["Exi2"] = Exi2
            rec["uptake_mean"] = rec["xbar2"] / (rec["w"] * rec["gbar2"]) if rec["gbar2"] > 0 else float("nan")
            rec["uptake_noise"] = Ez2 / (rec["w"] * Exi2)
        per.append(rec)
        trC += Ez2
        xbar2 += xb2_i
    sxd = sum(sum(b["sxd"]) for b in gs)
    cross_cov = n / (n - 1) * (sxd / n - mean_dot)
    cross_mean = mean_dot - cross_cov / n
    S = statistics.median(p["rms_step"] for p in per)
    m, N = -cross_mean / S, -cross_cov / S
    xbar2_unb = xbar2 - trC / n
    snr = xbar2_unb / trC
    s = {"n_draws": n, "n_groups": len(gs), "S": S, "trC": trC, "xbar2_unbiased": xbar2_unb, "snr_f": snr,
         "m": m, "N": N, "m_over_N": m / N, "STm": S * horizon * m, "cross_cov": cross_cov, "cross_mean": cross_mean}
    for t in ("A", "B"):
        s[f"stable_rank_mean_{t}_summed"] = sum(p[t]["tr_mean"] for p in per) / sum(p[t]["lmax_mean"] for p in per)
        s[f"stable_rank_mean_{t}_median"] = statistics.median(p[t]["stable_rank_mean"] for p in per)
        s[f"stable_rank_noise_{t}_median"] = statistics.median(p[t]["stable_rank_noise"] for p in per)
        s[f"spike_over_noise_{t}_summed"] = (sum(p[t]["lmax_mean"] for p in per)
                                             / sum(p[t]["tr_noise"] / p[t]["r"] for p in per))
        s[f"spike_over_noise_{t}_median"] = statistics.median(p[t]["spike_over_noise"] for p in per)
    if "SGd" in gs[0]:
        num = sum(p["w"] * p["gbar2"] for p in per); den = sum(p["w"] * p["Exi2"] for p in per)
        s["snr_f_formula"] = num / den
        s["snr_f_over_formula"] = snr / s["snr_f_formula"]
        s["snr_weight"] = sum(p["gbar2"] for p in per) / sum(p["Exi2"] for p in per)   # ||gbar||^2 / E||xi||^2
        wts = [p["w"] * p["Exi2"] for p in per]
        for k in ("uptake_mean", "uptake_noise"):
            v = [p[k] for p in per]
            ok = [j for j in range(P) if math.isfinite(v[j])]
            q = _wquant([v[j] for j in ok], [wts[j] for j in ok], (0.1, 0.25, 0.5, 0.75, 0.9))
            s[f"{k}_wmedian"] = q[2]
            s[f"{k}_wq25"], s[f"{k}_wq75"], s[f"{k}_wq10"], s[f"{k}_wq90"] = q[1], q[3], q[0], q[4]
    if "SxZ" in gs[0]:
        Z = [z for b in gs for z in b["Z"]]
        Zi = [zz for b in gs for zz in b["Zi"]]
        for tag, dot, key in (("global", dotZ, "sx2Z"), ("per_matrix", dotZi, "sx2Zi")):
            tot = sum(sum(b[key]) for b in gs) / n
            NC = n / (n - 1) * (tot - dot)
            mC = dot - NC / n
            s[f"omega_C_{tag}"] = (mC / NC) / snr
            s[f"m_over_N_C_{tag}"] = mC / NC
        mz = sum(Z) / len(Z)
        s["Z_cv_global"] = statistics.stdev(Z) / mz
        s["Z_cv_per_matrix_median"] = statistics.median(
            statistics.stdev([zz[i] for zz in Zi]) / (sum(zz[i] for zz in Zi) / len(Zi)) for i in range(P))
        ch = [b["checks"] for b in gs if b.get("checks")]
        s["check_x_vs_sBtG_rel_max"] = max(c["x_vs_sBtG_rel"] for c in ch)
        s["check_identity_GJ_over_x2"] = [c["identity_GJ_over_x2"] for c in ch]
    return s, per


def _jk_se(full, loo):
    G = len(loo)
    lm = sum(loo) / G
    return math.sqrt((G - 1) / G * sum((x - lm) ** 2 for x in loo))


def analyse(out_dir, horizon):
    gs = load_groups(out_dir)
    s, per = _t1_and_cross(gs, horizon)
    se = {}
    if len(gs) >= 2:
        keys = [k for k, v in s.items() if isinstance(v, float)]
        loos = [_t1_and_cross([b for j, b in enumerate(gs) if j != k], horizon)[0] for k in range(len(gs))]
        se = {f"{k}_se": _jk_se(s[k], [l[k] for l in loos]) for k in keys}
    return s, se, per, gs


def t2(ctx, *, out_dir, n_t2, rel_eps=1e-2, t2_seed=999, horizon=2000, log):
    s, se, per, gs = analyse(out_dir, horizon)
    S = s["S"]
    G = len(gs)
    sizes = {b["n"] for b in gs}
    if len(sizes) != 1:
        raise ValueError(f"groups must have equal size, got {sizes}")
    P = len(ctx.pairs)
    dev = ctx.device
    means = [[(b["Sx"][i][0] / b["n"], b["Sx"][i][1] / b["n"]) for i in range(P)] for b in gs]
    del gs

    def hdot(u, v):
        return sum((a.double() * c.double()).sum().item() + (b.double() * e.double()).sum().item()
                   for (a, b), (c, e) in zip(u, v))
    Q = [[hdot(means[g], means[h]) for h in range(G)] for g in range(G)]
    ctx.reseed(t2_seed)
    rows = []
    eps0 = None
    for d in range(n_t2):
        xd, step_d, _, _, _ = ctx.draw()
        xa, _, _, _, _ = ctx.draw()
        xb, _, _, _, _ = ctx.draw()
        if d == 0:
            st = ctx.inject(xd)
            eps0 = math.sqrt(sum((a - c).square().sum().item() + (b - e).square().sum().item()
                                 for (a, b), (c, e) in zip(st, step_d))
                             / sum(c.square().sum().item() + e.square().sum().item() for c, e in step_d))
            log({"event": "ema_t2_eps0_check", "rel_diff": eps0})
            del st
        del step_d
        xn = math.sqrt(hdot(xd, xd))
        Mrow = [[0.0] * G for _ in range(G)]
        lin = None
        full_hh = None
        for h in range(G):
            vh = [(a.to(dev), b.to(dev)) for a, b in means[h]]
            nh = math.sqrt(Q[h][h])
            reps = [1.0, 0.5] if (d == 0 and h == 0) else [1.0]
            for sc in reps:
                eps = sc * rel_eps * xn / nh
                sp = ctx.inject([(a + eps * c, b + eps * e) for (a, b), (c, e) in zip(xd, vh)])
                sm = ctx.inject([(a - eps * c, b - eps * e) for (a, b), (c, e) in zip(xd, vh)])
                Jv = [((p1 - m1).cpu() / (-2 * eps * S), (p2 - m2).cpu() / (-2 * eps * S))
                      for (p1, p2), (m1, m2) in zip(sp, sm)]
                del sp, sm
                col = [hdot(means[g], Jv) for g in range(G)]
                if sc == 1.0:
                    for g in range(G):
                        Mrow[g][h] = col[g]
                    full_hh = col[h]
                else:
                    lin = col[h] / full_hh
                del Jv
            del vh
        z = [((a - c) / math.sqrt(2), (b - e) / math.sqrt(2)) for (a, b), (c, e) in zip(xa, xb)]
        z2 = hdot(z, z)
        eps = rel_eps * xn / math.sqrt(z2)
        sp = ctx.inject([(a + eps * c, b + eps * e) for (a, b), (c, e) in zip(xd, z)])
        sm = ctx.inject([(a - eps * c, b - eps * e) for (a, b), (c, e) in zip(xd, z)])
        zKz = hdot(z, [(p1 - m1, p2 - m2) for (p1, p2), (m1, m2) in zip(sp, sm)]) / (-2 * eps * S)
        del sp, sm, z, xa, xb, xd
        torch.cuda.empty_cache()
        row = {"draw": d, "M": Mrow, "zKz": zKz, "z_norm2": z2, "gamma_zeta": zKz / z2, "x_norm2": xn ** 2}
        if lin is not None:
            row["linearity_half_over_full"] = lin
        rows.append(row)
        log({"event": "ema_t2_draw", "draw": d, "gamma_zeta": zKz / z2,
             "gamma_xbar": sum(map(sum, Mrow)) / sum(map(sum, Q))})

    def omegas(drows, groups):
        off = [(g, h) for g in groups for h in groups if g != h]
        qa = sum(Q[g][h] for g in groups for h in groups)
        qo = sum(Q[g][h] for g, h in off) / len(off)
        gx = [sum(r_["M"][g][h] for g in groups for h in groups) / qa for r_ in drows]
        gc = [sum(r_["M"][g][h] for g, h in off) / len(off) / qo for r_ in drows]
        gz = [r_["gamma_zeta"] for r_ in drows]
        mz = sum(gz) / len(gz)
        return sum(gx) / len(gx) / mz, sum(gc) / len(gc) / mz, sum(gx) / len(gx), sum(gc) / len(gc), mz
    allg = list(range(G))
    om, oc, gx, gc, gz = omegas(rows, allg)
    n2 = len(rows)
    dj = [omegas([r_ for j, r_ in enumerate(rows) if j != k], allg) for k in range(n2)]
    se_d = (_jk_se(om, [x[0] for x in dj]), _jk_se(oc, [x[1] for x in dj]))
    if G >= 3:      # delete-one-group needs >= 2 remaining groups for an off-diagonal pair
        gj = [omegas(rows, [g for g in allg if g != k]) for k in range(G)]
        se_g = (_jk_se(om, [x[0] for x in gj]), _jk_se(oc, [x[1] for x in gj]))
    else:
        se_g = (float("nan"), float("nan"))
    stein_N = sum(r_["zKz"] for r_ in rows) / n2
    t2s = {"n_t2": n2, "omega": om, "omega_corrected": oc, "gamma_xbar": gx, "gamma_xbar_corrected": gc,
           "gamma_zeta": gz,
           "omega_se_draws": se_d[0], "omega_se_groups": se_g[0], "omega_se": math.hypot(se_d[0], se_g[0]),
           "omega_corrected_se_draws": se_d[1], "omega_corrected_se_groups": se_g[1],
           "omega_corrected_se": math.hypot(se_d[1], se_g[1]),
           "stein_N": stein_N, "stein_N_over_N": stein_N / s["N"], "eps0_rel_diff": eps0,
           "linearity_half_over_full": rows[0].get("linearity_half_over_full")}
    summary = {**s, **se, **t2s, "horizon_T": horizon, "lr": ctx.scheduler.get_last_lr()[0],
               "ema_adapter": ctx.ema_adapter}
    log({"event": "ema_t2_summary", **{k: v for k, v in summary.items() if not isinstance(v, list)}})
    return {"summary": summary, "Q": Q, "t2_draws": rows, "per_matrix": per}


def analyse_only(ctx, *, out_dir, horizon, log):
    s, se, per, _ = analyse(out_dir, horizon)
    summary = {**s, **se, "horizon_T": horizon, "lr": ctx.scheduler.get_last_lr()[0], "ema_adapter": ctx.ema_adapter}
    log({"event": "ema_analyse_summary", **{k: v for k, v in summary.items() if not isinstance(v, list)}})
    return {"summary": summary, "per_matrix": per}


def kernel_check(ctx, *, train_model, seed, log):
    """The probe's draw (with and without dense base-weight grads) against training_kernel.run_one_train_step on the
    same minibatches: relative differences of the factor gradients and of the factor steps."""
    from .training_kernel import run_one_train_step

    def rel(u, v):
        return math.sqrt(sum((a - c).square().sum().item() + (b - e).square().sum().item() for (a, b), (c, e) in zip(u, v))
                         / sum(c.square().sum().item() + e.square().sum().item() for c, e in v))
    ctx.reseed(seed)
    x1, s1, _, _, _ = ctx.draw(dense=True)
    ctx.reseed(seed)
    x2, s2, _, _, _ = ctx.draw(dense=False)
    ctx.reseed(seed)
    ctx.reload()
    pre = [(A.detach().clone(), B.detach().clone()) for A, B in ctx.pairs]
    grads = []

    def grab():
        grads.extend((A.grad.detach().float().clone(), B.grad.detach().float().clone()) for A, B in ctx.pairs)
    _, _, ctx.train_iter, ns = run_one_train_step(train_model, ctx.optimizer, ctx.train_iter, ctx.train_loader,
                                                  grad_accum_steps=ctx.grad_accum, max_grad_norm=ctx.max_grad_norm,
                                                  device=ctx.device, pre_step_callback=grab)
    with torch.no_grad():
        s3 = [(A.float() - A0.float(), B.float() - B0.float()) for (A, B), (A0, B0) in zip(ctx.pairs, pre)]
    ctx.reseed(seed)
    x4, s4, _, _, _ = ctx.draw(dense=False)
    rec = {"event": "ema_kernel_check", "x_dense_vs_kernel": rel(x1, grads), "step_dense_vs_kernel": rel(s1, s3),
           "x_plain_vs_kernel": rel(x2, grads), "step_plain_vs_kernel": rel(s2, s3),
           "x_plain_vs_plain_repeat": rel(x2, x4), "step_plain_vs_plain_repeat": rel(s2, s4),
           "grad_l2_kernel": ns.get("grad_l2")}
    log(rec)
    print("KERNEL_CHECK", rec, flush=True)


def synbuf(ctx, *, out_dir, n_draws, n_t2, beta1, seed=3000, horizon=2000, n_se_groups=8, rel_eps=1e-2, log):
    """Step response with a synthetic momentum buffer (the mean-path m).

    PoLoRA with --cw_nesterov steps on z = beta1^2 h + c x, c = (1 - beta1)(1 + beta1) (optim.py _cw_apply_grouped:
    mA = b1 m_A + (1-b1) gA, then mhatA = b1 mA + (1-b1) gA). Along the trajectory h has mean xbar and noise covariance
    a^2 C, a^2 = (1 - beta1)/(1 + beta1). For draw d: x_e from an independent fresh draw, half = d mod 2 of the saved
    groups gives xbar_half, the buffer is h_d = xbar_half + a (x_e - xbar_half), every other state as checkpointed,
    and the step is taken on a fresh gradient x_d. Estimators (u = -step/S, S from these steps):
      N        = -n/(n-1) (mean <x_d, step_d> - <mean x, mean step>) / S
      m_own    = -(<mean x, mean step> - (N-part)/n) / S        (update_noise.py cross_mean on the draws' own x)
      m_split  = -mean_d <xbar_other(d), step_d> / S            (xbar of the other half: independent of h_d and x_d)
      omega    = (m/N) / SNR_f   (SNR_f from the saved groups)
      omega_gain = (1/c) gamma(xbar) / gamma(zeta') at the synthetic buffers, gamma(xbar) = <xbar_B, J xbar_A> /
                   <xbar_B, xbar_A> (halves independent), zeta' = (x_e(d) - x_e(d-1))/sqrt 2.
    The same draws are also stepped with the checkpointed (frozen) buffer: m_own, m_split, N, omega for that arm.
    SEs: delete-one-group jackknife over n_se_groups groups of draws (d mod n_se_groups); omega_gain over T2 draws."""
    s0, se0, _, gs = analyse(out_dir, horizon)
    G = len(gs)
    if G < 2 or G % 2:
        raise ValueError(f"synbuf needs an even number >= 2 of saved groups, got {G}")
    P = len(ctx.pairs)
    dev = ctx.device
    halves = [list(range(G // 2)), list(range(G // 2, G))]

    def hmean(idx):
        n = sum(gs[g]["n"] for g in idx)
        return [(sum(gs[g]["Sx"][i][0] for g in idx) / n, sum(gs[g]["Sx"][i][1] for g in idx) / n) for i in range(P)]
    xh = [hmean(h) for h in halves]                     # host
    xall = hmean(list(range(G)))
    del gs
    snr, trC = s0["snr_f"], s0["trC"]
    a2 = (1 - beta1) / (1 + beta1)
    a, c = math.sqrt(a2), (1 - beta1) * (1 + beta1)

    def ddot(u, v):
        return sum((p.double() * q.double()).sum().item() + (r_.double() * t.double()).sum().item()
                   for (p, r_), (q, t) in zip(u, v))

    def todev(u):
        return [(p.to(dev), q.to(dev)) for p, q in u]

    def rel(u, v):
        return math.sqrt(sum((p - q).square().sum().item() + (r_ - t).square().sum().item()
                             for (p, r_), (q, t) in zip(u, v)) / ddot(v, v))
    xh_d = [todev(xh[0]), todev(xh[1])]
    xall_d = todev(xall)
    ctx.reseed(seed)
    ctx.reload()
    h_ckpt = ctx.get_buffer()
    hdev = [(p - q, r_ - t) for (p, r_), (q, t) in zip(h_ckpt, xall_d)]
    ckpt_buffer = {"dev2_over_a2trC": ddot(hdev, hdev) / (a2 * trC),
                   "mean_proj": ddot(h_ckpt, xall_d) / ddot(xall_d, xall_d)}
    del hdev
    # per SE-group sums on the host: x, synthetic step, frozen step
    K = n_se_groups
    sums = {k: [None] * K for k in ("x", "st", "fz")}
    cnt = [0] * K
    rec = []          # per draw scalars
    checks = {}
    xe_prev = None
    t2rows = []
    hsum = None
    hdev2 = 0.0
    for d in range(n_draws):
        xe = ctx.draw()[0]
        half = d % 2
        hb = xh_d[half]
        h = [(m0 + a * (e0 - m0), m1 + a * (e1 - m1)) for (m0, m1), (e0, e1) in zip(hb, xe)]
        x, st, pre, gn, _ = ctx.draw(buffer=h)
        fz = ctx.inject(x)
        if d == 0:
            # checkpointed buffer re-set reproduces the plain step; z-invariance verifies beta1^2 and c
            checks["ckpt_buffer_reset_rel"] = rel(ctx.inject(x, buffer=h_ckpt), fz)
            delta = [(0.3 * (e0 - m0), 0.3 * (e1 - m1)) for (m0, m1), (e0, e1) in zip(xall_d, xe)]
            hz = [(p + q, r_ + t) for (p, r_), (q, t) in zip(h, delta)]
            xz = [(p - beta1 ** 2 / c * q, r_ - beta1 ** 2 / c * t) for (p, r_), (q, t) in zip(x, delta)]
            checks["z_invariance_rel"] = rel(ctx.inject(xz, buffer=hz), st)
            checks["synthetic_vs_frozen_step_rel"] = rel(st, fz)
            log({"event": "synbuf_checks", **checks})
        with torch.no_grad():
            hh = [(p - q, r_ - t) for (p, r_), (q, t) in zip(h, xall_d)]
            hdev2 += ddot(hh, hh)
            hsum = [(p.clone(), q.clone()) for p, q in h] if hsum is None else [(p + hp, q + hq) for (p, q), (hp, hq) in zip(hsum, h)]
            del hh
        g = d % K
        u2s = [(B0.float() @ dA + dB @ A0.float()).square().sum().item() for (dA, dB), (A0, B0) in zip(st, pre)]
        u2f = [(B0.float() @ dA + dB @ A0.float()).square().sum().item() for (dA, dB), (A0, B0) in zip(fz, pre)]
        other = xh_d[1 - half]
        rec.append({"g": g, "xs": ddot(x, st), "xf": ddot(x, fz), "os": ddot(other, st), "of": ddot(other, fz),
                    "u2s": u2s, "u2f": u2f, "grad_l2": gn})
        for k, v in (("x", x), ("st", st), ("fz", fz)):
            vc = [(p.double().cpu(), q.double().cpu()) for p, q in v]
            sums[k][g] = vc if sums[k][g] is None else [(p + p2, q + q2) for (p, q), (p2, q2) in zip(sums[k][g], vc)]
        cnt[g] += 1
        # T2 at the synthetic buffer: gamma(xbar) from the halves, gamma(zeta') from consecutive x_e
        if xe_prev is not None and len(t2rows) < n_t2:
            xn = math.sqrt(ddot(x, x))
            row = {"draw": d}
            z = [((p - q) / math.sqrt(2), (r_ - t) / math.sqrt(2)) for (p, r_), (q, t) in zip(xe, xe_prev)]
            for tag, v, proj in (("xbar", xh_d[0], xh_d[1]), ("zeta", z, z)):
                eps = rel_eps * xn / math.sqrt(ddot(v, v))
                sp = ctx.inject([(p + eps * q, r_ + eps * t) for (p, r_), (q, t) in zip(x, v)], buffer=h)
                sm = ctx.inject([(p - eps * q, r_ - eps * t) for (p, r_), (q, t) in zip(x, v)], buffer=h)
                diff = [(p1 - m1, p2 - m2) for (p1, p2), (m1, m2) in zip(sp, sm)]
                row[f"{tag}_num"] = ddot(proj, diff) / (-2 * eps)        # <proj, J v>, before /S
                row[f"{tag}_den"] = ddot(proj, v)
                del sp, sm, diff
            t2rows.append(row)
            del z
        xe_prev = xe
        del x, st, fz, pre, h
        torch.cuda.empty_cache()
        if d % 16 == 0:
            log({"event": "synbuf_draw", "draw": d, "grad_l2": gn})

    def est(groups):
        idx = [r_ for r_ in rec if r_["g"] in groups]
        n = len(idx)
        out = {}
        for arm, sk, xs_, os_, u2 in (("syn", "st", "xs", "os", "u2s"), ("frozen", "fz", "xf", "of", "u2f")):
            Sx = [(sum(sums["x"][g][i][0] for g in groups), sum(sums["x"][g][i][1] for g in groups)) for i in range(P)]
            Sd = [(sum(sums[sk][g][i][0] for g in groups), sum(sums[sk][g][i][1] for g in groups)) for i in range(P)]
            md = sum((p * q).sum().item() + (r_ * t).sum().item() for (p, r_), (q, t) in zip(Sx, Sd)) / (n * n)
            cov = n / (n - 1) * (sum(r_[xs_] for r_ in idx) / n - md)
            S = statistics.median(math.sqrt(sum(r_[u2][i] for r_ in idx) / n) for i in range(P))
            N = -cov / S
            m_own = -(md - cov / n) / S
            m_split = -sum(r_[os_] for r_ in idx) / n / S
            out[arm] = {"S": S, "N": N, "m_own": m_own, "m_split": m_split, "m_own_over_N": m_own / N,
                        "m_split_over_N": m_split / N, "omega_own": m_own / N / snr, "omega_split": m_split / N / snr,
                        "STm_split": S * horizon * m_split, "STm_own": S * horizon * m_own}
        return out
    full = est(list(range(K)))
    loos = [est([g for g in range(K) if g != k]) for k in range(K)]
    res = {}
    for arm in ("syn", "frozen"):
        for k, v in full[arm].items():
            res[f"{arm}_{k}"] = v
            res[f"{arm}_{k}_se"] = _jk_se(v, [l[arm][k] for l in loos])
    # omega_gain over T2 draws (S cancels in the ratio)
    def og(rows):
        gx = sum(r_["xbar_num"] for r_ in rows) / sum(r_["xbar_den"] for r_ in rows)
        gz = sum(r_["zeta_num"] for r_ in rows) / sum(r_["zeta_den"] for r_ in rows)
        return gx / gz / c
    if len(t2rows) >= 2:
        res["omega_gain"] = og(t2rows)
        res["omega_gain_se_draws"] = _jk_se(res["omega_gain"], [og([r_ for j, r_ in enumerate(t2rows) if j != k])
                                                                for k in range(len(t2rows))])
    n = len(rec)
    hmean_ = [(p / n, q / n) for p, q in hsum]
    mh = [(p - q, r_ - t) for (p, r_), (q, t) in zip(hmean_, xall_d)]
    res.update({
        "n_draws": n, "n_t2": len(t2rows), "beta1": beta1, "c": c, "a2": a2, "snr_f": snr, "snr_f_se": se0.get("snr_f_se"),
        "trC": trC, "groups_n_draws": s0["n_draws"],
        # synthetic buffers: noise E||h - xbar||^2 / (a^2 trC) (expected 1 + 2/G-ish from xbar_half's own error),
        # and the offset of their mean from xbar relative to ||xbar||^2 (expected ~ a^2 trC / (n ||xbar||^2))
        "synbuf_noise_over_a2trC": hdev2 / n / (a2 * trC),
        # exact expectation of the line above: h - xbar_all = (xbar_h - xbar_o)/2 + a (x_e - xbar_h), n_h per half
        "synbuf_noise_expected": (lambda nh: 1 + 1 / nh + (1 / (2 * nh) - a / nh) / a2)(s0["n_draws"] / 2),
        "synbuf_mean_offset2_over_xbar2": ddot(mh, mh) / ddot(xall_d, xall_d),
        "checkpointed_buffer": ckpt_buffer, **checks,
        "horizon_T": horizon, "lr": ctx.scheduler.get_last_lr()[0], "ema_adapter": ctx.ema_adapter})
    log({"event": "synbuf_summary", **{k: v for k, v in res.items() if not isinstance(v, (list, dict))}})
    return {"summary": res, "t2_draws": t2rows,
            "per_draw": [{k: v for k, v in r_.items() if k not in ("u2s", "u2f")} for r_ in rec]}
