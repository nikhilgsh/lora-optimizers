"""Closure test: a uniform, deployable, weight-structured d-side metric for the 8192-wide MLP sides vs the recipe's
diag + rank-256 Nystrom, under one fair scoring rule.

Symbols (layer L, step 1125 of mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128 task_1):
  φ = SiLU(gate_proj(x)) (8192), δ = ∂L/∂(down_proj output) (2048), W_d / W_u = effective W_down (2048 x 8192) /
  W_up (8192 x 2048) incl. LoRA, w_B = ‖W_dᵀδ‖² (up_B weight), w_A = ‖δ‖² (down_A weight).
  μ_w = E[w φ]/E[w], s_w = E[w φ²]/E[w] (8192 each), r_w = (s_w − μ_w²)₊ (the diag completion of R_mu(Φ_w, μ_w)).
  S_out = stored down_B Nystrom metric (2048, diag + rank 256), S_in = stored up_A Nystrom metric (2048).
  up_B:   K = W_dᵀ S_out W_d;   down_A: K = W_u S_in W_uᵀ.   (S reused from the optimizer state: zero extra memory.)
  base  X = Diag(μ) K Diag(μ) + Diag(r ⊙ diag K) = K ⊙ (μμᵀ + Diag r)     [dw_mu_reuse of results/mlp_dweight]
  wq    X with its diagonal replaced by the stored Nystrom diagonal D: corr_cal(X, D)  (deployable D-calibration)
  u_*   * + rank-256 correction (Nystrom's slot), fit on T̃_fit = damp(T_fit, 1e-4) in *-whitened coordinates
        (mlp_wide_structure.whiten_curve / base_plus_rank).
  orc_k diag + rank-k oracle of T̃_fit (KL-mass order in diag-whitened coordinates; damping_rescore q2own --orcs).
  nys   the checkpoint's applied Nystrom metric used_dense(D, applied_form(U, K)).
SCORE (primary, convention-free): J(M; T) = log det M + m log(tr(M⁻¹T)/m) (global scale optimised), T UNDAMPED
  held-out truth. Every arm takes the option minimising J on T_fit among as_is, D = corr_cal(M, diag T_fit),
  R_δ = M/λ_max(M) + δI for δ ∈ DELTAS; ΔJ = J(arm) − J(nys picked) on T_ho (nats; ½ΔJ = KL difference).
  fl = the λ_max-anchored floor δ = 1e-4: R_1e-4 for every arm; for nys M0 + 1e-4 λ_max(M0), M0 = stored metric
  with the diagonal's δ removed (pinv_probe relL). Secondary: damped KL(T̃_ho‖c M_pick), δ_score = 1e-4.

Subcommands: gather (GPU, vectors only), upB (GPU, one or more layers), downA (GPU, L3/L11 dside blocks, L15 q2),
table (CPU) -> results/wstruct_closure/summary.txt.
"""
import argparse
import glob
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers

OUT = "results/wstruct_closure"
GD = "/mnt/ceph/users/nghosh/wstruct_closure"
DEPTH = "/mnt/ceph/users/nghosh/mlp_wide_structure/depth_d{}_step1125.pt"
ACC1125 = "/mnt/ceph/users/nghosh/dside_kl_fit/_step1125.pt,/mnt/ceph/users/nghosh/dside_kl_fit/b2__step1125.pt"
Q2 = "/mnt/ceph/users/nghosh/downA_structure/q2_gather_L15_f{}.pt"
DELTAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
FLOOR = 1e-4
DS = 1e-4          # secondary score damping and correction-fit damping
ORCS = (256, 258, 512)
WKEYS = ("1", "B", "A")       # weights: unweighted, w_B, w_A


# ----------------------------------------------------------------------------------------------------------- gather
def cmd_gather(a):
    import torch.nn.functional as F

    from dside_kl_fit import draw_loader, load_frozen
    from metric_vs_truth import _NoStep
    from lora_playground.training_kernel import run_one_train_step

    t0 = time.time()
    dev = torch.device("cuda")
    layers = list(range(16))
    fz = load_frozen(a.ckpt, layers, dev)
    ra, bare, model, opt = fz["ra"], fz["bare"], fz["model"], fz["opt"]
    del fz["ck"]
    mods = dict(bare.named_modules())
    wrap = lambda L, m: next(v for k, v in mods.items() if k.endswith(f"layers.{L}.mlp.{m}"))
    Wd, acc, cur = {}, {}, {}
    for L in layers:
        dn = wrap(L, "down_proj")
        Wd[L] = (dn.base_layer.weight.detach().float() + float(dn.scaling["default"])
                 * (dn.lora_B["default"].weight.detach().float() @ dn.lora_A["default"].weight.detach().float()))
        acc[L] = {f"{s}|{w}": torch.zeros(Wd[L].shape[1], dtype=torch.float64, device=dev) for s in ("m1", "m2")
                  for w in WKEYS}
        acc[L].update({f"sw|{w}": 0.0 for w in WKEYS})
    handles = []
    for L in layers:
        def fg(m, inp, out, L=L):
            cur[L] = F.silu(out.detach().reshape(-1, out.shape[-1]).float())

        def fd(m, inp, out, L=L):
            def bd(gr, L=L):
                d_ = gr.detach().reshape(-1, gr.shape[-1]).float()
                phi = cur.pop(L)
                ws = {"1": torch.ones(phi.shape[0], device=dev), "B": (d_ @ Wd[L]).square().sum(1),
                      "A": d_.square().sum(1)}
                for w, v in ws.items():
                    acc[L][f"m1|{w}"] += (phi * v[:, None]).double().sum(0)
                    acc[L][f"m2|{w}"] += (phi.square() * v[:, None]).double().sum(0)
                    acc[L][f"sw|{w}"] += v.double().sum().item()
            out.register_hook(bd)
        handles += [wrap(L, "gate_proj").register_forward_hook(fg), wrap(L, "down_proj").register_forward_hook(fd)]
    nostep = _NoStep([p for A_, B_ in opt.pairs for p in (A_, B_)])
    dl, start = draw_loader(ra, a.n_draws, a.data_offset)
    it = iter(dl)
    model.train()
    for n in range(a.n_draws):
        _, _, it, _ = run_one_train_step(model, nostep, it, dl, grad_accum_steps=ra.grad_accum_steps,
                                         max_grad_norm=None, device=dev)
        print(json.dumps({"event": "draw", "n": n + 1, "sec": round(time.time() - t0, 1)}), flush=True)
    for h in handles:
        h.remove()
    meta = dict(data_start=start, n_draws=a.n_draws, rows=a.n_draws * ra.batch_size * ra.grad_accum_steps,
                ckpt=a.ckpt)
    pay = dict(meta=meta, acc={f"{L}|{k}": (v.cpu() if torch.is_tensor(v) else v) for L in layers
                               for k, v in acc[L].items()})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(pay, a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps({"event": "done", "out": a.out, "meta": meta, "sec": round(time.time() - t0, 1)}), flush=True)


def gate_stats(L, w, dev):
    """(μ_w, r_w) of layer L pooled over the gather parts."""
    parts = sorted(glob.glob(f"{GD}/gather_p*.pt"))
    assert parts, GD
    P = [torch.load(f, weights_only=False) for f in parts]
    s = sorted((p["meta"]["data_start"], p["meta"]["rows"]) for p in P)
    assert all(s[i][0] + s[i][1] == s[i + 1][0] for i in range(len(s) - 1)), s
    m1 = sum(p["acc"][f"{L}|m1|{w}"] for p in P).to(dev)
    m2 = sum(p["acc"][f"{L}|m2|{w}"] for p in P).to(dev)
    sw = sum(p["acc"][f"{L}|sw|{w}"] for p in P)
    mu, s2 = m1 / sw, m2 / sw
    return mu, (s2 - mu.square()).clamp_min(0), dict(rows=[s[0][0], s[-1][0] + s[-1][1]])


# ----------------------------------------------------------------------------------------------------------- scoring
def J(M, T, m=None):
    """log det M + m log(tr(M⁻¹T)/m); M SPD, T PSD (undamped ok)."""
    m = M.shape[0]
    Lc = torch.linalg.cholesky(0.5 * (M + M.T))
    tr = torch.cholesky_solve(T, Lc).diagonal().sum()
    return (2 * Lc.diagonal().log().sum() + m * torch.log(tr / m)).item()


def safe(f, *x):
    try:
        v = f(*x)
        return v if v == v else float("inf")
    except (torch.linalg.LinAlgError, RuntimeError):
        return float("inf")


def options(M, dTf):
    from mlp_wide_structure import corr_cal
    from structure_kl import damp
    M = 0.5 * (M + M.T)
    o = {"as_is": lambda: M, "D": lambda: corr_cal(M, dTf)}
    for d in DELTAS:
        o[f"R{d:g}"] = (lambda d=d: damp(M, d))
    return o


def score_arm(M, Tf, Th, Th_d, ld_hd, floor_M=None):
    """Pick the option by J on T_fit; return dict(pick, J_fit{opt}, J_ho{opt}, J (picked, held out), J_fl, kl2 (picked,
    damped held-out KL))."""
    from head_tail import kl_best_scale
    jf, jh, picked = {}, {}, None
    for h, f in options(M, Tf.diagonal()).items():
        X = f()
        jf[h] = safe(J, X, Tf)
        jh[h] = safe(J, X, Th)
        if picked is None or jf[h] < jf[picked[0]]:
            picked = (h, X)
        del X
    h, X = picked
    out = dict(pick=h, J_fit=jf, J_ho=jh, J=jh[h], kl2=safe(kl_best_scale, Th_d, X, ld_hd),
               J_asis=jh["as_is"], J_fl=jh[f"R{FLOOR:g}"] if floor_M is None else safe(J, floor_M, Th))
    return out, X


def correct(base, Tfd, k=256):
    """base + rank-k correction fit on the damped fit truth (u_ form)."""
    from mlp_wide_structure import base_plus_rank, whiten_curve
    B = 0.5 * (base + base.T)
    B = B / B.diagonal().max()
    B = B + 1e-10 * torch.eye(B.shape[0], dtype=B.dtype, device=B.device)
    _, lam, V, Lc = whiten_curve(Tfd, B, (k,))
    lam = lam.clamp_min(1e-300)
    return base_plus_rank(lam, V, Lc, k)


def oracles(Tfd, ks):
    dvec = Tfd.diagonal()
    sq, h = dvec.rsqrt(), dvec.sqrt()
    lam, V = torch.linalg.eigh(sq[:, None] * Tfd * sq[None, :])
    lam = lam.clamp_min(1e-12)
    g = lam.log().mean().exp()
    ln = lam / g
    order = torch.argsort(ln - 1 - ln.log(), descending=True)
    eye = torch.eye(Tfd.shape[0], device=Tfd.device, dtype=Tfd.dtype)
    for k in ks:
        idx = order[:k]
        Vk = V[:, idx]
        yield k, g * h[:, None] * (eye + (Vk * (ln[idx] - 1)) @ Vk.T) * h[None, :]


def nys_pair(used, dev):
    """(stored applied metric, its relL floor at FLOOR) from (D, U, K)."""
    from metric_vs_truth import applied_form, used_dense
    D, U, K = (x.to(dev).double() for x in used[:3])
    Up, Kp = applied_form(U, K)
    N = used_dense(D, Up, Kp)
    N0 = used_dense((D - DS_STORED).clamp_min(0), Up, Kp)
    N0 = 0.5 * (N0 + N0.T)
    lmax = torch.linalg.eigvalsh(N0)[-1]
    return 0.5 * (N + N.T), N0 + FLOOR * lmax * torch.eye(N0.shape[0], dtype=N0.dtype, device=dev), D


DS_STORED = 1e-4      # the run's diagonal δ (meta delta of every gather at this checkpoint)


def stored_dense(used, dev):
    from metric_vs_truth import applied_form, used_dense
    D, U, K = (x.to(dev).double() for x in used[:3])
    Up, Kp = applied_form(U, K)
    S = used_dense(D, Up, Kp)
    return 0.5 * (S + S.T)


def run_cell(Tf, Th, nys_used, K, mus, dev, tag):
    """All arms for one (layer, fold). K: the 8192² weight kernel; mus: {name: (μ, r)}."""
    from structure_kl import damp, logdet
    t0 = time.time()
    Tfd, Thd = damp(Tf, DS), damp(Th, DS)
    ld_hd = logdet(Thd)
    res = {}
    N, Nfl, Dn = nys_pair(nys_used, dev)
    res["nys"], _ = score_arm(N, Tf, Th, Thd, ld_hd, floor_M=Nfl)
    del Nfl
    res["nys_u"] = None
    for nm, (mu, r) in mus.items():
        X = mu[:, None] * K * mu[None, :] + torch.diag(r * K.diagonal())
        X = 0.5 * (X + X.T)
        from mlp_wide_structure import corr_cal
        for vn, Xv in ((nm, X), (f"{nm}q", corr_cal(X, Dn))):
            res[vn], Xp = score_arm(Xv, Tf, Th, Thd, ld_hd)
            Mu = correct(Xp, Tfd)
            res[f"u_{vn}"], _ = score_arm(Mu, Tf, Th, Thd, ld_hd)
            del Xp, Mu
            torch.cuda.empty_cache()
        del X
    for k, Mk in oracles(Tfd, ORCS):
        res[f"orc{k}"], _ = score_arm(Mk, Tf, Th, Thd, ld_hd)
        del Mk
    res["Tfit"] = dict(J=safe(J, Tfd, Th))
    print(json.dumps({"cell": tag, "sec": round(time.time() - t0, 1),
                      "dJ": {k: round(v["J"] - res["nys"]["J"], 1) for k, v in res.items() if v},
                      "pick": {k: v.get("pick") for k, v in res.items() if v}}), flush=True)
    return res


def cmd_upB(a):
    from dside_kl_fit import ustat_T  # noqa: F401
    from mlp_wide_structure import _depth_T
    dev = torch.device("cuda")
    bl = [torch.load(DEPTH.format(i), weights_only=False, mmap=True) for i in range(6)]
    assert bl[0]["meta"]["delta"] == DS_STORED
    w0 = next(b for b in bl if b["extra"])["extra"]
    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        Wd = w0[f"{L}|W_down"].to(dev).double()
        S = stored_dense(w0[f"{L}|used_down_proj_B"], dev)
        K = Wd.T @ S @ Wd
        del S, Wd
        mus = {}
        for w in a.weights.split(","):
            mu, r, info = gate_stats(L, w, dev)
            mus[f"w{w}"] = (mu, r)
        Tf = _depth_T(bl[:3], L, dev)[0]
        Th = _depth_T(bl[3:], L, dev)[0]
        res = run_cell(Tf, Th, w0[f"{L}|used_up_proj_B"], K, mus, dev, f"upB L{L}")
        rows.append(dict(side="up_B", layer=L, fold=0, gate_rows=info["rows"], res=res))
        del Tf, Th, K
        torch.cuda.empty_cache()
        _dump(a.out, rows)


def cmd_downA(a):
    from dside_kl_fit import ustat_T
    from mlp_wide_structure import load_acc, truth_block
    dev = torch.device("cuda")
    w0 = torch.load(DEPTH.format(0), weights_only=False, mmap=True)["extra"]
    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        Wu = w0[f"{L}|W_up"].to(dev).double()
        if L == 15:
            gp = [torch.load(Q2.format(f), weights_only=False, mmap=True) for f in "AB"]
            m0 = gp[0]["meta"]
            assert m0["delta"] == DS_STORED
            T = [ustat_T(p["acc"]["H"].to(dev).double(), p["acc"]["S"].to(dev).double(), p["acc"]["M"], m0["accum"],
                         m0["lora_r"]) for p in gp]
            nys_used, Sin_used = gp[0]["extra"]["used_down_A"], gp[0]["extra"]["used_up_A"]
        else:
            pays, meta = load_acc(ACC1125)
            pays.sort(key=lambda p: p["meta"]["data_start"])
            assert meta["delta"] == DS_STORED
            pair = {(LL, m): int(i) for i, (LL, m) in meta["names"].items()}
            i, iu = pair[(L, "down_proj")], pair[(L, "up_proj")]
            T = [truth_block(p, i, "A", dev) for p in pays]
            nys_used, Sin_used = pays[0]["used"][f"{i}|A"], pays[0]["used"][f"{iu}|A"]
        chk = ((stored_dense(Sin_used, dev) - stored_dense(w0[f"{L}|used_up_proj_A"], dev)).norm()
               / stored_dense(w0[f"{L}|used_up_proj_A"], dev).norm()).item()
        S = stored_dense(Sin_used, dev)
        K = Wu @ S @ Wu.T
        del S, Wu
        mus = {}
        for w in a.weights.split(","):
            mu, r, info = gate_stats(L, w, dev)
            mus[f"w{w}"] = (mu, r)
        for f in (0, 1):
            res = run_cell(0.5 * (T[f] + T[f].T), 0.5 * (T[1 - f] + T[1 - f].T), nys_used, K, mus, dev,
                           f"downA L{L} fold{f}")
            rows.append(dict(side="down_A", layer=L, fold=f, gate_rows=info["rows"], Sin_vs_w0_rel=chk, res=res))
            _dump(a.out, rows)
        del T, K
        torch.cuda.empty_cache()


def _dump(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    json.dump(dict(rows=rows), open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)


CAND = ("wB", "wBq", "u_wB", "u_wBq", "wA", "wAq", "u_wA", "u_wAq", "w1", "w1q", "u_w1", "u_w1q")


def cmd_table(a):
    """Per (side, layer), J averaged over folds. ΔJ = J(arm) − J(nys picked) on T_ho (nats; < 0 = arm better);
    ΔJfl = J_fl(arm) − J_fl(nys) (both at the λ_max floor); vs orc_k: J(arm) − J(orc_k picked)."""
    rows = [r for f in sorted(glob.glob(f"{OUT}/upB_*.json") + glob.glob(f"{OUT}/downA_*.json")) for r in json.load(open(f))["rows"]]
    cells = {}
    for r in rows:
        cells.setdefault((r["side"], r["layer"]), []).append(r["res"])
    mean = lambda rs, arm, key: sum(x[arm][key] for x in rs) / len(rs)
    out = [open(__file__).read().split('"""')[1].strip(), ""]
    tabs = {}
    for side in ("up_B", "down_A"):
        Ls = sorted(L for s, L in cells if s == side)
        if not Ls:
            continue
        cands = [c for c in CAND if c in cells[(side, Ls[0])][0]]
        out.append(f"=== {side}: ΔJ vs matched nys (nats, held out, mean over folds; <0 = better than nys)")
        hdr = f"{'L':>3} {'J(nys)':>9} {'nysAsIs':>8} {'nysFl':>7} {'Tfit':>8} " + "".join(f"{c:>8}" for c in cands) \
            + "".join(f"{'orc' + str(k):>8}" for k in ORCS) + "  picks(nys/" + "/".join(cands) + ")"
        out.append(hdr)
        T = {c: {} for c in ("nysAsIs", "nysFl", "Tfit") + tuple(cands) + tuple(f"orc{k}" for k in ORCS)}
        for L in Ls:
            rs = cells[(side, L)]
            jn = mean(rs, "nys", "J")
            T["nysAsIs"][L] = mean(rs, "nys", "J_asis") - jn
            T["nysFl"][L] = mean(rs, "nys", "J_fl") - jn
            T["Tfit"][L] = mean(rs, "Tfit", "J") - jn
            for c in cands + [f"orc{k}" for k in ORCS]:
                T[c][L] = mean(rs, c, "J") - jn
            out.append(f"{L:>3} {jn:9.0f} {T['nysAsIs'][L]:8.1f} {T['nysFl'][L]:7.1f} {T['Tfit'][L]:8.0f} "
                       + "".join(f"{T[c][L]:8.1f}" for c in cands)
                       + "".join(f"{T[f'orc{k}'][L]:8.1f}" for k in ORCS)
                       + "  " + "/".join(rs[0][c]["pick"] for c in ["nys"] + cands))
        out.append(f"{'sum':>3} {'':9} " + f"{sum(T['nysAsIs'].values()):8.1f} {sum(T['nysFl'].values()):7.1f} "
                   f"{sum(T['Tfit'].values()):8.0f} " + "".join(f"{sum(T[c].values()):8.1f}" for c in cands)
                   + "".join(f"{sum(T[f'orc{k}'].values()):8.1f}" for k in ORCS))
        out.append(f"{'wst':>3} {'':9} {'':8} {'':7} {'':8} " + "".join(f"{max(T[c].values()):8.1f}" for c in cands)
                   + "".join(f"{max(T[f'orc{k}'].values()):8.1f}" for k in ORCS))
        out.append("")
        out.append(f"--- {side}: floored (δ=1e-4·λ_max for every arm): J_fl(arm) − J_fl(nys); and candidate − equal-memory "
                   f"oracle J(arm) − J(orc_k) (k=258: μ, r beyond nys; k=512: + the 2048² Gram function, packed)")
        out.append(f"{'L':>3} " + "".join(f"{c + '_fl':>10}" for c in cands) + "".join(
            f"{c + '-o258':>12}" for c in cands if c.startswith("u_")) + "".join(
            f"{c + '-o512':>12}" for c in cands if c.startswith("u_")))
        F = {c: {} for c in cands}
        for L in Ls:
            rs = cells[(side, L)]
            jfn = mean(rs, "nys", "J_fl")
            for c in cands:
                F[c][L] = mean(rs, c, "J_fl") - jfn
            out.append(f"{L:>3} " + "".join(f"{F[c][L]:10.1f}" for c in cands) + "".join(
                f"{T[c][L] - T['orc258'][L]:12.1f}" for c in cands if c.startswith("u_")) + "".join(
                f"{T[c][L] - T['orc512'][L]:12.1f}" for c in cands if c.startswith("u_")))
        out.append(f"{'wst':>3} " + "".join(f"{max(F[c].values()):10.1f}" for c in cands))
        out.append("")
        out.append(f"--- {side}: secondary damped KL(T̃_ho‖c M_pick), δ_score=1e-4, ratio to nys picked")
        out.append(f"{'L':>3} {'KL nys':>8} " + "".join(f"{c:>8}" for c in cands)
                   + "".join(f"{'orc' + str(k):>8}" for k in ORCS))
        for L in Ls:
            rs = cells[(side, L)]
            kn = mean(rs, "nys", "kl2")
            out.append(f"{L:>3} {kn:8.1f} " + "".join(f"{mean(rs, c, 'kl2') / kn:8.3f}" for c in
                                                       cands + [f"orc{k}" for k in ORCS]))
        out.append("")
        tabs[side] = dict(T=T, F=F)
    json.dump({s: {k: {c: {str(L): v for L, v in d.items()} for c, d in t.items()} for k, t in tv.items()}
               for s, tv in tabs.items()}, open(f"{OUT}/table.json", "w"), indent=1)
    txt = "\n".join(out)
    open(f"{OUT}/summary.txt", "w").write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("gather")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n_draws", type=int, default=6)
    p.add_argument("--data_offset", type=int, default=320_000)
    p.add_argument("--out", required=True)
    p.set_defaults(f=cmd_gather)
    for nm, fn in (("upB", cmd_upB), ("downA", cmd_downA)):
        p = sp.add_parser(nm)
        p.add_argument("--layers", required=True)
        p.add_argument("--weights", default="B" if nm == "upB" else "A,1")
        p.add_argument("--out", required=True)
        p.set_defaults(f=fn)
    sp.add_parser("table").set_defaults(f=cmd_table)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
